"""Check release gates independently of GPU execution."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.mark.parametrize("defect", ["renamed", "missing", "wrong_trial", "extra_arm", "inf", "nan"])
def test_release_rejects_wrong_coverage_or_invalid_measurements(defect):
    from recompute_delivery import EVIDENCE, recompute

    evidence = json.loads(EVIDENCE.read_bytes())
    name = "Qwen3-8B"
    models = evidence["models"]
    arms = models[name]["e2e"]["arms"]
    if defect == "renamed":
        models["unrelated"] = models.pop(name)
    elif defect == "missing":
        del models[name]["math"]["math500"]
    elif defect == "wrong_trial":
        evidence["parity_diagnostics"][name]["trial"] = "unrelated"
    elif defect == "extra_arm":
        arms["round3-fused"] = arms["round1-fused"]
    else:
        arms["round1-fused"]["requests"][0][3] = float(defect)
    with pytest.raises(ValueError):
        recompute(evidence)


def test_delivery_rejects_duplicate_model_keys():
    from recompute_delivery import unique_fields

    with pytest.raises(ValueError, match="Duplicate"):
        json.loads('{"models": {"Qwen3-8B": {}, "Qwen3-8B": {}}}', object_pairs_hook=unique_fields)


@pytest.mark.parametrize("defect", ["core", "72b", "72b_timing"])
def test_checked_exit_keeps_report_and_distinguishes_capacity_from_timing(
        defect, monkeypatch, tmp_path, capsys):
    import recompute_delivery as delivery

    evidence = json.loads(delivery.EVIDENCE.read_bytes())
    model = evidence["models"][delivery.CORE[0] if defect == "core" else delivery.ADDENDUM]
    if defect == "72b_timing":
        model["e2e"]["arms"]["round1-fused"]["requests"][0][0] = 42
    else:
        model["math"]["gsm8k"]["fused"] = "0" * 1319
    path = tmp_path / "measurements.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")
    monkeypatch.setattr(delivery, "EVIDENCE", path)
    monkeypatch.setattr(sys, "argv", ["recompute_delivery.py"])
    delivery.main()
    summary = json.loads(capsys.readouterr().out)
    assert summary["acceptance"]["primary_passed"] == (defect != "core")
    assert summary["acceptance"]["72b_all_cells_passed"] == (defect != "72b")
    monkeypatch.setattr(sys, "argv", ["recompute_delivery.py", "--check"])
    with pytest.raises(SystemExit, match="validation failed"):
        delivery.main()
    assert json.loads(capsys.readouterr().out) == summary


def benchmark(mode="bf16"):
    def request(trial):
        return dict(trial=trial, prompt_tokens=255, prompt_sha256="test", output_tokens=2,
                    passkey=123, correct=True, ttft_s=1, mean_decode_s=.5, output_tokens_per_s=2 / 1.5,
                    stream_updates=[dict(token_count=1, elapsed_s=1), dict(token_count=1, elapsed_s=1.5)],
                    memory=dict(effective_kv_bytes=512, active_page_capacity_bytes=512), output_token_ids=[7, 9])

    config = dict(mode=mode, model="test", warmups_per_length=2, repetitions=2, decode_tokens=2,
                  prompt_lengths=[255], block_size=64, value_group_size=64)
    return dict(config=config, versions={}, cache=dict(device="test", pool_reserved_bytes=4096),
                build_sha256="a" * 64, warmup_requests=[request(f"warmup-255-{i}") for i in range(2)],
                requests=[request(f"255-{i}") for i in range(2)])


@pytest.mark.parametrize("defect", ["warmup_setting", "missing_warmup", "warmup_prompt", "stream",
                                    "profile", "monitor", "build", "miss", "missing_same_trial"])
def test_timing_requires_matched_execution(defect):
    from compare_validation import paired_requests

    baseline, candidate = benchmark(), benchmark("fused")
    if defect == "warmup_setting":
        baseline["config"]["warmups_per_length"] = None
    elif defect == "missing_warmup":
        candidate["warmup_requests"].pop()
    elif defect == "warmup_prompt":
        candidate["warmup_requests"][0]["prompt_sha256"] = "changed"
    elif defect == "stream":
        candidate["requests"][1]["stream_updates"].pop()
    elif defect == "profile":
        candidate["config"]["profile_trace"] = "trace.json.gz"
    elif defect == "monitor":
        candidate["config"]["measure_memory_peaks"] = True
    elif defect == "build":
        candidate["build_sha256"] = "b" * 64
    elif defect == "miss":
        for row in candidate["requests"]:
            row["correct"] = False
    elif defect == "missing_same_trial":
        for report in (baseline, candidate):
            report["requests"].pop()
    with pytest.raises(ValueError):
        list(paired_requests(baseline, candidate))


def test_page_audit_does_not_count_as_a_timing_run():
    from compare_validation import paired_requests

    baseline, candidate = benchmark(), benchmark("fused")
    candidate["config"]["audit_pages"] = False
    assert len(list(paired_requests(baseline, candidate))) == 2
    candidate["config"]["audit_pages"] = True
    for enabled in (False, True):
        baseline["config"]["audit_pages"] = enabled
        with pytest.raises(ValueError, match="Page audit"):
            list(paired_requests(baseline, candidate))


@pytest.mark.parametrize("mode,reference", [("fused", "reference"), ("uniform-fused", "uniform")])
def test_matching_algorithm_pairs_do_not_use_bf16_as_exact_output_reference(
        mode, reference, tmp_path, monkeypatch, capsys):
    from compare_validation import PasskeyVerifier, main, paired_requests
    from run_validation import PASSKEY_PROTOCOL, finish_validation
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    raw = Tokenizer(models.WordLevel({"123": 0, "<eos>": 1, " ": 2, "<unk>": 3}, unk_token="<unk>"))
    PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>").save_pretrained(tmp_path)
    (tmp_path / "config.json").write_text('{"eos_token_id": 1}')

    control = benchmark(reference)
    control["config"]["keys"] = [123]
    verifier = PasskeyVerifier(tmp_path)
    control.update(passkey_protocol=PASSKEY_PROTOCOL, passkey_stop_token_ids=[1],
                   tokenizer_identity=verifier.identity)
    control["execution_start"] = [{"layer0": [5, 8, 0]}]
    layer = dict(name="layer0", backend="CUSTOM", dtype="torch.uint8", decode_mode="reference",
                 tile=32, donor_backend="torch", direct_write=False, active_tokens=256, sealed_pages=4,
                 prefill_calls=9, decode_calls=12,
                 donor_policy="uniform" if reference == "uniform" else "min_error")
    control["cache"].update(layers=[layer], decode_workspace_bytes=0)
    for row in control["requests"] + control["warmup_requests"]:
        row.update(output_token_ids=[0, 1], answer_token_ids=[0], answer_before_eos="123",
                   text="123", finish_reason="length", prompt_sha256=verifier.prompt_hash(255, 123))
    candidate = deepcopy(control)
    candidate["config"]["mode"] = mode
    candidate["cache"]["layers"][0]["decode_mode"] = "fused"
    candidate["cache"]["decode_workspace_bytes"] = 512
    candidate["requests"][1].update(output_token_ids=[0, 2], answer_token_ids=[0, 2], text="123  ")
    paths = []
    capsys.readouterr()
    for data in (control, candidate):
        path = tmp_path / (data["config"]["mode"] + ".json")
        finish_validation(path, data)
        path.with_suffix(".log").write_text(
            "INQUANT_SHUTDOWN_BEGIN timeout=60.0\n[shutdown] MPClient: complete\n"
            "INQUANT_SHUTDOWN_END\n" + capsys.readouterr().err, encoding="utf-8")
        paths.append(str(path))
    monkeypatch.setattr(sys, "argv", ["compare_validation.py", "--model", str(tmp_path), *paths])
    main()
    assert f"1/2 vs {reference}" in capsys.readouterr().out
    candidate["config"]["value_group_size"] = 32
    with pytest.raises(ValueError, match="value_group_size"):
        list(paired_requests(control, candidate))
