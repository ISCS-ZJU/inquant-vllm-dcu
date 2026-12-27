"""Audit an operator selection independently of GPU availability."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_dcu_audit
    return run_dcu_audit


def operator_report(rows, group=64):
    runtime = dict(torch="2.11.0", triton="3.6.0", hip="7.2.26365", cuda=None,
                   device="BW", gcn_arch="gfx936:sramecc+:xnack-", total_memory_bytes=68702699520)
    for row in rows:
        if row["check"].startswith("fused_") or row["check"] == "bf16_cancellation":
            row.update(max_abs_error=0.0, rmse=0.0)
        if row["check"] == "bf16_cancellation":
            row.update(fp32=0.01, oracle_fp32=0.01, oracle_max_abs_error=0.0,
                       fused=0.01, native=0.0, native_max_abs_error=0.01, vs_native_max_abs=0.01)
    return dict(checks=rows, value_group_size=group, runtime=runtime, atol=0.018, rtol=0.025, passed=True)


def test_default_audit_requires_every_input_once(audit, tmp_path):
    from dcu_check_result import operator_arguments, operator_cases

    path = tmp_path / "operators.json"
    step = next(s for s in audit.plan("operators", None, tmp_path) if s.name == "operators")
    args = operator_arguments(step.command[2:])
    rows = [dict(case, passed=True, required=True) for case in operator_cases(args)]
    assert len(rows) == 44

    def validate(checks, group=64):
        path.write_text(json.dumps(operator_report(checks, group)), encoding="utf-8")
        return audit.operator_status(path)

    assert validate(rows[::-1]) == (True, [])
    assert not validate(rows[:1])[0]
    assert not validate([dict(rows[0], check="unknown")])[0]
    assert not validate(rows, group=32)[0]
    for i, row in enumerate(rows):
        assert not validate(rows[:i] + rows[i + 1:])[0]
        assert not validate([*rows, row])[0]
    long = next(r for r in rows if r["check"] == "fused_decode_long")
    for field, value in (("block", 128), ("tile", 64), ("input_precision", "tf32"), ("sealed_pages", 511),
                         ("tail_tokens", 1), ("context_tokens", 32705), ("partitions", 512),
                         ("check", "unlisted"), ("required", False)):
        changed = [dict(r, **{field: value}) if r is long else r for r in rows]
        assert not validate(changed)[0]
    masked = next(r for r in rows if r.get("sink_tokens") == 0)
    assert not validate([dict(r, sink_tokens=False) if r is masked else r for r in rows])[0]


def test_command_controls_coverage_and_cancellation_gate(audit, tmp_path, monkeypatch):
    path = tmp_path / "operators.json"
    command = ("python", "check_operators.py", "--output", str(path), "--tiles", "32",
               "--block-sizes", "128", "--value-group-size", "32")
    rows = [
        dict(check="gpu_runtime"),
        dict(check="triton_donor_bytes", block=128),
        dict(check="direct_write_reuses_scattered_pages", block=128),
        dict(check="fused_decode", block=128, tile=32, input_precision="ieee"),
        dict(check="fused_append_first_token", block=128),
        dict(check="fused_decode_reserved_sink_slots", block=128, sink_slots=8),
        dict(check="fused_decode_masked_tile", block=128, tile=16, sink_tokens=0),
        dict(check="fused_decode_masked_tile", block=128, tile=16, sink_tokens=16),
        dict(check="torch_reference", block=128),
    ]
    monkeypatch.setattr(audit.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))

    def execute(*extra):
        report = [dict({"required": True, "passed": True}, **row) for row in rows]
        path.write_text(json.dumps(operator_report(report, 32)), encoding="utf-8")
        return audit.execute([audit.Step("operators", (*command, *extra))], tmp_path, {})

    assert execute() == 0
    assert not audit.operator_status(path)[0]  # Cannot infer a smaller selection from the report.
    assert execute("--check-cancellation") == 1
    missing = json.loads((tmp_path / "steps.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    issues = missing["failures"][0]["issues"]
    assert [(e["issue"], e["check"], e["tokens"]) for e in issues] == [
        ("missing", "bf16_cancellation", 2), ("missing", "bf16_cancellation", 17)]
    rows.extend(dict(check="bf16_cancellation", block=64, tokens=t, tile=32) for t in (2, 17))
    assert execute("--check-cancellation") == 0
    rows[-1].update(passed=False, required=False, error_kind="comparison_failure")
    assert execute("--check-cancellation") == 1
    rows[-1]["required"] = True
    assert execute("--check-cancellation") == 1


@pytest.mark.parametrize("fault", [
    "no_runtime", "cuda", "architecture", "hip", "atol", "no_rtol", "coverage_errors",
    "missing_measurement", "nan", "negative", "invalid_rmse", "r11", "error_kind", "error", "traceback",
])
def test_operator_success_requires_dcu_and_consistent_measurements(audit, tmp_path, fault):
    from dcu_check_result import operator_arguments, operator_cases

    path = tmp_path / "operators.json"
    cli = ["--output", str(path), "--check-cancellation"]
    data = operator_report([dict(c, passed=True, required=True) for c in operator_cases(operator_arguments(cli))])
    path.write_text(json.dumps(data), encoding="utf-8")
    assert audit.operator_status(path, cli) == (True, [])
    decode = next(r for r in data["checks"] if r["check"] == "fused_decode")
    cancellation = data["checks"][-1]
    if fault == "no_runtime":
        del data["runtime"]
    elif fault == "cuda":
        data["runtime"].update(hip=None, cuda="12.6", device="NVIDIA H100", gcn_arch=None)
    elif fault == "architecture":
        data["runtime"]["gcn_arch"] = "gfx999"
    elif fault == "hip":
        del data["runtime"]["hip"]
    elif fault == "atol":
        data["atol"] = 1.0
    elif fault == "no_rtol":
        del data["rtol"]
    elif fault == "coverage_errors":
        data["coverage_errors"] = [{"issue": "missing"}]
    elif fault == "missing_measurement":
        del decode["rmse"]
    elif fault == "nan":
        decode.update(rmse=float("nan"))
    elif fault == "negative":
        decode.update(max_abs_error=-1)
    elif fault == "invalid_rmse":
        decode.update(max_abs_error=999, rmse=1234)
    elif fault == "r11":
        cancellation.update(fp32=0.03, oracle_fp32=0.03, native_max_abs_error=0.03,
                            fused=0.0, max_abs_error=0.03, rmse=0.002)
    else:
        cancellation[fault] = "comparison_failure"
    path.write_text(json.dumps(data), encoding="utf-8")
    ok, failures = audit.operator_status(path, cli)
    assert not ok and failures[0]["error_kind"] == "invalid_evidence"


@pytest.mark.parametrize("fault", [None, "missing_json", "missing_digest", "other_log", "mode", "build", "answer"])
def test_smoke_checks_the_planned_result_even_after_clean_shutdown(audit, tmp_path, monkeypatch, fault):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    from run_validation import PASSKEY_PROTOCOL, write_result

    raw = Tokenizer(models.WordLevel({"87264": 0, "<eos>": 1, "<unk>": 2}, unk_token="<unk>"))
    PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>").save_pretrained(tmp_path)
    (tmp_path / "config.json").write_text('{"eos_token_id": 1}', encoding="utf-8")
    step = next(s for s in audit.plan("smoke", tmp_path, tmp_path) if s.name == "smoke-bf16")
    args = audit.arguments(step.command[2:])
    verifier = audit.PasskeyVerifier(args.model)
    row = dict(passkey=87264, correct=True, prompt_tokens=255, prompt_sha256=verifier.prompt_hash(255, 87264),
               output_token_ids=[0] + [1] * 31, output_tokens=32, text="87264", answer_before_eos="87264",
               answer_token_ids=[0], finish_reason="length", ttft_s=1, mean_decode_s=1, output_tokens_per_s=1)
    data = dict(config=dict(vars(args), audit_pages=True), passkey_protocol=PASSKEY_PROTOCOL,
                passkey_stop_token_ids=[1], tokenizer_identity=verifier.identity,
                cache=dict(layers=[dict(backend="native", dtype="torch.bfloat16")], decode_workspace_bytes=0),
                build_sha256=audit.benchmark_identity(args.model, verifier.identity),
                warmup_requests=[dict(row, trial="warmup")], requests=[dict(row, trial="255-0")])
    if fault == "mode":
        data["config"]["mode"] = "reference"
    elif fault == "answer":
        data["requests"][0]["output_token_ids"] = [2] + [1] * 31
    elif fault == "build":
        data["build_sha256"] = "a" * 64

    def child(cmd, *, stdout, **kwargs):
        stdout.write(b"INQUANT_SHUTDOWN_BEGIN timeout=60.0\n[shutdown] MPClient: complete\nINQUANT_SHUTDOWN_END\n")
        if fault != "missing_json":
            digest = write_result(args.output, data)
            if fault != "missing_digest":
                if fault == "other_log":
                    digest = "a" * 64
                stdout.write(f"INQUANT_RESULT_SHA256 {digest}\n".encode())
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(audit.subprocess, "run", child)
    assert audit.execute([step], tmp_path, {"INQUANT_V2_AUDIT_PAGES": "1"}) == int(fault is not None)
    status = json.loads((tmp_path / "steps.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert not status["shutdown_issues"] and ("smoke_report_error" in status) == (fault is not None)


@pytest.mark.parametrize("hip,cuda,rocr,expected", [
    ("8", None, None, ("8", "8", None)),
    (None, "6,7", None, ("6,7", "6,7", None)),
    ("0", "0", None, ("0", "0", None)),
    (None, None, "4", (None, None, "4")),
    (None, None, None, (None, "0", None)),
    ("", None, None, ("", "", None)),
    ("8", "0", None, None),
])
def test_audit_preserves_device_selection(audit, monkeypatch, capsys, hip, cuda, rocr, expected):
    names = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
    for name, value in zip(names, (hip, cuda, rocr)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "argv", ["run_dcu_audit.py", "--phase", "operators", "--dry-run"])
    if expected is None:
        with pytest.raises(SystemExit) as error:
            audit.main()
        assert error.value.code == 2
        assert "must match" in capsys.readouterr().err
    else:
        assert audit.main() == 0
        env = json.loads(capsys.readouterr().out)["environment"]
        assert tuple(env[n] for n in names) == expected
