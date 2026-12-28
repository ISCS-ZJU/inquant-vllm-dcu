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


@pytest.mark.parametrize("arm,max_pages", [
    ("bf16-32k", 1024), ("fused-32k", 4481), ("fused-small-32k", 896),
])
@pytest.mark.parametrize("rank", range(4))
def test_72b_pool_budget_applies_to_each_rank(arm, max_pages, rank):
    from recompute_delivery import ADDENDUM, EVIDENCE, capacity_result

    capacity = json.loads(EVIDENCE.read_bytes())["models"][ADDENDUM]["capacity"]
    record = capacity["arms"][arm]
    page_bytes = 80 * record["page_bytes_by_rank"][rank]
    reserved = record["pool_reserved_bytes_by_rank"]
    assert reserved[rank] == (max_pages * page_bytes + 4095) // 4096 * 4096
    assert capacity_result(capacity)["passed"]
    reserved[rank] = (max_pages + 1) * page_bytes
    with pytest.raises(ValueError, match=f"budget in {arm} on rank {rank}"):
        capacity_result(capacity)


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


def packed_cache(mode, block=64, group=64):
    payload = block * 96
    page = payload + 832 + block * 4 * (128 // group)
    layer = dict(name="model.layers.0.self_attn.attn", backend="CUSTOM", dtype="torch.uint8",
                 decode_mode="reference", tile=32, donor_backend="torch", direct_write=False,
                 active_tokens=256, peak_tokens=256, sealed_pages=256 // block, prefill_calls=9, decode_calls=12,
                 donor_policy="uniform" if mode == "uniform" else "min_error",
                 borrow_pairs=0 if mode == "uniform" else 16, value_group_size=group,
                 shape=[5, 1, 1, page], strides=[page, page, page, 1], storage_offset_bytes=0,
                 page_bytes=page, page_payload_bytes=payload,
                 page_metadata_bytes=page - payload, exact_bf16_reserved_bytes=(block + 4) * 512)
    return dict(worker="vllm_hcu.test", model_runner_v2=True, layers=[layer], block_size=block,
                device="test", pool_reserved_bytes=5 * page, pool_pages=5, decode_workspace_bytes=0,
                pool_descriptors=[dict(layers=[layer["name"]], size_bytes=5 * page)])


def packed_memory(tokens, cache):
    from run_validation import effective_bytes

    return effective_bytes(cache, "reference", tokens)


@pytest.mark.parametrize("defect", ["alias", "page_stride", "inner_stride", "missing"])
def test_recheck_packed_views_from_legacy_descriptor(defect):
    from compare_validation import check_memory
    from run_validation import PASSKEY_PROTOCOL

    cache = packed_cache("reference")
    size = cache["pool_reserved_bytes"]
    layer = dict(deepcopy(cache["layers"][0]), name="model.layers.1.self_attn.attn", storage_offset_bytes=size)
    cache["layers"].append(layer)
    cache["pool_reserved_bytes"] = 2 * size
    cache["pool_descriptors"][0].update(layers=[r["name"] for r in cache["layers"]], size_bytes=2 * size)
    row = dict(trial="check", prompt_tokens=255, output_tokens=2, memory=packed_memory(256, cache))
    result = dict(config=dict(mode="reference", block_size=64), passkey_protocol=PASSKEY_PROTOCOL,
                  cache=cache, requests=[row])
    check_memory(result, (1, 128, 2))
    if defect == "alias":
        layer["storage_offset_bytes"] = 0
    elif defect == "page_stride":
        layer["strides"][0] //= 2
    elif defect == "inner_stride":
        layer["strides"][-1] = 0
    else:
        cache["pool_descriptors"].clear()
    with pytest.raises((ValueError, RuntimeError), match="KV"):
        check_memory(result, (1, 128, 2))


def test_packed_page_zero_is_not_available_to_requests():
    from compare_validation import check_memory
    from run_validation import PASSKEY_PROTOCOL

    cache = packed_cache("reference")
    row = dict(trial="tail", prompt_tokens=255, output_tokens=2, memory=packed_memory(256, cache))
    result = dict(config=dict(mode="reference", block_size=64), passkey_protocol=PASSKEY_PROTOCOL,
                  cache=cache, requests=[row])
    check_memory(result, (1, 128, 1))
    layer = cache["layers"][0]
    cache["pool_pages"] = layer["shape"][0] = 4
    cache["pool_reserved_bytes"] = cache["pool_descriptors"][0]["size_bytes"] = 4 * layer["page_bytes"]
    with pytest.raises(ValueError, match="capacity"):
        check_memory(result, (1, 128, 1))


@pytest.mark.parametrize("other", [None, "b" * 64, "invalid"])
def test_ordinary_comparison_rejects_mixed_32k_programs(other):
    from compare_validation import paired_requests

    control = benchmark()
    control["benchmark_sha256"] = "a" * 64
    candidate = benchmark("fused")
    if other is not None:
        candidate["benchmark_sha256"] = other
    with pytest.raises(ValueError, match="benchmark_sha256"):
        list(paired_requests(control, candidate))


def test_kv_pool_accepts_only_the_page_extent_or_aligned_storage():
    from run_validation import check_pool

    cache = packed_cache("reference")
    size = cache["pool_reserved_bytes"]
    aligned = (size + 4095) // 4096 * 4096
    for pool in (size, aligned):
        cache["pool_reserved_bytes"] = pool
        check_pool(cache, aligned)
    with pytest.raises(ValueError, match="pool"):
        check_pool(cache, aligned - 1)
    cache["pool_reserved_bytes"] -= 1
    with pytest.raises(ValueError, match="pool"):
        check_pool(cache, aligned)


@pytest.mark.parametrize("block,group", [(64, 64), (128, 32), (256, 64)])
@pytest.mark.parametrize("defect", ["capacity", "bf16", "last_rank", "component", "page", "exact"])
def test_kv_comparison_checks_every_request_and_rank(block, group, defect):
    from compare_validation import check_memory
    from run_validation import PASSKEY_PROTOCOL

    cache = packed_cache("reference", block, group)
    result = dict(config=dict(mode="reference", tensor_parallel_size=2, block_size=block, value_group_size=group),
                  passkey_protocol=PASSKEY_PROTOCOL, cache_by_rank=[cache, deepcopy(cache)], requests=[])
    for tokens in (block - 1, block, block + 1):
        rank = packed_memory(tokens, cache)
        result["requests"].append(dict(trial=str(tokens), prompt_tokens=tokens - 1, output_tokens=2,
                                       memory_by_rank=[rank, rank.copy()],
                                       memory={k: v * 2 for k, v in rank.items()}))
    shape = (1, 128, 1)
    check_memory(result, shape)
    row = result["requests"][-1]
    if defect == "last_rank":
        row["memory_by_rank"][-1]["effective_kv_bytes"] += 1
    elif defect == "component":
        row["memory"]["compressed_metadata_bytes"] += 1
    elif defect in ("page", "exact"):
        field = "page_payload_bytes" if defect == "page" else "exact_bf16_reserved_bytes"
        cache["layers"][0][field] += 1
    else:
        for memory in [row["memory"], *row["memory_by_rank"]]:
            memory["effective_kv_bytes"] = (memory["active_page_capacity_bytes"] if defect == "capacity"
                                            else (block + 1) * 512 * (2 if memory is row["memory"] else 1))
    with pytest.raises(ValueError):
        check_memory(result, shape)


@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("defect", ["absent", "short", "device", "reduced", "heads", "order"])
def test_compare_rechecks_collective_evidence(tp, defect):
    from compare_validation import check_ranks

    config = dict(num_key_value_heads=8)
    probes = [dict(rank=i, world_size=tp, device_index=i, device="test", backend="nccl",
                   reduced=tp * (tp + 1) // 2) for i in range(tp)]
    caches = [dict(device="test") for _ in probes]
    result = dict(config=dict(tensor_parallel_size=tp), cache_by_rank=caches, ranks=probes, kv_heads_per_rank=8 // tp)
    check_ranks(result, caches, config)
    if defect == "absent":
        del result["ranks"]
    elif defect == "short":
        probes.pop()
    elif defect == "order":
        probes.reverse()
    elif defect == "heads":
        result["kv_heads_per_rank"] += 1
    elif defect == "device":
        probes[-1]["device_index"] = 0
    else:
        probes[-1]["reduced"] -= 1
    with pytest.raises((RuntimeError, ValueError)):
        check_ranks(result, caches, config)


def test_missing_stream_and_single_delivery_are_not_timing_traces():
    from compare_validation import check_timing_traces

    single = dict(stream_updates=[dict(token_count=2, elapsed_s=1.5)])
    result = dict(warmup_requests=[single], requests=[single, {}])
    seen = {}
    check_timing_traces(result, "bf16", seen)
    assert not seen


@pytest.mark.parametrize("mode,reference", [("fused", "reference"), ("uniform-fused", "uniform")])
def test_matching_algorithm_pairs_do_not_use_bf16_as_exact_output_reference(
        mode, reference, tmp_path, monkeypatch, capsys):
    from compare_validation import PasskeyVerifier, main, paired_requests
    from run_validation import PASSKEY_PROTOCOL, finish_validation
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    raw = Tokenizer(models.WordLevel({"123": 0, "<eos>": 1, " ": 2, "<unk>": 3}, unk_token="<unk>"))
    PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>").save_pretrained(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(dict(
        eos_token_id=1, num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1, hidden_size=128)))

    control = benchmark(reference)
    control["config"]["keys"] = [123]
    verifier = PasskeyVerifier(tmp_path)
    control.update(passkey_protocol=PASSKEY_PROTOCOL, passkey_stop_token_ids=[1],
                   tokenizer_identity=verifier.identity)
    cache = packed_cache(reference)
    control["cache"] = cache
    control["execution_start"] = [{cache["layers"][0]["name"]: [5, 8, 0]}]
    for row in control["requests"]:
        row["memory"] = packed_memory(256, cache)
    for row in control["requests"] + control["warmup_requests"]:
        row.update(output_token_ids=[0, 1], answer_token_ids=[0], answer_before_eos="123",
                   text="123", finish_reason="length", prompt_sha256=verifier.prompt_hash(255, 123))
    candidate = deepcopy(control)
    candidate["config"]["mode"] = mode
    candidate["cache"]["layers"][0]["decode_mode"] = "fused"
    candidate["cache"]["decode_workspace_bytes"] = 512
    candidate["requests"][1].update(output_token_ids=[0, 2], answer_token_ids=[0, 2], text="123  ")
    # Preserve the same E2E duration while assigning distinct two-update traces.
    for index, row in enumerate(control["requests"] + control["warmup_requests"]
                                + candidate["requests"] + candidate["warmup_requests"]):
        row["ttft_s"] = row["stream_updates"][0]["elapsed_s"] = 1 + index / 32
        row["mean_decode_s"] = 1.5 - row["ttft_s"]

    def save(data):
        path = tmp_path / (data["config"]["mode"] + ".json")
        finish_validation(path, data)
        path.with_suffix(".log").write_text(
            "INQUANT_SHUTDOWN_BEGIN timeout=60.0\n[shutdown] MPClient: complete\n"
            "INQUANT_SHUTDOWN_END\n" + capsys.readouterr().err, encoding="utf-8")
        return str(path)

    capsys.readouterr()
    paths = [save(control), save(candidate)]
    monkeypatch.setattr(sys, "argv", ["compare_validation.py", "--model", str(tmp_path), *paths])
    main()
    assert f"1/2 vs {reference}" in capsys.readouterr().out
    # Re-sign each bad result with a matching log. No partial table is valid.
    def reject(data, reason):
        save(data)
        with pytest.raises(SystemExit) as failure:
            main()
        captured = capsys.readouterr()
        assert failure.value.code == 2 and not captured.out and reason in captured.err

    for source in (control["requests"][0], candidate["requests"][0], candidate["warmup_requests"][1]):
        altered = deepcopy(candidate)
        for field in ("stream_updates", "ttft_s", "mean_decode_s"):
            altered["requests"][1][field] = source[field]
        reject(altered, "Repeated timing trace")
    candidate["requests"][-1]["memory"]["effective_kv_bytes"] -= 1
    reject(candidate, "effective_kv_bytes")
    candidate["config"]["value_group_size"] = 32
    with pytest.raises(ValueError, match="value_group_size"):
        list(paired_requests(control, candidate))
