"""Exercise the public launch plan and fail-closed checks without a DCU."""
import csv
import inspect
import json
from importlib.util import find_spec, module_from_spec
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT.parent / "scripts")]

import benchmark_results
import verify_runtime
import run_32k
import run_validation


def parse(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["run_validation.py", *args])
    return run_validation.arguments()


@pytest.mark.parametrize("document,original,altered", [
    ("OVERVIEW", "76.60%", "76.06%"),
    ("OVERVIEW", "−24.64%", "−2.46%"),
    ("OVERVIEW", "37.33%", "73.33%"),
    ("OVERVIEW", "BF16 / InQuant_DCU /", "InQuant_DCU / BF16 /"),
    ("OVERVIEW", "BF16 / SnapKV /", "SnapKV / BF16 /"),
    ("OVERVIEW", "相对 **BF16** 的耗时平均降低", "相对 **BF16** 的耗时平均增加"),
    ("OVERVIEW", "3.60% 至 9.12%", "3.60% 至 9.21%"),
    ("SUMMARY", "383 / 384", "383 / 348"),
    ("SUMMARY", "96.60% / 94.92%", "96.60% / 49.92%"),
    ("SUMMARY", "10 / 10", "10 / 1"),
    ("SUMMARY", "**BF16 / InQuant_DCU**", "**InQuant_DCU / BF16**"),
    ("DETAIL", "92.40%", "92.04%"),
    ("DETAIL", "412.36", "421.36"),
    ("DETAIL", "54.15%", "45.15%"),
    ("DETAIL", "−24.64%", "−2.46%"),
    ("DETAIL", "**−24.49%**", "**−24.94%**"),
    ("DETAIL", "**0.34%**", "**3.40%**"),
    ("DETAIL", "单位为 MiB", "单位为 GiB"),
    ("DETAIL", "两组口令均未参与本次选参", "第二组口令参与了本次选参"),
    ("DETAIL", "87264、31957", "15483、62049"),
    ("DETAIL", "负值表示 InQuant_DCU 更快", "正值表示 InQuant_DCU 更快"),
    ("DETAIL", "节省 **37.33%**", "节省 **73.33%**"),
    ("DETAIL", "7.892992 秒", "7.892992 毫秒"),
    ("EVIDENCE", "+8.31%", "−8.31%"),
    ("EVIDENCE", "5.997", "5.979"),
    ("EVIDENCE", "−7.05%", "+7.05%"),
    ("EVIDENCE", "30.60 / 33.91", "30.60 / 93.91"),
    ("EVIDENCE", "21 / 20", "20 / 21"),
    ("EVIDENCE", "表中耗时单位为秒", "表中耗时单位为毫秒"),
])
def test_release_tables_reject_changed_cells_and_notes(tmp_path, monkeypatch, document, original, altered):
    monkeypatch.syspath_prepend(str(ROOT / "evidence"))
    import verify_quality

    text = getattr(verify_quality, document).read_text(encoding="utf-8")
    assert original in text
    copy = tmp_path / "changed.md"
    copy.write_text(text.replace(original, altered, 1), encoding="utf-8")
    monkeypatch.setattr(verify_quality, document, copy)
    with pytest.raises(ValueError, match="changed.md"):
        verify_quality.check_tables(*verify_quality.compute())


@pytest.mark.parametrize("document,other", [("OVERVIEW", "**0.34%**"), ("DETAIL", "**24.49%**")])
def test_release_means_must_match_their_own_baseline(tmp_path, monkeypatch, document, other):
    monkeypatch.syspath_prepend(str(ROOT / "evidence"))
    import verify_quality

    text = getattr(verify_quality, document).read_text(encoding="utf-8")
    tq4 = "**23.10%**"
    assert text.count(tq4) == text.count(other) == 1
    swapped = text.replace(tq4, "PLACEHOLDER").replace(other, tq4).replace("PLACEHOLDER", other)
    copy = tmp_path / "swapped.md"
    copy.write_text(swapped, encoding="utf-8")
    monkeypatch.setattr(verify_quality, document, copy)
    with pytest.raises(ValueError, match="swapped.md"):
        verify_quality.check_tables(*verify_quality.compute())


@pytest.mark.parametrize("model", run_32k.MODELS)
def test_plan_matches_recorded_arms(model, tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    spec = run_32k.plan(model, run_32k.ROUNDS, tmp_path, tmp_path)
    assert spec["benchmark_sha256"] == verify_runtime.benchmark_identity(run_32k.RUNTIME)
    with (ROOT / "evidence/measurements.csv").open(encoding="utf-8", newline="") as f:
        expected = {(row["round"], row["method"]) for row in csv.DictReader(f) if row["model"] == model}
    assert len(spec["jobs"]) == len(expected) == 16
    cfg = run_32k.MODELS[model]
    for index, job in enumerate(spec["jobs"]):
        method, block = job["method"], job["round"]
        expected.remove((block, "inquant" if method == "iq" else run_32k.DTYPES.get(method, method)))
        order = ("bf16", "iq", "tq4", "tq3")
        assert method == (order if block.endswith("1") else order[::-1])[index % 4]
        args = parse(monkeypatch, job["args"])
        assert args.tensor_parallel_size == cfg.tp
        assert args.kv_cache_memory_bytes == cfg.gib * 2**30
        assert args.max_model_len == 32768 and args.prompt_lengths == [32640] and args.decode_tokens == 128
        assert args.measure_memory_peaks and args.warmups_per_length == 2 and args.repetitions == 5
        assert args.keys == run_32k.KEYS[block[0]]
        if method == "iq":
            assert args.mode == "fused" and args.borrow_pairs == "adaptive"
            assert args.share_adaptive_k and args.check_k_by_layer
            assert args.donor == args.value_backend == args.adaptive_k_writer == "triton"
            assert args.tile == cfg.tile and args.seal_batch_pages == cfg.seal
            assert args.value_group_size == cfg.group and args.donor_policy == "min_error"
        elif method.startswith("tq"):
            assert job["kv_cache_dtype"] == f"turboquant_{method[-1]}bit_nc"
            assert job["splits"] == getattr(cfg, method)
        else:
            assert args.mode == "bf16" and "kv_cache_dtype" not in job
    assert not expected and not list(tmp_path.glob("*.log"))


@pytest.fixture
def decode_dispatcher(monkeypatch):
    """Use the installed Python dispatcher and kernel signature without launching Triton."""
    import inquant.paged_kv

    spec = find_spec("inquant.paged_kv.kernels")
    kernels = module_from_spec(spec)
    language = SimpleNamespace(constexpr=int)
    triton = SimpleNamespace(language=language, jit=lambda fn: MagicMock(signature=inspect.signature(fn)),
                             next_power_of_2=lambda n: 1 << (n - 1).bit_length())
    helpers = SimpleNamespace(_decode_tile=None, _decode_value_tile=None, _reduce_partials=MagicMock())
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "triton", triton)
        patch.setitem(sys.modules, "triton.language", language)
        patch.setitem(sys.modules, "inquant.triton_attention", helpers)
        spec.loader.exec_module(kernels)
    monkeypatch.setitem(sys.modules, spec.name, kernels)
    monkeypatch.setattr(inquant.paged_kv, "kernels", kernels, raising=False)
    return kernels


@pytest.mark.parametrize("model", run_32k.MODELS)
@pytest.mark.parametrize("mismatch", [False, True])
def test_iq_probe_observes_the_kernel_launch(model, mismatch, decode_dispatcher, monkeypatch):
    import torch
    import benchmark_worker
    from inquant.paged_kv.layout import PageLayout

    cfg = run_32k.MODELS[model]
    heads, kv_heads = cfg.heads // cfg.tp, cfg.kv_heads // cfg.tp
    layout = PageLayout(64, kv_heads, value_group_size=cfg.group)
    layers = [dict(name=str(i), backend="CUSTOM", sealed_pages=511, check_k_by_layer=True,
                   value_group_size=cfg.group) for i in range(cfg.layers)]
    state = SimpleNamespace(tile=cfg.tile, seal_batch_pages=cfg.seal)
    context = {row["name"]: SimpleNamespace(impl=SimpleNamespace(state=state)) for row in layers}
    worker = benchmark_worker.BenchmarkReporter()
    worker.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=context))
    monkeypatch.setattr(benchmark_worker.MemoryReporter, "inquant_v2_report", lambda self: dict(
        layers=layers, pool_reserved_bytes=cfg.gib * 2**30, model_runner_v2=True, worker="vllm_hcu.test"))

    # A mismatched launch must be rejected even when every layer reports the expected tile.
    actual_tile = cfg.tile
    if mismatch:
        actual_tile = 64 if cfg.tile == 32 else 32
    original = decode_dispatcher._paged_partials
    assert worker.inquant_v2_report()["launch_probe"]["warm_launch"] is None
    query = torch.empty(1, heads, 128, dtype=torch.bfloat16, device="meta")
    cache = torch.empty(512, layout.page_bytes, dtype=torch.uint8, device="meta")
    blocks = torch.arange(512, dtype=torch.int32, device="meta")
    workspace = SimpleNamespace(acquire=lambda shape, device: torch.empty(shape, device=device))
    decode_dispatcher.paged_decode(query, cache, blocks, query.new_empty(2, kv_heads, 64, 128),
                                   510, 0, 0, layout, workspace, 128 ** -0.5,
                                   input_precision="ieee", tile=actual_tile)
    assert decode_dispatcher._paged_partials is original
    original.__getitem__.return_value.assert_called_once()
    report = worker.inquant_v2_report()
    assert report["launch_probe"]["warm_launch"] == dict(
        tile=actual_tile, pages=510, grid=[kv_heads, 511], workspace=[heads, 511, 130], restored=True)
    if mismatch:
        with pytest.raises(ValueError, match="Unexpected iq worker configuration"):
            benchmark_results.check_launch(report, cfg, "iq")
    else:
        benchmark_results.check_launch(report, cfg, "iq")


def test_operator_hashes_cover_the_installed_sources(tmp_path, monkeypatch):
    """Every measured operator lives in an installable package."""
    config = run_32k.RUNTIME
    verify_runtime.verify_source(config)
    for name in ("_fused_key_codec", "_k_reconstruction", "kernels", "packing", "layout"):
        assert f"inquant/paged_kv/{name}.py" in config["modules_sha256"]
    assert "inquant_vllm_v2/paged_attention.py" in config["modules_sha256"]
    # A changed installed operator must fail the preflight even if the checkout matches.
    from shutil import copytree
    for package, source in verify_runtime.SOURCES.items():
        copytree(source, tmp_path / package)
    entry = SimpleNamespace(value="inquant_vllm_v2:register", load=lambda: lambda: None)
    monkeypatch.setattr(verify_runtime.importlib.metadata, "entry_points", lambda **kw: [entry])
    monkeypatch.setattr(verify_runtime.importlib.util, "find_spec",
                        lambda package: SimpleNamespace(origin=str(tmp_path / package / "__init__.py")))
    verify_runtime.verify_source(config, installed=True)
    (tmp_path / "inquant/paged_kv/kernels.py").write_bytes(b"# stale installation")
    with pytest.raises(ValueError, match="kernels.py"):
        verify_runtime.verify_source(config, installed=True)


def test_missing_worker_module_stops_preflight_plan_and_child(monkeypatch):
    import arm

    monkeypatch.delitem(run_32k.RUNTIME["modules_sha256"], "inquant_vllm_v2/report.py")
    monkeypatch.setattr(sys, "argv", ["run_32k.py", "--model", "Qwen2.5-7B-Instruct", "--dry-run"])
    with pytest.raises(ValueError, match="module manifest"):
        verify_runtime.verify_source(run_32k.RUNTIME, installed=True)
    with pytest.raises(ValueError, match="module manifest"):
        run_32k.main()
    with pytest.raises(ValueError, match="module manifest"):
        arm.main()


@pytest.mark.parametrize("script", sorted(verify_runtime.BENCHMARK_SCRIPTS))
def test_mixed_32k_scripts_fail_before_model_loading(script, tmp_path, monkeypatch):
    import arm

    config = run_32k.RUNTIME
    for name in verify_runtime.BENCHMARK_SCRIPTS:
        (tmp_path / name).write_bytes((ROOT / name).read_bytes())
    monkeypatch.setattr(verify_runtime, "HERE", tmp_path)
    baseline = verify_runtime.verify_benchmark(config)
    manifest = config["benchmark_scripts_sha256"].copy()
    del manifest[script]
    incomplete = dict(config, benchmark_scripts_sha256=manifest)
    assert verify_runtime.benchmark_identity(incomplete) != baseline
    with pytest.raises(ValueError, match="complete"):
        verify_runtime.verify_source(incomplete)

    (tmp_path / script).write_bytes(b"# mixed checkout")
    with pytest.raises(ValueError, match=script):
        verify_runtime.verify_source(config, installed=True)
    with pytest.raises(ValueError, match=script):
        run_32k.plan("Qwen2.5-7B-Instruct", ["h1"], tmp_path, tmp_path)
    with pytest.raises(ValueError, match=script):
        arm.main()


def test_child_records_benchmark_identity_separately_from_build(tmp_path, monkeypatch):
    import arm

    model = "Qwen2.5-7B-Instruct"
    cfg = run_32k.MODELS[model]
    config = dict(model_type="qwen2", num_attention_heads=cfg.heads, num_key_value_heads=cfg.kv_heads,
                  num_hidden_layers=cfg.layers, hidden_size=128 * cfg.heads)
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf8")
    spec = run_32k.plan(model, ["h1"], tmp_path, tmp_path)
    job = spec["jobs"][0]
    monkeypatch.setattr(sys, "argv", ["arm.py", model, job["round"], job["method"], *job["args"]])
    monkeypatch.setattr(arm, "verify_source", lambda config, installed: verify_runtime.verify_benchmark(config))
    monkeypatch.setattr(run_validation, "runtime_versions", lambda: run_32k.RUNTIME["environment"])
    monkeypatch.setattr(run_validation, "configure_runtime", lambda args: None)

    async def benchmark(args):
        return {"build_sha256": "a" * 64}

    saved = {}
    monkeypatch.setattr(run_validation, "benchmark", benchmark)
    monkeypatch.setattr(run_validation, "finish_validation", lambda path, result: saved.update(result))
    arm.main()
    assert saved == {"build_sha256": "a" * 64, "benchmark_sha256": spec["benchmark_sha256"]}


def test_method_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("INQUANT_V2_TILE", "16")
    monkeypatch.setenv("INQUANT_V2_AUDIT_PAGES", "1")
    monkeypatch.setenv("TQ_OVERLAY", "stale")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "2")
    for method in run_32k.METHODS:
        env = run_32k.environment(method, tmp_path)
        assert env["OMP_NUM_THREADS"] == "2"
        assert "INQUANT_V2_TILE" not in env and env["HIP_VISIBLE_DEVICES"] == "2"
        assert not any(key.startswith("INQUANT_") for key in env)
        if method == "iq":
            assert env["PYTHONPATH"] == run_32k.environment("bf16")["PYTHONPATH"]
        assert ("TQ_OVERLAY" in env) == method.startswith("tq")
        if method.startswith("tq"):
            assert env["PYTHONPATH"].split(os.pathsep)[0] == str(tmp_path)
    assert os.environ["TQ_OVERLAY"] == "stale"


def test_signed_change_from_individual_rounds():
    def row(iq, ref):
        return {m: {"median_e2e_s": t} for m, t in (("iq", iq), ("tq4", ref), ("tq3", iq))}
    pairs = {"h1": row(9, 10), "h2": row(22, 20)}
    result = benchmark_results.summarize("example", pairs)["comparisons"]
    assert result["tq4"]["latency_change_pct"] == pytest.approx({"h1": -10, "h2": 10})
    assert result["tq4"]["mean_change_pct"] == pytest.approx(0)
    assert result["tq3"]["mean_change_pct"] == 0


def test_completed_arm_with_failed_teardown_cannot_enter_timing_table(tmp_path, monkeypatch):
    from contextlib import nullcontext
    import compare_validation

    monkeypatch.setitem(sys.modules, "turboquant", SimpleNamespace(overlay=lambda: nullcontext(tmp_path)))
    monkeypatch.setattr(compare_validation, "PasskeyVerifier", lambda path: SimpleNamespace(identity={}))
    monkeypatch.setattr(verify_runtime, "verify_prompts", lambda *args: None)
    monkeypatch.setattr(run_validation, "benchmark_identity", lambda *args: "a" * 64)

    def run(command, **kwargs):
        if "stdout" in kwargs:
            kwargs["stdout"].write("INQUANT_SHUTDOWN_BEGIN timeout=60.0\n[shutdown] MPClient: complete\n"
                                   "INQUANT_SHUTDOWN_END\nException ignored in: <function AsyncLLM.__del__>\n")

    monkeypatch.setattr(run_32k.subprocess, "run", run)
    output = tmp_path / "run"
    spec = run_32k.plan("Qwen2.5-7B-Instruct", ["h1"], tmp_path, output)
    with pytest.raises(RuntimeError, match="async_llm_finalizer"):
        run_32k.execute(spec, tmp_path, output)
    assert not (output / "summary.json").exists()


def test_reject_inconsistent_timestamps_and_inputs():
    stream = [{"elapsed_s": float(i), "token_count": 1} for i in range(1, 129)]
    row = dict(prompt_sha256="a" * 64, output_token_ids=list(range(128)), output_tokens=128,
               correct=True, passkey=12345, prompt_tokens=32640, stream_updates=stream,
               ttft_s=1, e2e_s=128, mean_decode_s=1, output_tokens_per_s=1)
    inputs, generations = {}, {}
    benchmark_results.check_request(row, 12345, "iq", inputs, generations)
    with pytest.raises(ValueError, match="Input mismatch"):
        benchmark_results.check_request(dict(row, prompt_sha256="b" * 64), 12345, "tq4", inputs, generations)
    stream[1]["elapsed_s"] = 1
    with pytest.raises(ValueError, match="stream timing"):
        benchmark_results.check_request(row, 12345, "iq", inputs, generations)


def test_qwen3_template_and_prompt_must_match_frozen_inputs(tmp_path):
    config = tmp_path / "tokenizer_config.json"
    config.write_text(json.dumps({"chat_template": "frozen"}), encoding="utf-8")
    verifier = SimpleNamespace(config={"model_type": "qwen3"}, prompt_hash=lambda length, key: "b" * 64,
                               tokenizer=SimpleNamespace(get_chat_template=lambda: "frozen"))
    runtime = {"prompt_sha256": {"qwen3": {"28471": "b" * 64}}}
    verify_runtime.verify_prompts("Qwen3-8B", tmp_path, runtime, verifier)
    verifier.tokenizer.get_chat_template = lambda: "frozen "
    with pytest.raises(ValueError, match="template"):
        verify_runtime.verify_prompts("Qwen3-8B", tmp_path, runtime, verifier)
    verifier.tokenizer.get_chat_template = lambda: "frozen"
    verifier.prompt_hash = lambda length, key: "c" * 64
    with pytest.raises(ValueError, match="prompt mismatch"):
        verify_runtime.verify_prompts("Qwen3-8B", tmp_path, runtime, verifier)


@pytest.mark.parametrize("defect,reason", [
    ("digest", "missing_or_mismatched_result"), ("missing", "missing_or_mismatched_result"),
    ("benchmark", "32K benchmark identity"), ("no_benchmark", "32K benchmark identity"),
    ("protocol", "passkey protocol"), ("build", "benchmark build"), ("tokenizer", "tokenizer"),
    ("digit", "Decoded answer"), ("unknown", "Unmapped token"), ("prompt", "prompt differs"),
    ("rate", "output rate"), ("timing", "32K timing scope"), ("round", "Unexpected round"),
    ("policy", "request configuration"), ("kv", "per-rank KV"), ("peak", "peak or increment"),
])
def test_parent_rejects_inconsistent_arm_before_summary(tmp_path, monkeypatch, defect, reason):
    """Simulate one successful child. Even matching JSON/log hashes cannot prove correctness."""
    from contextlib import nullcontext
    import compare_validation
    import turboquant

    model = "Qwen2.5-7B-Instruct"
    cfg = run_32k.MODELS[model]
    (tmp_path / "config.json").write_text("{}", encoding="utf8")
    cache = cache_report(cfg, "bf16")
    cache.update(device_memory_peak_allocated_bytes=4 * 2**30)
    before = dict(allocated_bytes=2**31, reserved_bytes=2**31, peak_allocated_bytes=2**31, peak_reserved_bytes=2**31)
    after = dict(before, peak_allocated_bytes=3 * 2**30, peak_reserved_bytes=4 * 2**30)
    output = tmp_path / "round"
    spec = run_32k.plan(model, ["h1"], tmp_path, output)
    keys = run_32k.KEYS["h"]
    verifier = object.__new__(compare_validation.PasskeyVerifier)
    verifier.config = {}
    verifier.stops, verifier.vocabulary = [10], frozenset(range(11))
    verifier.identity = dict(transformers="test", tokenizers="test", files={}, chat_template_sha256=None)
    verifier.tokenizer = SimpleNamespace(decode=lambda ids, **kw: "".join(str(i) for i in ids if i != 10))
    verifier.prompt_hash = lambda length, key: "d" * 64
    monkeypatch.setattr(turboquant, "overlay", lambda: nullcontext(tmp_path))
    monkeypatch.setattr(compare_validation, "PasskeyVerifier", lambda path: verifier)
    monkeypatch.setattr(verify_runtime, "verify_prompts", lambda *args: None)
    monkeypatch.setattr(run_validation, "benchmark_identity", lambda *args: "a" * 64)

    def row(index, warmup=False):
        key = keys[index]
        digits = list(map(int, str(key)))
        item = dict(trial=("warmup-" if warmup else "") + f"32640-{index}", passkey=key,
                    prompt_sha256="d" * 64, prompt_tokens=32640, output_tokens=128,
                    output_token_ids=digits + [10] * 123, answer_token_ids=digits, text=str(key),
                    correct=True, answer_before_eos=str(key), finish_reason="length",
                    stream_updates=[dict(token_count=1, elapsed_s=i) for i in range(1, 129)],
                    ttft_s=1, mean_decode_s=1, e2e_s=128, output_tokens_per_s=1)
        if not warmup:
            item.update(allocator_memory=run_validation.allocator_peak(before, after.copy()),
                        memory=run_validation.effective_bytes(cache, "bf16", 32767))
        return item

    def child(command, **kwargs):
        if "stdout" not in kwargs:
            return
        assert command[6] == "bf16"
        config = dict(vars(run_validation.arguments(command[7:])), audit_pages=False)
        data = dict(config=config, cache=cache, passkey_protocol=run_validation.PASSKEY_PROTOCOL,
                    benchmark_sha256=spec["benchmark_sha256"],
                    passkey_stop_token_ids=[10], tokenizer_identity=dict(verifier.identity), build_sha256="a" * 64,
                    versions=run_32k.RUNTIME["environment"], max_model_len=32768, ignore_eos=True,
                    fixed_output_length=True, warmup_requests=[row(i, True) for i in range(2)],
                    requests=[row(i) for i in range(5)], timing_scope=dict(benchmark_results.TIMING_SCOPE))
        last = data["requests"][-1]
        if defect == "digit":
            last["output_token_ids"][0] = last["answer_token_ids"][0] = 1
        elif defect == "unknown":
            last["output_token_ids"][-1] = 99
        elif defect == "rate":
            last["output_tokens_per_s"] = 1000000
        elif defect == "prompt":
            data["warmup_requests"][0]["prompt_sha256"] = "0" * 64
        elif defect == "protocol":
            del data["passkey_protocol"]
        elif defect == "build":
            data["build_sha256"] = "b" * 64
        elif defect == "benchmark":
            data["benchmark_sha256"] = "0" * 64
        elif defect == "no_benchmark":
            del data["benchmark_sha256"]
        elif defect == "tokenizer":
            data["tokenizer_identity"]["transformers"] = "unexpected"
        elif defect == "timing":
            data["timing_scope"]["start"] = "first_delivered_token"
        elif defect == "round":
            config["output"] = output / "h2-bf16.json"
        elif defect == "policy":
            config["donor_policy"] = "neighbors"
        elif defect == "kv":
            for item in data["requests"]:
                item["memory"]["effective_kv_bytes"] = item["memory"]["active_page_capacity_bytes"]
        elif defect == "peak":
            alloc = last["allocator_memory"]
            alloc["after"]["peak_allocated_bytes"] = alloc["peak_extra_allocated_bytes"]
        digest = run_validation.write_result(output / "h1-bf16.json", data)
        log = kwargs["stdout"]
        log.write("INQUANT_SHUTDOWN_BEGIN timeout=60.0\n[shutdown] MPClient: complete\nINQUANT_SHUTDOWN_END\n")
        if defect != "missing":
            log.write("INQUANT_RESULT_SHA256 " + ("0" * 64 if defect == "digest" else digest) + "\n")

    monkeypatch.setattr(run_32k.subprocess, "run", child)
    with pytest.raises(RuntimeError, match=reason):
        run_32k.execute(spec, tmp_path, output)
    assert not (output / "summary.json").exists()


def cache_report(cfg, method, *, pages=None):
    from inquant.paged_kv.layout import PageLayout
    import turboquant

    heads = cfg.kv_heads // cfg.tp
    layers, size = [], 0
    block = 128 if method.startswith("tq") else 64
    if pages is None:
        pages = 513 if method == "iq" else 32768 // block
    physical = pages * (block // 64)
    for i in range(cfg.layers):
        if method == "iq":
            width = PageLayout(64, heads, value_group_size=cfg.group).page_bytes
            payload = 64 * heads * 96
            layer = dict(backend="CUSTOM", dtype="torch.uint8", active_tokens=32767, sealed_pages=511,
                         shape=[pages, 1, 1, width], strides=[width, width, width, 1],
                         page_payload_bytes=payload, page_metadata_bytes=width - payload,
                         exact_bf16_reserved_bytes=68 * 4 * heads * 128)
        elif method.startswith("tq") and 2 <= i < cfg.layers - 2:
            width = turboquant.WIDTH[run_32k.DTYPES[method]]
            layer = dict(backend="TURBOQUANT", dtype="torch.uint8", shape=[physical, heads, 64, width],
                         strides=[64 * heads * width, width, heads * width, 1])
        else:
            layer = dict(backend="FLASH_ATTN", dtype="torch.bfloat16", shape=[physical, 2, 64, heads, 128],
                         strides=[128 * heads * 128, 64 * heads * 128, heads * 128, 128, 1])
        page = layer["strides"][0] * (block // 64) * (2 if layer["dtype"] == "torch.bfloat16" else 1)
        layers.append(dict(layer, name=f"model.layers.{i}.attn", storage_offset_bytes=size, page_bytes=page))
        size += page * pages
    return dict(layers=layers, block_size=block, pool_pages=pages, pool_reserved_bytes=size,
                worker="vllm_hcu.test", model_runner_v2=True, decode_workspace_bytes=0)


@pytest.mark.parametrize("model", run_32k.MODELS)
@pytest.mark.parametrize("method", run_32k.METHODS)
def test_kv_geometry_matches_each_worker_and_rejects_wrong_layer(model, method):
    import turboquant

    cfg = run_32k.MODELS[model]
    report = cache_report(cfg, method)
    compute = turboquant.effective_bytes if method.startswith("tq") else run_validation.effective_bytes
    expected = compute(report, method, 32767)
    assert benchmark_results.check_layout(report, cfg, method, 32767) == expected
    assert expected["active_page_capacity_bytes"] != expected["effective_kv_bytes"]
    if cfg.gib * 2**30 > report["pool_reserved_bytes"]:
        with pytest.raises(ValueError, match="KV pool"):
            benchmark_results.check_layout(dict(report, pool_reserved_bytes=cfg.gib * 2**30), cfg, method, 32767)
    if method == "iq":
        # Page zero is unavailable even though a 512-page allocation appears to fit 32K tokens.
        with pytest.raises(ValueError, match="KV pool"):
            benchmark_results.check_layout(cache_report(cfg, method, pages=512), cfg, method, 32767)
    layer = report["layers"][0]
    if method.startswith("tq"):
        layer["backend"] = "TURBOQUANT"
    elif method == "iq":
        layer["page_metadata_bytes"] += 1
    else:
        layer["storage_offset_bytes"] = report["layers"][1]["storage_offset_bytes"]
    with pytest.raises(ValueError, match="KV"):
        benchmark_results.check_layout(report, cfg, method, 32767)


@pytest.mark.parametrize("method,pages", [("iq", 513), ("tq3", 257)])
def test_declared_pool_cannot_omit_recorded_padding(method, pages):
    cfg = run_32k.MODELS["Qwen2.5-72B-Instruct"]
    report = cache_report(cfg, method, pages=pages)
    size = report["pool_reserved_bytes"]
    assert size % 4096 == 2048
    names = [layer["name"] for layer in report["layers"]]
    report.update(pool_storages=[dict(layers=names, size_bytes=size + 2048)],
                  pool_descriptors=[dict(layers=names, size_bytes=size)])
    benchmark_results.check_layout(dict(report, pool_reserved_bytes=size + 2048), cfg, method, 32767)
    with pytest.raises(ValueError, match="pool size"):
        benchmark_results.check_layout(report, cfg, method, 32767)


def split_layer_storages(report, *, align):
    # Independent layers have identical local offsets even when their allocations differ.
    stores, descriptors = [], []
    for layer in report["layers"]:
        layer["storage_offset_bytes"] = 0
        size = report["pool_pages"] * layer["page_bytes"]
        stores.append(dict(layers=[layer["name"]], size_bytes=(size + 4095) // 4096 * 4096 if align else size))
        descriptors.append(dict(layers=[layer["name"]], size_bytes=size, offset_bytes=0,
                                layer_stride_bytes=size, block_stride_bytes=layer["page_bytes"]))
    report.update(pool_storages=stores, pool_descriptors=descriptors,
                  pool_reserved_bytes=sum(store["size_bytes"] for store in stores))


@pytest.mark.parametrize("method", run_32k.METHODS)
def test_four_way_accepts_independent_layer_storages(method):
    cfg = run_32k.MODELS["Qwen2.5-7B-Instruct"]
    report = cache_report(cfg, method)
    expected = benchmark_results.check_layout(report, cfg, method, 32767)
    split_layer_storages(report, align=False)
    assert benchmark_results.check_layout(report, cfg, method, 32767) == expected


@pytest.mark.parametrize("fault", ["alias", "owner", "stride", "extent", "padding"])
def test_validate_each_aligned_layer_even_when_storage_total_matches(fault):
    cfg = run_32k.MODELS["Qwen2.5-7B-Instruct"]
    report = cache_report(cfg, "iq")
    split_layer_storages(report, align=True)
    benchmark_results.check_layout(report, cfg, "iq", 32767)
    first, last = report["pool_storages"][0], report["pool_storages"][-1]
    descriptor = report["pool_descriptors"][-1]
    if fault == "alias":
        first["layers"].extend(last["layers"])
        first["size_bytes"] += last["size_bytes"]
        report["pool_storages"].pop()
    elif fault == "owner":
        last["layers"] = first["layers"]
    elif fault == "stride":
        descriptor["block_stride_bytes"] -= 1
    elif fault == "extent":
        descriptor["size_bytes"] -= 1
    else:
        # Both views still fit, but neither allocation has its actual aligned size.
        first["size_bytes"] += 1
        last["size_bytes"] -= 1
    with pytest.raises((ValueError, RuntimeError), match="KV|storage"):
        benchmark_results.check_layout(report, cfg, "iq", 32767)


@pytest.mark.parametrize("method", run_32k.DTYPES)
def test_ordinary_comparison_checks_turboquant_identity_and_each_request(method, tmp_path):
    from compare_validation import check_turboquant
    import turboquant

    cfg = run_32k.MODELS["Qwen2.5-7B-Instruct"]
    shape = (cfg.kv_heads, 128, cfg.layers)
    mode, splits = run_32k.DTYPES[method], getattr(cfg, method)
    launch = dict(bits=int(method[2]), value_bits=int(method[2]), nc=1, splits=splits, tile=4,
                  grid=[1, cfg.heads, splits], workspace=[1, cfg.heads, splits, 129], restored=True)
    log = tmp_path / "run.log"
    log.write_text(f"WARM_LAUNCH {launch}\n", encoding="utf8")
    cache = cache_report(cfg, method)
    cache["launch_probe"] = dict(tq=[splits] * (cfg.layers - 4), iq=[], warm_launch=launch)
    cache["device_memory_peak_allocated_bytes"] = 2**31
    snapshot = dict(allocated_bytes=2**31, reserved_bytes=2**31, peak_allocated_bytes=2**31, peak_reserved_bytes=2**31)
    keys = run_32k.KEYS["h"]
    stream = [dict(token_count=1, elapsed_s=i) for i in range(1, 129)]
    rows = [dict(passkey=key, prompt_sha256=f"{key:064x}", prompt_tokens=32640, output_tokens=128,
                 correct=True, output_token_ids=list(range(128)), stream_updates=stream, ttft_s=1,
                 e2e_s=128, mean_decode_s=1, output_tokens_per_s=1,
                 allocator_memory=run_validation.allocator_peak(snapshot, snapshot),
                 memory=turboquant.effective_bytes(cache, mode, 32767)) for key in keys]
    config = dict(mode=mode, keys=keys, tensor_parallel_size=cfg.tp, block_size=64, platform="dcu",
                  kv_cache_memory_bytes=cfg.gib * 2**30)
    result = dict(config=config, cache=cache, max_model_len=32768, ignore_eos=True, fixed_output_length=True,
                  timing_scope=benchmark_results.TIMING_SCOPE, warmup_requests=rows[:2], requests=rows)
    check_turboquant(result, shape, log, cfg.heads)

    # Even a matching launch record cannot turn a BF16 allocation into TurboQuant.
    native = dict(cache_report(cfg, "bf16"), launch_probe=cache["launch_probe"])
    with pytest.raises(ValueError, match="KV layout"):
        check_turboquant(dict(result, cache=native), shape, log, cfg.heads)
    rows[-1]["memory"]["effective_kv_bytes"] += 1
    with pytest.raises(ValueError, match="per-rank KV"):
        check_turboquant(result, shape, log, cfg.heads)
    rows[-1]["memory"]["effective_kv_bytes"] -= 1
    log.write_text("", encoding="utf8")
    with pytest.raises(ValueError, match="Missing warmup launch"):
        check_turboquant(result, shape, log, cfg.heads)


def test_log_must_confirm_one_warm_launch_per_rank(tmp_path):
    log = tmp_path / "h1-iq.log"
    launch = {"tile": 16, "restored": True}
    reports = [{"launch_probe": {"warm_launch": launch}}] * 2
    lines = [f"(Worker {rank}) WARM_LAUNCH {launch}\n" for rank in range(2)]
    log.write_text("".join(lines), encoding="utf8")
    benchmark_results.check_launch_log(log, reports, "iq")
    for bad in (lines[0], "".join(lines * 2), "".join(lines).replace("16", "32"), "WARM_LAUNCH"):
        log.write_text(bad, encoding="utf8")
        with pytest.raises(ValueError, match="warmup launch"):
            benchmark_results.check_launch_log(log, reports, "iq")


def test_allocator_peak_must_match_reset_increment_and_bounds():
    report = dict(pool_reserved_bytes=100, device_memory_peak_allocated_bytes=450)
    before = dict(allocated_bytes=200, peak_allocated_bytes=200, reserved_bytes=300, peak_reserved_bytes=300)
    after = dict(allocated_bytes=220, peak_allocated_bytes=400, reserved_bytes=320, peak_reserved_bytes=420)
    snapshot = run_validation.allocator_peak(before, after)
    assert benchmark_results.allocation_peak(snapshot, report) == 400
    for change in (dict(after=dict(after, peak_allocated_bytes=200)), dict(peak_extra_reserved_bytes=0),
                   dict(before=dict(before, peak_reserved_bytes=310)), dict(after=dict(after, reserved_bytes=440)),
                   dict(after=dict(after, peak_reserved_bytes=390), peak_extra_reserved_bytes=90)):
        with pytest.raises(ValueError, match="peak"):
            benchmark_results.allocation_peak(dict(snapshot, **change), report)


def test_parent_rechecks_rounds_and_method_order(tmp_path):
    model = "Qwen2.5-7B-Instruct"
    output = tmp_path / "out"
    spec = run_32k.plan(model, ["h1", "h2"], tmp_path, output)
    with pytest.raises(ValueError, match="method order"):
        run_32k.execute(dict(spec, jobs=spec["jobs"][::-1]), tmp_path, output)
    with pytest.raises(ValueError, match="rounds"):
        run_32k.execute(run_32k.plan(model, ["h1", "h1"], tmp_path, output), tmp_path, output)


@pytest.mark.parametrize("source,target", [
    (None, None),
    ("h1-iq/32640-0", "h1-iq/32640-1"),
    ("h1-iq/warmup-32640-1", "h1-iq/32640-1"),
    ("h1-iq/32640-2", "h1-tq4/32640-2"),
    ("h1-iq/warmup-32640-0", "h1-tq3/warmup-32640-0"),
    ("h1-tq3/32640-3", "h2-tq3/32640-3"),
])
def test_parent_checks_each_request_timing_before_summary(tmp_path, monkeypatch, source, target):
    from contextlib import nullcontext
    import compare_validation
    import turboquant

    model = "Qwen2.5-7B-Instruct"
    (tmp_path / "config.json").write_text("{}", encoding="utf8")
    output = tmp_path / "out"
    spec = run_32k.plan(model, ["h1", "h2"], tmp_path, output)
    monkeypatch.setattr(turboquant, "overlay", lambda: nullcontext(tmp_path))
    monkeypatch.setattr(verify_runtime, "verify_prompts", lambda *args: None)
    monkeypatch.setattr(run_validation, "benchmark_identity", lambda *args: "a" * 64)
    verifier = SimpleNamespace(identity={}, check=lambda result: None)
    monkeypatch.setattr(compare_validation, "PasskeyVerifier", lambda path: verifier)
    monkeypatch.setattr(benchmark_results, "audit", lambda *a, **kw: {"median_e2e_s": 1.0})

    def child(command, **kwargs):
        if "stdout" not in kwargs:
            return
        block, method = command[5:7]
        args = run_validation.arguments(command[7:])
        args.mode = run_32k.DTYPES.get(method, args.mode)

        def row(trial):
            # All outputs, TTFTs and end times match. Only one interior timestamp varies.
            label = f"{block}-{method}/{trial}"
            stream = [dict(elapsed_s=i, token_count=1) for i in range(1, 129)]
            stream[63]["elapsed_s"] += len(streams) / 1024
            streams[label] = streams[source] if label == target else stream
            return dict(trial=trial, stream_updates=streams[label], output_token_ids=list(range(128)))

        result = dict(config=dict(vars(args), audit_pages=False), passkey_protocol=run_validation.PASSKEY_PROTOCOL,
                      benchmark_sha256=spec["benchmark_sha256"],
                      versions=run_32k.RUNTIME["environment"], tokenizer_identity={}, build_sha256="a" * 64,
                      warmup_requests=[row(f"warmup-32640-{i}") for i in range(2)],
                      requests=[row(f"32640-{i}") for i in range(5)])
        digest = run_validation.write_result(args.output, result)
        kwargs["stdout"].write("INQUANT_SHUTDOWN_BEGIN timeout=60.0\n[shutdown] MPClient: complete\n"
                               f"INQUANT_SHUTDOWN_END\nINQUANT_RESULT_SHA256 {digest}\n")

    streams = {}
    monkeypatch.setattr(run_32k.subprocess, "run", child)
    if source is None:
        run_32k.execute(spec, tmp_path, output)
        assert (output / "summary.json").is_file()
        return
    with pytest.raises(RuntimeError, match=f"Repeated timing trace: {target} matches {source}"):
        run_32k.execute(spec, tmp_path, output)
    assert not (output / "summary.json").exists()
