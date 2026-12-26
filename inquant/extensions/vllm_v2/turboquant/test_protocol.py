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


@pytest.mark.parametrize("model", run_32k.MODELS)
def test_plan_matches_recorded_arms(model, tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    spec = run_32k.plan(model, run_32k.ROUNDS, tmp_path, tmp_path)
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
    ("protocol", "passkey protocol"), ("build", "benchmark build"), ("tokenizer", "tokenizer"),
    ("digit", "Decoded answer"), ("unknown", "Unmapped token"), ("prompt", "prompt differs"),
    ("rate", "output rate"),
])
def test_parent_rejects_inconsistent_arm_before_summary(tmp_path, monkeypatch, defect, reason):
    """Simulate one successful child. Even matching JSON/log hashes cannot prove correctness."""
    from contextlib import nullcontext
    import compare_validation

    model = "Qwen2.5-7B-Instruct"
    cfg = run_32k.MODELS[model]
    output = tmp_path / "round"
    spec = run_32k.plan(model, ["h1"], tmp_path, output)
    keys = run_32k.KEYS["h"]
    verifier = object.__new__(compare_validation.PasskeyVerifier)
    verifier.config = {}
    verifier.stops, verifier.vocabulary = [10], frozenset(range(11))
    verifier.identity = dict(transformers="test", tokenizers="test", files={}, chat_template_sha256=None)
    verifier.tokenizer = SimpleNamespace(decode=lambda ids, **kw: "".join(str(i) for i in ids if i != 10))
    verifier.prompt_hash = lambda length, key: "d" * 64
    monkeypatch.setitem(sys.modules, "turboquant", SimpleNamespace(overlay=lambda: nullcontext(tmp_path)))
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
            item.update(allocator_memory={"after": {"peak_allocated_bytes": 1024}},
                        memory={"effective_kv_bytes": 512})
        return item

    def child(command, **kwargs):
        if "stdout" not in kwargs:
            return
        assert command[6] == "bf16"
        config = dict(mode="bf16", tensor_parallel_size=1, platform="dcu", prompt_lengths=[32640],
                      repetitions=5, warmups_per_length=2, decode_tokens=128, keys=keys, block_size=64,
                      measure_memory_peaks=True, profile_trace=None, kv_cache_memory_bytes=cfg.gib * 2**30)
        cache = dict(decode_workspace_bytes=0, model_runner_v2=True, worker="vllm_hcu.test",
                     pool_reserved_bytes=1024, layers=[dict(backend="FLASH_ATTN", dtype="torch.bfloat16")] * cfg.layers)
        data = dict(config=config, cache=cache, passkey_protocol=run_validation.PASSKEY_PROTOCOL,
                    passkey_stop_token_ids=[10], tokenizer_identity=dict(verifier.identity), build_sha256="a" * 64,
                    versions=run_32k.RUNTIME["environment"], max_model_len=32768, ignore_eos=True,
                    fixed_output_length=True, warmup_requests=[row(i, True) for i in range(2)],
                    requests=[row(i) for i in range(5)])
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
        elif defect == "tokenizer":
            data["tokenizer_identity"]["transformers"] = "unexpected"
        digest = run_validation.write_result(output / "h1-bf16.json", data)
        log = kwargs["stdout"]
        log.write("INQUANT_SHUTDOWN_BEGIN timeout=60.0\n[shutdown] MPClient: complete\nINQUANT_SHUTDOWN_END\n")
        if defect != "missing":
            log.write("INQUANT_RESULT_SHA256 " + ("0" * 64 if defect == "digest" else digest) + "\n")

    monkeypatch.setattr(run_32k.subprocess, "run", child)
    with pytest.raises(RuntimeError, match=reason):
        run_32k.execute(spec, tmp_path, output)
    assert not (output / "summary.json").exists()
