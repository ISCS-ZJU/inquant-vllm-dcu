"""Exercise the public launch plan and fail-closed checks without a DCU."""
import csv
import os
from pathlib import Path
import sys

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


def test_operator_hashes_cover_the_installed_sources(tmp_path, monkeypatch):
    """Every measured operator lives in an installable package."""
    config = run_32k.RUNTIME
    verify_runtime.verify_source(config)
    for name in ("_fused_key_codec", "_k_reconstruction", "kernels", "packing", "layout"):
        assert f"inquant/paged_kv/{name}.py" in config["modules_sha256"]
    assert "inquant_vllm_v2/paged_attention.py" in config["modules_sha256"]
    # A changed installed operator must fail the preflight even if the checkout matches.
    from types import SimpleNamespace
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
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "turboquant", SimpleNamespace(overlay=lambda: nullcontext(tmp_path)))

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
               ttft_s=1, e2e_s=128, mean_decode_s=1)
    inputs, generations = {}, {}
    benchmark_results.check_request(row, 12345, "iq", inputs, generations)
    with pytest.raises(ValueError, match="Input mismatch"):
        benchmark_results.check_request(dict(row, prompt_sha256="b" * 64), 12345, "tq4", inputs, generations)
    stream[1]["elapsed_s"] = 1
    with pytest.raises(ValueError, match="stream timing"):
        benchmark_results.check_request(row, 12345, "iq", inputs, generations)
