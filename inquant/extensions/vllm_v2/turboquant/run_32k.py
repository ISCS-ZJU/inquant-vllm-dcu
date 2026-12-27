"""Run the frozen, four-way 32K latency comparison on a local DCU checkpoint."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import NamedTuple


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNTIME = json.loads((HERE / "runtime.json").read_text(encoding="utf-8"))


class Model(NamedTuple):
    tp: int
    gib: int
    group: int
    layers: int
    heads: int
    kv_heads: int
    tile: int
    seal: int
    tq4: int
    tq3: int


# Global layer / Q-head / KV-head counts, before tensor parallelism.
GEOMETRY = {
    "Qwen2.5-7B-Instruct": (28, 28, 4),
    "Qwen3-8B": (36, 32, 8),
    "Qwen2.5-32B-Instruct": (64, 40, 8),
    "Qwen3-32B": (64, 64, 8),
    "Qwen3-14B": (40, 40, 8),
    "Qwen2.5-72B-Instruct": (80, 64, 8),
}
MODELS = {
    name: Model(cfg["tp"], cfg["kv_pool_gib"], cfg["value_group"], *GEOMETRY[name],
                cfg["tile"], cfg["seal_batch_pages"], cfg["tq4_splits"], cfg["tq3_splits"])
    for name, cfg in RUNTIME["models"].items()
}
ROUNDS = ("h1", "h2", "o1", "o2")
KEYS = {"h": [28471, 96135, 35708, 71624, 53089], "o": [87264, 31957]}
METHODS = ("bf16", "iq", "tq4", "tq3")
DTYPES = {"tq4": "turboquant_4bit_nc", "tq3": "turboquant_3bit_nc"}
ENV = {
    "OMP_NUM_THREADS": "2",
    "VLLM_LOGGING_LEVEL": "INFO",
    "VLLM_PLUGINS": "hcu,hcu_model,hcu_ops,inquant_v2",
    "VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "VLLM_HOST_IP": "127.0.0.1", "NCCL_SOCKET_IFNAME": "lo",
    "GLOO_SOCKET_IFNAME": "lo", "NCCL_IB_DISABLE": "1",
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
}


def validation_args(model, block, method, weights, result):
    """Build arguments for scripts/run_validation.py, using its native BF16 parser for TQ."""
    cfg = MODELS[model]
    args = [
        "--model", weights, "--platform", "dcu", "--tensor-parallel-size", cfg.tp,
        "--kv-cache-memory-bytes", cfg.gib * 2**30, "--max-model-len", 32768,
        "--prompt-lengths", 32640, "--decode-tokens", 128, "--keys", *KEYS[block[0]],
        "--warmups-per-length", 2, "--repetitions", 5, "--block-size", 64,
        "--value-group-size", cfg.group, "--measure-memory-peaks", "--output", result,
    ]
    if method == "iq":
        args += ["--mode", "InQuant_DCU", "--tile", cfg.tile, "--seal-batch-pages", cfg.seal,
                 "--donor", "triton", "--donor-policy", "min_error", "--borrow-pairs", "adaptive",
                 "--adaptive-k-writer", "triton", "--value-backend", "triton", "--share-adaptive-k",
                 "--check-k-by-layer"]
    elif method == "bf16":
        args += ["--mode", "bf16", "--tile", 32]
    elif method in DTYPES:
        args += ["--mode", "bf16"]
    else:
        raise ValueError(method)
    return list(map(str, args))


def plan(model, rounds, weights, output):
    from verify_runtime import verify_benchmark

    benchmark = verify_benchmark(RUNTIME)
    cfg = MODELS[model]
    jobs = []
    for block in rounds:
        for method in METHODS if block.endswith("1") else reversed(METHODS):
            result = output / f"{block}-{method}.json"
            job = {
                "round": block, "method": method,
                "args": validation_args(model, block, method, weights, result),
            }
            if method in DTYPES:
                job.update(kv_cache_dtype=DTYPES[method], splits=getattr(cfg, method))
            jobs.append(job)
    return {
        "model": model, "parameters": cfg._asdict(), "rounds": rounds,
        "common_environment": ENV,
        "benchmark_sha256": benchmark,
        "manifest_sha256": RUNTIME["models"][model]["manifest_sha256"],
        "jobs": jobs,
    }


def environment(method=None, overlay=None):
    # Keep driver, HIP and device visibility variables unchanged for the four arms.
    env = {k: v for k, v in os.environ.items() if not k.startswith("INQUANT_") and k != "TQ_OVERLAY"}
    env.update(ENV)
    paths = [str(HERE), str(ROOT / "scripts")]
    if method in DTYPES:
        if overlay is None:
            raise ValueError("Missing TQ dispatch directory")
        env["TQ_OVERLAY"] = str(overlay)
        paths.insert(0, str(overlay))
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def execute(spec, weights, output):
    model = spec["model"]
    rounds = spec["rounds"]
    if (not rounds or tuple(rounds) != tuple(b for b in ROUNDS if b in rounds)
            or spec != plan(model, rounds, weights, output)):
        raise ValueError("Unexpected rounds, method order, launch arguments or benchmark identity")

    import turboquant
    from benchmark_results import audit, summarize
    from verify_runtime import verify_prompts
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from compare_validation import PasskeyVerifier, load_result
        from run_validation import arguments, benchmark_identity
    finally:
        sys.path.pop(0)

    output.mkdir(parents=True, exist_ok=False)
    (output / "plan.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    python = [sys.executable, "-B", "-u"]
    subprocess.run([*python, str(HERE / "verify_runtime.py"), "--dcu",
                    "--model", model, "--weights", str(weights)], env=environment(), check=True)
    verifier = PasskeyVerifier(weights)
    verify_prompts(model, weights, RUNTIME, verifier)
    expected_build = benchmark_identity(weights, verifier.identity)
    inputs, generations, rows, measured = {}, {}, {}, set()
    with turboquant.overlay() as overlay:
        for job in spec["jobs"]:
            block, method = job["round"], job["method"]
            tag = f"{block}-{method}"
            log = output / f"{tag}.log"
            print(f"Running {tag}  {log}", flush=True)
            cmd = [*python, str(HERE / "arm.py"), model, block, method, *job["args"]]
            with log.open("x", encoding="utf-8") as stream:
                subprocess.run(cmd, env=environment(method, overlay), check=True,
                               stdout=stream, stderr=subprocess.STDOUT)
            try:
                result = load_result(output / f"{tag}.json", allow_legacy=False)
                if result.get("benchmark_sha256") != spec["benchmark_sha256"]:
                    raise ValueError("Missing or mismatched 32K benchmark identity")
                if (result["build_sha256"] != expected_build or result.get("tokenizer_identity") != verifier.identity
                        or any(result["versions"].get(k) != RUNTIME["environment"][k]
                               for k in ("torch", "triton", "vllm", "vllm_hcu"))):
                    raise ValueError("Unexpected benchmark build, tokenizer or runtime")
                verifier.check(result)
                # Reparse the exact command including defaults, output path and TQ's dtype override.
                args = arguments(job["args"])
                expected = dict(vars(args), model=str(args.model), output=str(args.output),
                                mode=DTYPES.get(method, args.mode), audit_pages=False)
                if result["config"] != expected:
                    raise ValueError("Unexpected round, method or 32K request configuration")
                row = audit(result, MODELS[model], method, KEYS[block[0]], inputs, generations, log=log)
                # Relabelling and rehashing an old result must not create a second timing sample.
                trace = tuple(u["elapsed_s"] for r in result["requests"] for u in r["stream_updates"])
                if trace in measured:
                    raise ValueError("Repeated 32K timing trace")
                measured.add(trace)
            except (OSError, KeyError, ValueError, TypeError, RuntimeError) as error:
                raise RuntimeError(f"Invalid result for {tag}: {error}. See {log}") from error
            rows.setdefault(block, {})[method] = row
            print(f"  median E2E {row['median_e2e_s']:.6f} s", flush=True)
    summary = summarize(model, rows)
    summary.update(prompt_sha256=inputs, benchmark_sha256=spec["benchmark_sha256"])
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["comparisons"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--weights", type=Path, help="local checkpoint directory")
    parser.add_argument("--output", type=Path, help="new output directory")
    parser.add_argument("--round", choices=("all", *ROUNDS), default="all")
    parser.add_argument("--dry-run", action="store_true", help="print the plan only, no DCU or writes")
    args = parser.parse_args()
    if not args.dry_run and (not args.weights or not args.output):
        parser.error("Pass --weights and --output for a DCU run")
    weights = args.weights.resolve() if args.weights else Path("<weights>")
    output = args.output.resolve() if args.output else Path("<output>")
    rounds = ROUNDS if args.round == "all" else (args.round,)
    spec = plan(args.model, rounds, weights, output)
    if args.dry_run:
        print(json.dumps(spec, indent=2))
        return
    if not (weights / "config.json").is_file():
        parser.error(f"Missing checkpoint config.json in {weights}")
    if output.exists():
        parser.error(f"Use a new output directory: {output}")
    execute(spec, weights, output)


if __name__ == "__main__":
    main()
