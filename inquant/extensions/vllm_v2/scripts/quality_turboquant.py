"""TurboQuant quality runs share the 32K backend, not its workload or timing settings."""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from run_validation import check_pool, create_async_engine

# Load the repository's pinned backend helpers, also available to spawned Workers.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "turboquant"))
try:
    import turboquant
    from benchmark_results import check_launch
    from run_32k import DTYPES, MODELS, RUNTIME, environment
    from verify_runtime import verify_dcu, verify_source
finally:
    sys.path.pop(0)

METHODS = {dtype: method for method, dtype in DTYPES.items()}


def launch(mode, argv):
    """Select the HCU plugin before the child imports vLLM. Never edit the installed copy."""
    if os.environ.get("TQ_OVERLAY"):
        return False
    verify_source(RUNTIME, installed=True)
    verify_dcu(RUNTIME)
    with turboquant.overlay() as overlay:
        subprocess.run([sys.executable, "-B", "-u", str(HERE / "run_quality.py"), *argv],
                       env=environment(METHODS[mode], overlay), check=True)
    return True


def configuration(header, shape):
    """Use the quality shard's TP and pool, including Qwen3-8B's dataset-specific overrides."""
    model = header["model"]
    cfg = MODELS.get(model)
    tp = header["tensor_parallel_size"]
    budget = header["kv_cache_memory_bytes"]
    if (cfg is None or type(tp) is not int or tp < 1 or cfg.kv_heads % tp or cfg.heads % tp
            or tuple(shape) != (cfg.kv_heads // tp, 128, cfg.layers)
            or type(budget) is not int or budget < 1 or header["block_size"] != 64
            or header["weights_manifest_sha256"] != RUNTIME["models"][model]["manifest_sha256"]
            or any(header["versions"].get(k) != RUNTIME["environment"][k]
                   for k in ("torch", "triton", "vllm", "vllm_hcu"))):
        raise ValueError("Incompatible TurboQuant model, runtime, weight inventory or KV geometry")
    return cfg._replace(tp=tp, gib=budget / 2**30)


def create_engine(args, header, shape):
    from vllm.engine.arg_utils import AsyncEngineArgs

    # Initialize vLLM first. Importing the HCU platform earlier creates a circular import.
    turboquant.verify_overlay()
    cfg = configuration(header, shape)
    method = METHODS[args.mode]
    length = header["max_model_len"]
    options = turboquant.engine_options(args.mode, getattr(cfg, method))
    return create_async_engine(AsyncEngineArgs(
        model=str(args.model), dtype="bfloat16", tensor_parallel_size=cfg.tp,
        enforce_eager=True, max_num_seqs=1, max_model_len=length, max_num_batched_tokens=length,
        block_size=args.block_size, gpu_memory_utilization=args.gpu_memory_utilization,
        kv_cache_memory_bytes=args.kv_cache_memory_bytes, enable_prefix_caching=False,
        enable_chunked_prefill=False, async_scheduling=False, disable_log_stats=True,
        worker_extension_cls="benchmark_worker.BenchmarkReporter", **options,
    ))


def validate_workers(header, shape, reports, *, decoded):
    cfg = configuration(header, shape)
    method = METHODS[header["mode"]]
    turboquant.validate_rank_caches(reports, SimpleNamespace(**header), shape)
    for report in reports:
        if not report.get("pool_storages") or not report["device"]:
            raise ValueError("Missing TurboQuant Worker storage assignments")
        check_pool(report, header["kv_cache_memory_bytes"])
        # Physical pages contain 64 tokens, even if the manager combines two pages.
        heads = shape[0]
        width = turboquant.WIDTH[header["mode"]]
        for layer in report["layers"]:
            strides = ([heads * 64 * width, width, heads * width, 1] if layer["backend"] == "TURBOQUANT"
                       else [2 * 64 * heads * 128, 64 * heads * 128, heads * 128, 128, 1])
            if layer["strides"] != strides:
                raise ValueError("Unexpected TurboQuant physical cache strides")
        probe = report["launch_probe"]
        if probe["iq"] or probe["tq"] != [getattr(cfg, method)] * (cfg.layers - 4):
            raise ValueError("Unexpected TurboQuant layer configuration")
        # A batch of single-token answers can legitimately have no decode launch.
        if decoded or probe["warm_launch"] is not None:
            check_launch(report, cfg, method)
