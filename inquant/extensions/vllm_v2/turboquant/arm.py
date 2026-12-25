"""Child process for a single 32K method and round, launched by run_32k.py."""
import asyncio
import json
import os
import sys

import run_validation as val
from run_32k import DTYPES, MODELS, ROUNDS, RUNTIME, validation_args
import turboquant


REPORTER = "benchmark_worker.BenchmarkReporter"


def install_engine(method, model):
    # Keep the reference submission loop, timing boundaries and allocator RPCs.
    native_create = val.create_engine
    if method == "iq":
        def create(*args, **kwargs):
            kwargs["worker_extension"] = REPORTER
            return native_create(*args, **kwargs)
    elif method in DTYPES:
        def create(args, max_len, *, tensor_parallel_size=1, worker_extension=None):
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.v1.engine.async_llm import AsyncLLM

            turboquant.verify_overlay()
            opts = turboquant.engine_options(args.mode, getattr(model, method))
            engine_args = AsyncEngineArgs(
                model=str(args.model), dtype="bfloat16", tensor_parallel_size=tensor_parallel_size,
                enforce_eager=True, max_num_seqs=1, max_model_len=max_len,
                max_num_batched_tokens=max_len, block_size=args.block_size,
                gpu_memory_utilization=args.gpu_memory_utilization,
                kv_cache_memory_bytes=args.kv_cache_memory_bytes, enable_prefix_caching=False,
                enable_chunked_prefill=False, async_scheduling=False,
                worker_extension_cls=REPORTER, disable_log_stats=True, **opts,
            )
            return AsyncLLM.from_engine_args(engine_args)

        val.validate_rank_caches = turboquant.validate_rank_caches
        val.effective_bytes = turboquant.effective_bytes
    else:
        return
    val.create_engine = create


def main():
    model, block, method = sys.argv[1:4]
    del sys.argv[1:4]
    args = val.arguments()
    cfg = MODELS[model]
    if block not in ROUNDS or sys.argv[1:] != validation_args(model, block, method, args.model, args.output):
        raise ValueError("Unexpected frozen validation arguments")
    if method == "iq" and any(os.getenv(k) != v for k, v in RUNTIME["inquant_environment"].items()):
        raise RuntimeError("Missing InQuant kernel options")
    arch = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    expected = (cfg.kv_heads // cfg.tp, 128, cfg.layers)
    if (arch["num_attention_heads"] != cfg.heads
            or arch["model_type"] != ("qwen3" if model.startswith("Qwen3") else "qwen2")
            or val.tensor_parallel_shape(args.model, cfg.tp) != expected):
        raise ValueError(f"Unexpected model geometry for {model}")
    actual = val.runtime_versions()
    if any(actual.get(k) != RUNTIME["environment"][k] for k in ("torch", "triton", "vllm", "vllm_hcu")):
        raise RuntimeError(f"Unexpected DCU runtime {actual}")
    val.configure_runtime(args)
    if method in DTYPES:
        # The parser accepts native BF16. Use TQ only for KV storage in the engine.
        args.mode = DTYPES[method]
    install_engine(method, cfg)
    result = asyncio.run(val.benchmark(args))
    val.write_result(args.output, result)


if __name__ == "__main__":
    main()
