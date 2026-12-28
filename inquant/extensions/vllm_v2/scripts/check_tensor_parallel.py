"""Check rank placement, a GPU collective, and native or packed vLLM generation."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from inquant_vllm_v2.report import MemoryReporter
from run_validation import (
    add_mode_argument, collect_final, configure_runtime, create_engine, make_prompt, runtime_versions, tensor_parallel_shape,
    passkey_result, passkey_stops, start_counters, validate_execution, validate_rank_caches, validate_rank_probes,
    write_result,
)


class TensorParallelReporter(MemoryReporter):
    def inquant_tp_rank_probe(self):
        import torch
        import torch.distributed as dist

        index = torch.cuda.current_device()
        rank = dist.get_rank()
        world = dist.get_world_size()
        # 每个 rank 贡献不同值，确认实际设备上的归约经过完整通信组。
        value = torch.tensor([rank + 1], device=f"cuda:{index}", dtype=torch.int32)
        dist.all_reduce(value)
        return {"rank": rank, "world_size": world, "device_index": index, "backend": dist.get_backend(),
                "device": torch.cuda.get_device_name(index), "reduced": int(value.item())}


async def check(args):
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    tp = args.tensor_parallel_size
    if len(set(args.prompt_lengths)) != len(args.prompt_lengths):
        raise ValueError("Use distinct prompt lengths to identify TP requests")
    shape = tensor_parallel_shape(args.model, tp)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model_config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    stops = passkey_stops(tokenizer, model_config)
    non_thinking = model_config.get("model_type") == "qwen3"
    engine = create_engine(args, max(args.prompt_lengths) + 32, tensor_parallel_size=tp,
                           worker_extension="check_tensor_parallel.TensorParallelReporter")
    rows = []
    try:
        probes = await engine.collective_rpc("inquant_tp_rank_probe")
        validate_rank_probes(probes, tp)
        reports = await engine.collective_rpc("inquant_v2_report")
        validate_rank_caches(reports, args, shape, check_execution=False)
        execution_start = start_counters(reports, args.mode)
        params = SamplingParams(temperature=0, max_tokens=32, ignore_eos=True,
                                output_kind=RequestOutputKind.FINAL_ONLY)
        for length in args.prompt_lengths:
            for key in (87264, 31957):
                ids = make_prompt(tokenizer, length, key, non_thinking=non_thinking)
                trial = f"tp-{length}-{key}"
                print(f"TP_BEGIN {trial}", flush=True)
                response = await collect_final(engine, ids, params, trial)
                output, = response.outputs
                tokens = list(output.token_ids)
                if len(tokens) != 32 or output.finish_reason != "length":
                    raise RuntimeError(f"Incomplete request for {trial}")
                rows.append({"request_id": response.request_id, "key": key, "prompt_tokens": length,
                             "output_tokens": len(tokens), **passkey_result(tokenizer, tokens, stops, key),
                             "prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                             "token_ids": tokens, "text": tokenizer.decode(tokens, skip_special_tokens=True)})
                print(f"TP_END {trial} {rows[-1]['correct']}", flush=True)
        reports = await engine.collective_rpc("inquant_v2_report")
        validate_rank_caches(reports, args, shape)
        validate_execution(execution_start, reports, rows, args, shape[0])
    finally:
        engine.shutdown()
    return {"config": vars(args), "versions": runtime_versions(), "ranks": probes, "kv_heads_per_rank": shape[0],
            "cache_by_rank": reports, "execution_start": execution_start, "requests": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tensor-parallel-size", type=int, choices=(2, 4), required=True)
    parser.add_argument("--prompt-length", "--prompt-lengths", dest="prompt_lengths", type=int,
                        nargs="+", default=[4095])
    add_mode_argument(parser, ("bf16", "fused"), default="bf16")
    args = parser.parse_args()
    if min(args.prompt_lengths) < 128 or not (args.model / "config.json").is_file():
        parser.error("Use a local Qwen checkpoint and a prompt with at least 128 tokens")
    args.platform, args.block_size, args.tile = "dcu", 64, 32
    args.direct_write = args.mode == "fused"
    args.donor = "triton" if args.direct_write else "torch"
    args.seal_batch_pages = 64 if args.direct_write else None
    args.native_backend, args.gpu_memory_utilization, args.kv_cache_memory_bytes = None, 0.75, 2**29
    configure_runtime(args)
    result = asyncio.run(check(args))
    write_result(args.output, result)
    if not all(row["correct"] for row in result["requests"]):
        raise SystemExit(1)
