"""Reproduce the matched single-DCU speed and fixed-length KV budget comparison."""
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import median

from summarize_seal_batches import first_decode_ms, jit_events, spread


LENGTHS = (4095, 16383, 32703)
MODES = {"bf16": "bf16", "inquant": "fused"}
CAPACITY_BUDGETS = (2048, 1024, 512)
MIB = 2**20


def by_length(result, length):
    return [row for row in result["requests"] if row["prompt_tokens"] == length]


def prompts(rows):
    return [(row["prompt_sha256"], row["passkey"], row["output_tokens"]) for row in rows]


def measured_result(root, label, variant, budget, lengths, repeats):
    result = json.loads((root / f"{label}.json").read_text(encoding="utf-8"))
    args = result["config"]
    if (args["prompt_lengths"] != list(lengths) or args["repetitions"] != repeats
            or args["mode"] != MODES[variant] or args["platform"] != "dcu"
            or args["kv_cache_memory_bytes"] != budget * MIB or args["keys"] != [87264, 31957]
            or args["block_size"] != 64 or args["tile"] != 32 or args["decode_tokens"] != 32
            or args["warmups_per_length"] != 2 or not args["measure_memory_peaks"]
            or args["profile_trace"] is not None):
        raise ValueError(f"Unexpected protocol for {label}")
    cache = result["cache"]
    if (not cache["model_runner_v2"] or not cache["worker"].startswith("vllm_hcu.")
            or len(cache["layers"]) != 28 or not 0 < cache["pool_reserved_bytes"] <= budget * MIB):
        raise ValueError(f"Unexpected Worker or pool for {label}")
    if variant == "inquant" and (args["donor"] != "triton" or not args["direct_write"]
                                or any(row["seal_batch_pages"] != 64 for row in cache["layers"])):
        raise ValueError(f"Incorrect optimized path for {label}")
    rows = result["requests"]
    if (len(rows) != len(lengths) * repeats
            or any(len(by_length(result, length)) != repeats for length in lengths)
            or any(row["output_tokens"] != 32 for row in rows)):
        raise ValueError(f"Incomplete measured results for {label}")
    warmups = result["warmup_requests"]
    if len(warmups) != len(lengths) * 2:
        raise ValueError(f"Warmup data missing for {label}")
    measured_trials = {row["trial"] for row in rows}
    jit = jit_events(root / f"{label}.log")
    if any(trial in measured_trials for trial, _ in jit):
        raise ValueError(f"Triton compiled during measured requests for {label}")
    return result


def budget_message(root, label):
    lines = (root / f"{label}.log").read_text(encoding="utf-8", errors="replace").splitlines()
    for line in lines:
        if "To serve at least one request with the model's max seq len" in line:
            match = re.search(r"\(32735\), \(([\d.]+) GiB KV cache is needed, which is larger "
                              r"than the available KV cache memory \(([\d.]+) GiB\)", line)
            if match:
                return f"估算需 {match[1]} GiB，预算 {match[2]} GiB"
    raise ValueError(f"No verified KV planner rejection for {label}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    root = parser.parse_args().results
    with (root / "runs.tsv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    status = {(row["suite"], row["variant"], int(row["budget_mib"])): row for row in rows}
    expected = {("speed", variant, 3072) for variant in MODES}
    expected.update(("capacity", variant, budget) for variant in MODES for budget in CAPACITY_BUDGETS)
    if set(status) != expected or len(rows) != len(expected):
        raise ValueError("Missing or duplicated experiment result")

    speed = {}
    for variant in MODES:
        if status["speed", variant, 3072]["outcome"] != "ok":
            raise ValueError(f"Speed result failed for {variant}")
        speed[variant] = measured_result(root, f"speed-{variant}-3072", variant, 3072, LENGTHS, 4)
    if (speed["bf16"]["versions"] != speed["inquant"]["versions"]
            or prompts(speed["bf16"]["requests"]) != prompts(speed["inquant"]["requests"])):
        raise ValueError("Speed control has different inputs, outputs lengths or software")
    print("3072 MiB KV 预算，单 DCU，eager。每档两次同长度预热，四次正式请求。")
    print("| 输入 token | 路径 | TTFT ms，中位数 [范围] | TPOT ms，中位数 [范围] | 首个解码间隔 ms | "
          "输出 token/s | 有效 KV MiB | KV 池 MiB | 请求峰值分配 MiB | passkey |")
    print("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for length in LENGTHS:
        for variant, result in speed.items():
            group = by_length(result, length)
            throughput = median(row["output_tokens_per_s"] for row in group)
            memory = median(row["memory"]["effective_kv_bytes"] for row in group) / MIB
            reserved = result["cache"]["pool_reserved_bytes"] / MIB
            peak = max(row["allocator_memory"]["after"]["peak_allocated_bytes"] for row in group) / MIB
            correct = sum(row["correct"] for row in group)
            print(f"| {length} | {variant} | {spread(group, 'ttft_s')} | {spread(group, 'mean_decode_s')} | "
                  f"{first_decode_ms(group)} | {throughput:.2f} | {memory:.2f} | {reserved:.2f} | {peak:.2f} | "
                  f"{correct}/{len(group)} |")

    lowest = {variant: 3072 for variant in MODES}
    print("\n固定 32703 输入和 32 输出 token。每个可运行档预算两次正式请求。")
    print("| 路径 | 预算 MiB | 结果 | KV 池 MiB | 页数 | passkey | 中位 TTFT ms | 请求峰值分配 MiB |")
    print("| --- | ---: | --- | ---: | ---: | --- | ---: | ---: |")
    for budget in CAPACITY_BUDGETS:
        for variant in MODES:
            label = f"capacity-{variant}-{budget}"
            row = status["capacity", variant, budget]
            if row["outcome"] == "kv_budget_rejected" and row["exit_code"] == "1":
                print(f"| {variant} | {budget} | 分配器拒绝，{budget_message(root, label)} | — | — | — | — | — |")
                continue
            if row["outcome"] != "ok" or row["exit_code"] != "0":
                raise ValueError(f"Unexpected runtime outcome for {label}: {row}")
            result = measured_result(root, label, variant, budget, (32703,), 2)
            group = result["requests"]
            control = by_length(speed[variant], 32703)[:2]
            if (result["versions"] != speed[variant]["versions"] or prompts(group) != prompts(control)
                    or any(a["output_token_ids"] != b["output_token_ids"] or a["memory"] != b["memory"]
                           for a, b in zip(group, control))):
                raise ValueError(f"Capacity variant changed outputs or effective KV for {label}")
            correct = sum(request["correct"] for request in group)
            outcome = "通过" if correct == len(group) else "生成完成，passkey 失败"
            if correct == len(group):
                lowest[variant] = budget
            ttft = 1000 * median(request["ttft_s"] for request in group)
            pool = result["cache"]["pool_reserved_bytes"] / MIB
            peak = max(request["allocator_memory"]["after"]["peak_allocated_bytes"] for request in group) / MIB
            print(f"| {variant} | {budget} | {outcome} | {pool:.2f} | {result['cache']['pool_pages']} | "
                  f"{correct}/{len(group)} | {ttft:.2f} | {peak:.2f} |")
    print("\n各路径在本次测试档位中的最低通过预算 MiB", lowest)


if __name__ == "__main__":
    main()
