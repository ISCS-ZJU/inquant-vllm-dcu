"""Compare K4/V2 experiments over identical tokenized requests."""
import argparse
import collections
import json
import math
from pathlib import Path
from statistics import median

from run_validation import method_label


def worker_caches(result):
    return result["cache_by_rank"] if "cache_by_rank" in result else [result["cache"]]


def request_e2e_s(row):
    expected = row["ttft_s"] + row["mean_decode_s"] * (row["output_tokens"] - 1)
    elapsed = row.get("e2e_s", expected)
    if not math.isfinite(elapsed) or elapsed <= 0 or not math.isclose(elapsed, expected, rel_tol=1e-6):
        raise ValueError(f"Inconsistent end-to-end timing for {row['trial']}")
    return elapsed


def paired_requests(baseline, candidate):
    keys = ("model", "platform", "block_size", "decode_tokens", "gpu_memory_utilization", "kv_cache_memory_bytes")
    a, b = baseline["config"], candidate["config"]
    for name in keys:
        if a.get(name) != b.get(name):
            raise ValueError(f"Different comparison setting: {name}")
    if a.get("tensor_parallel_size", 1) != b.get("tensor_parallel_size", 1):
        raise ValueError("Different tensor parallel sizes")
    for name in ("max_model_len", "timing_scope", "ignore_eos", "fixed_output_length"):
        if name in baseline and name in candidate and baseline[name] != candidate[name]:
            raise ValueError(f"Different measured protocol: {name}")
    devices = lambda run: [cache["device"] for cache in worker_caches(run)]
    if baseline["versions"] != candidate["versions"] or devices(baseline) != devices(candidate):
        raise ValueError("Different software or accelerators")
    rows = baseline["requests"]
    by_trial = {row["trial"]: row for row in rows}
    trials = [row["trial"] for row in candidate["requests"]]
    if not by_trial or len(by_trial) != len(rows) or len(set(trials)) != len(trials) or set(trials) != by_trial.keys():
        raise ValueError("Different or duplicate trials")
    for row in candidate["requests"]:
        control = by_trial[row["trial"]]
        fields = ("prompt_sha256", "prompt_tokens", "output_tokens")
        if any(row[k] != control[k] for k in fields):
            raise ValueError(f"Different request identity or length: {row['trial']}")
        yield control, row


def decode_intervals(rows, block_size):
    boundary, ordinary = [], []
    complete_streams = 0
    for row in rows:
        updates = row.get("stream_updates", ())
        if len(updates) != row["output_tokens"] or any(update["token_count"] != 1 for update in updates):
            continue
        complete_streams += 1
        # 第 i 次 decode 完成后，上下文为 prompt_tokens + i。封页边界的交付间隔单独报告。
        for step, (previous, current) in enumerate(zip(updates[:-1], updates[1:], strict=True), 1):
            group = boundary if (row["prompt_tokens"] + step) % block_size == 0 else ordinary
            group.append((current["elapsed_s"] - previous["elapsed_s"]) * 1000)
    return complete_streams, boundary, ordinary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--decode-breakdown", action="store_true",
                        help="Report delivered-token intervals at page boundaries and ordinary steps")
    args = parser.parse_args()
    configs = {}
    for path in args.results:
        result = json.loads(path.read_text(encoding="utf-8"))
        mode = result["config"]["mode"]
        if mode in configs:
            parser.error(f"Duplicate mode {mode}")
        configs[mode] = result
    if "bf16" not in configs:
        parser.error("Include the native BF16 result for this platform")
    baseline = configs["bf16"]
    reference = configs.get("reference")
    reference_rows = {} if reference is None else {row["trial"]: row for row in reference["requests"]}
    decode_rows = []
    print("| mode | input | TTFT ms | decode ms/token | E2E ms | output tok/s | effective KV MiB | active pages MiB | pool MiB | passkey | exact output vs reference |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for mode, result in configs.items():
        label = method_label(mode)
        by_length = collections.defaultdict(list)
        try:
            for _, row in paired_requests(baseline, result):
                by_length[row["prompt_tokens"]].append(row)
        except ValueError as error:
            parser.error(f"{label}: {error}")
        for length, rows in sorted(by_length.items()):
            ttft, decode, tps = (
                median(row[key] for row in rows)
                for key in ("ttft_s", "mean_decode_s", "output_tokens_per_s")
            )
            mib = 1024 ** 2
            effective = median(row["memory"]["effective_kv_bytes"] for row in rows) / mib
            active_pages = median(row["memory"]["active_page_capacity_bytes"] for row in rows) / mib
            agree = "-"
            if mode == "fused" and reference_rows:
                matches = sum(row["output_token_ids"] == reference_rows[row["trial"]]["output_token_ids"] for row in rows)
                agree = f"{matches}/{len(rows)}"
            pool = sum(cache["pool_reserved_bytes"] for cache in worker_caches(result)) / mib
            correct = sum(row["correct"] for row in rows)
            e2e = median(request_e2e_s(row) for row in rows)
            print(f"| {label} | {length} | {ttft * 1000:.2f} | {decode * 1000:.2f} | "
                  f"{e2e * 1000:.2f} | {tps:.2f} | {effective:.2f} | {active_pages:.2f} | {pool:.2f} | "
                  f"{correct}/{len(rows)} | {agree} |")
            if args.decode_breakdown:
                complete, boundary, ordinary = decode_intervals(rows, result["config"]["block_size"])
                boundary_ms = f"{median(boundary):.2f}" if boundary else "-"
                ordinary_ms = f"{median(ordinary):.2f}" if ordinary else "-"
                decode_rows.append(f"| {label} | {length} | {complete}/{len(rows)} | "
                                   f"{boundary_ms} ({len(boundary)}) | {ordinary_ms} ({len(ordinary)}) |")
    if args.decode_breakdown:
        print("\n| mode | input | single-token streams | page-boundary median ms (steps) | ordinary median ms (steps) |")
        print("| --- | ---: | ---: | ---: | ---: |")
        print("\n".join(decode_rows))


if __name__ == "__main__":
    main()
