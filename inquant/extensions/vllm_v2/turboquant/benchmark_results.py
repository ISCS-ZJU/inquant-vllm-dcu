"""Check streamed timings, launch geometry and per-rank memory before comparing methods."""
import math
import re
from statistics import fmean, median


def check_launch(report, cfg, method):
    layers = report["layers"]
    if (len(layers) != cfg.layers or not 0 < report["pool_reserved_bytes"] <= cfg.gib * 2**30
            or not report["model_runner_v2"] or not report["worker"].startswith("vllm_hcu.")):
        raise ValueError("Invalid worker, layer count or KV allocation")
    if method == "bf16":
        if any(row["backend"] != "FLASH_ATTN" for row in layers):
            raise ValueError("Native BF16 did not use FLASH_ATTN")
        return
    proof = report["launch_probe"]
    warm = proof["warm_launch"]
    if not warm or not warm["restored"]:
        raise ValueError("Missing warmup launch or launcher restoration")
    heads = cfg.heads // cfg.tp
    if method == "iq":
        valid = (proof["iq"] == [[cfg.tile, cfg.seal]] * cfg.layers and not proof["tq"]
                 and all(row["backend"] == "CUSTOM" and row["sealed_pages"] == 511
                         and row["value_group_size"] == cfg.group and row["check_k_by_layer"]
                         for row in layers)
                 and warm["pages"] == 510 and warm["tile"] == cfg.tile
                 and warm["grid"] == [cfg.kv_heads // cfg.tp, 511]
                 and warm["workspace"] == [heads, 511, 130])
    else:
        splits = getattr(cfg, method)
        valid = (proof["tq"] == [splits] * (cfg.layers - 4) and not proof["iq"]
                 and warm["bits"] == warm["value_bits"] == int(method[2])
                 and warm["nc"] == 1 and warm["splits"] == splits
                 and warm["grid"] == [1, heads, splits]
                 and warm["workspace"] == [1, heads, splits, 129])
    if not valid:
        raise ValueError(f"Unexpected {method} worker configuration or warmup launch: {warm}")


def check_request(item, key, method, inputs, generations):
    digest = item["prompt_sha256"]
    ids = item["output_token_ids"]
    if (item["correct"] is not True or item["passkey"] != key or item["prompt_tokens"] != 32640
            or item["output_tokens"] != 128 or len(ids) != 128
            or not re.fullmatch("[0-9a-f]{64}", digest) or inputs.setdefault(key, digest) != digest):
        raise ValueError(f"Input mismatch, failed passkey retrieval or wrong token count for {key}")
    if generations.setdefault((method, key), ids) != ids:
        raise ValueError(f"Inconsistent repeated output for {method}, key={key}")
    stream = item["stream_updates"]
    times = [update["elapsed_s"] for update in stream]
    if (len(stream) != 128 or any(u["token_count"] != 1 for u in stream)
            or not all(math.isfinite(t) and t > 0 for t in times)
            or not all(x < y for x, y in zip(times, times[1:]))
            or times[0] != item["ttft_s"] or times[-1] != item["e2e_s"]
            or not math.isclose(item["mean_decode_s"], (times[-1] - times[0]) / 127)
            or not math.isclose(item["output_tokens_per_s"], 128 / times[-1])):
        raise ValueError(f"Invalid stream timing for {method}, key={key}")


def audit(result, cfg, method, keys, inputs, generations):
    if (result["max_model_len"] != 32768 or not result["ignore_eos"]
            or not result["fixed_output_length"] or result["config"]["platform"] != "dcu"
            or result["config"]["kv_cache_memory_bytes"] != cfg.gib * 2**30):
        raise ValueError("Incorrect engine limits, cache budget or platform")
    reports = result["cache_by_rank"] if cfg.tp > 1 else [result["cache"]]
    if len(reports) != cfg.tp:
        raise ValueError("Missing rank reports")
    for report in reports:
        check_launch(report, cfg, method)

    warmups, requests = result["warmup_requests"], result["requests"]
    if len(warmups) != 2 or len(requests) != 5:
        raise ValueError("Expected two warmups and five timed requests")
    for group in (warmups, requests):
        for i, item in enumerate(group):
            check_request(item, keys[i % len(keys)], method, inputs, generations)

    active = None
    peaks = [0] * cfg.tp
    for item in requests:
        memory = item["memory_by_rank"] if cfg.tp > 1 else [item["memory"]]
        snapshots = item["allocator_memory_by_rank"] if cfg.tp > 1 else [item["allocator_memory"]]
        current = [m["effective_kv_bytes"] for m in memory]
        if (len(memory) != cfg.tp or len(snapshots) != cfg.tp or min(current) <= 0
                or sum(current) != item["memory"]["effective_kv_bytes"]
                or (active is not None and active != current)):
            raise ValueError("Inconsistent per-rank KV or allocator reports")
        active = current
        peaks = [max(peak, snapshot["after"]["peak_allocated_bytes"])
                 for peak, snapshot in zip(peaks, snapshots)]
    if min(peaks) <= 0:
        raise ValueError("Missing peak allocation")
    times = [item["e2e_s"] for item in requests]
    return {
        "e2e_s": times, "median_e2e_s": median(times),
        "median_ttft_s": median(item["ttft_s"] for item in requests),
        "median_tpot_s": median(item["mean_decode_s"] for item in requests),
        "active_kv_bytes_per_rank": active, "peak_allocated_bytes_per_rank": peaks,
        "pool_reserved_bytes_per_rank": [report["pool_reserved_bytes"] for report in reports],
    }


def summarize(model, rows):
    comparisons = {}
    for ref in ("tq4", "tq3"):
        changes = {}
        for block, methods in rows.items():
            iq, base = methods["iq"]["median_e2e_s"], methods[ref]["median_e2e_s"]
            changes[block] = 100 * (iq / base - 1)
        comparisons[ref] = {
            "latency_change_pct": changes,
            "mean_change_pct": fmean(changes.values()),
        }
    return {"model": model, "rounds": rows, "comparisons": comparisons}
