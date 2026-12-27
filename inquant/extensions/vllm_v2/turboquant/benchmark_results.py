"""Check streamed timings, launch geometry and per-rank memory before comparing methods."""
import ast
import math
import re
from statistics import fmean, median
from types import SimpleNamespace


TIMING_SCOPE = dict(start="submit_to_engine", end="last_delivered_token",
                    includes=["scheduler", "prefill", "decode"], max_active_requests=1,
                    excludes=["tokenization", "engine_initialization", "warmup",
                              "profile_request", "allocator_snapshot_rpc"])


def check_launch_log(path, reports, method):
    """The probe writes one Python dictionary per rank before the timed requests."""
    expected = [] if method == "bf16" else [r["launch_probe"]["warm_launch"] for r in reports]
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            for match in re.finditer(r"\bWARM_LAUNCH\b\s*(\{[^{}]*\})?", line):
                try:
                    launch = ast.literal_eval(match[1] or "")
                    expected.remove(launch)
                except (ValueError, SyntaxError) as error:
                    raise ValueError("Unexpected warmup launch in log") from error
    if expected:
        raise ValueError("Missing warmup launch in log")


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
                 and warm["nc"] == 1 and warm["splits"] == splits and warm["tile"] == 4
                 and warm["grid"] == [1, heads, splits]
                 and warm["workspace"] == [1, heads, splits, 129])
    if not valid:
        raise ValueError(f"Unexpected {method} worker configuration or warmup launch: {warm}")


def check_layout(report, cfg, method, tokens):
    """Check each physical view, then derive per-rank KV bytes independently of request totals."""
    from run_validation import check_pool
    from turboquant import WIDTH

    check_pool(report, cfg.gib * 2**30)
    block, pages = report["block_size"], report["pool_pages"]
    tq = method in ("tq4", "tq3")
    # The TQ manager may combine two physical 64-token kernel blocks.
    usable = pages - 1 if method == "iq" else pages
    if block not in ((64, 128) if tq else (64,)) or usable * block < 32768:
        raise ValueError("Unexpected 32K KV pool geometry")
    physical = pages * (block // 64)
    heads = cfg.kv_heads // cfg.tp
    bf16 = 2 * heads * 128 * 2  # K and V per token
    width = WIDTH[f"turboquant_{method[2]}bit_nc"] if tq else 0
    # K4/V2 payload, K metadata and FP16 scale + offset per V group.
    payload = 64 * heads * 96
    metadata = heads * (832 + 64 * 4 * (128 // cfg.group))
    packed = payload + metadata
    ranges, seen = [], set()
    for layer in report["layers"]:
        match = re.search(r"\blayers\.(\d+)\.", layer["name"])
        if not match or not 0 <= (index := int(match[1])) < cfg.layers or index in seen:
            raise ValueError("Invalid or duplicate layer in KV report")
        seen.add(index)
        if method == "iq":
            backend, dtype = "CUSTOM", "torch.uint8"
            shape, strides = [physical, 1, 1, packed], [packed, packed, packed, 1]
            if (layer["active_tokens"] != tokens or layer["sealed_pages"] != tokens // block
                    or layer["page_payload_bytes"] != payload or layer["page_metadata_bytes"] != metadata
                    or layer["exact_bf16_reserved_bytes"] != (block + 4) * bf16):
                raise ValueError("Incorrect packed KV accounting")
        elif tq and 2 <= index < cfg.layers - 2:
            backend, dtype = "TURBOQUANT", "torch.uint8"
            shape = [physical, heads, 64, width]
            strides = [heads * 64 * width, width, heads * width, 1]
        else:
            backend, dtype = "FLASH_ATTN", "torch.bfloat16"
            shape = [physical, 2, 64, heads, 128]
            strides = [2 * 64 * heads * 128, 64 * heads * 128, heads * 128, 128, 1]
        page_bytes = strides[0] * (2 if dtype == "torch.bfloat16" else 1) * (block // 64)
        if (layer["backend"] != backend or layer["dtype"] != dtype or layer["shape"] != shape
                or layer["strides"] != strides or layer["page_bytes"] != page_bytes):
            raise ValueError(f"Unexpected {method} KV layout at layer {index}")
        # Older 32K records use a single address space. With explicit storage
        # assignments, check_pool already checked each allocation separately.
        if "pool_storages" not in report:
            offset = layer["storage_offset_bytes"]
            ranges.append((offset, offset + pages * page_bytes))
    if ranges:
        ranges.sort()
        if (ranges[0][0] < 0 or ranges[-1][1] > report["pool_reserved_bytes"]
                or any(x[1] > y[0] for x, y in zip(ranges, ranges[1:]))):
            raise ValueError("Overlapping KV layers or invalid pool extent")

    sealed, tail = divmod(tokens, 64)
    if tq:
        boundary = 4 * bf16
        quantized = (cfg.layers - 4) * heads * width
        return dict(boundary_bf16_view_bytes_per_block=64 * boundary,
                    turboquant_view_bytes_per_block=64 * quantized,
                    effective_kv_bytes=tokens * (boundary + quantized),
                    active_page_capacity_bytes=math.ceil(tokens / 64) * 64 * (boundary + quantized))
    # Four exact sink tokens are retained in addition to the unsealed tail.
    exact = cfg.layers * bf16 * (tail + 4 if method == "iq" else tokens)
    count = cfg.layers * sealed if method == "iq" else 0
    capacity = packed if method == "iq" else 64 * bf16
    return dict(compressed_payload_bytes=count * payload, compressed_metadata_bytes=count * metadata,
                exact_bf16_live_bytes=exact, effective_kv_bytes=exact + count * packed,
                active_page_capacity_bytes=math.ceil(tokens / 64) * cfg.layers * capacity)


def allocation_peak(snapshot, report):
    before, after = snapshot["before"], snapshot["after"]
    for field in ("allocated_bytes", "reserved_bytes"):
        start, end = before[field], after[field]
        reset, peak = before["peak_" + field], after["peak_" + field]
        delta = snapshot["peak_extra_" + field]
        if (any(type(n) is not int for n in (start, end, reset, peak, delta))
                or min(start, end) < report["pool_reserved_bytes"] or reset != start
                or peak < max(start, end) or peak != start + delta):
            raise ValueError(f"Inconsistent {field} peak or increment")
    if (any(s["allocated_bytes"] > s["reserved_bytes"] for s in (before, after))
            or after["peak_allocated_bytes"] > after["peak_reserved_bytes"]
            or after["peak_allocated_bytes"] > report["device_memory_peak_allocated_bytes"]):
        raise ValueError("Inconsistent allocation, reservation or worker peak")
    return after["peak_allocated_bytes"]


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


def audit(result, cfg, method, keys, inputs, generations, *, log=None):
    if (result["max_model_len"] != 32768 or not result["ignore_eos"]
            or not result["fixed_output_length"] or result["config"]["platform"] != "dcu"
            or result["config"]["kv_cache_memory_bytes"] != cfg.gib * 2**30):
        raise ValueError("Incorrect engine limits, cache budget or platform")
    if result["timing_scope"] != TIMING_SCOPE:
        raise ValueError("Incorrect 32K timing scope")
    reports = result["cache_by_rank"] if cfg.tp > 1 else [result["cache"]]
    if len(reports) != cfg.tp:
        raise ValueError("Missing rank reports")
    for report in reports:
        check_launch(report, cfg, method)
    if log is not None:
        check_launch_log(log, reports, method)
    if method == "iq":
        policy = dict(donor_policy="min_error", borrow_pairs="adaptive", check_k_by_layer=True,
                      share_adaptive_k=True, adaptive_k_writer="triton", value_backend="triton",
                      seal_batch_pages=cfg.seal, value_group_size=cfg.group)
        settings = dict(policy, donor="triton", direct_write=False, tile=cfg.tile)
        if (any(result["config"][k] != v for k, v in settings.items())
                or any(layer[k] != v for report in reports for layer in report["layers"]
                       for k, v in policy.items())):
            raise ValueError("Unexpected InQuant compression policy")

    warmups, requests = result["warmup_requests"], result["requests"]
    if len(warmups) != 2 or len(requests) != 5:
        raise ValueError("Expected two warmups and five timed requests")
    if method == "iq" and result.get("passkey_protocol"):
        from run_validation import PASSKEY_PROTOCOL, validate_execution

        if result["config"]["mode"] != "fused":
            raise ValueError("Expected the fused InQuant path")
        if result["passkey_protocol"] == PASSKEY_PROTOCOL or "execution_start" in result:
            validate_execution(result.get("execution_start"), reports, warmups + requests,
                               SimpleNamespace(**result["config"]), cfg.kv_heads // cfg.tp)
    for group in (warmups, requests):
        for i, item in enumerate(group):
            check_request(item, keys[i % len(keys)], method, inputs, generations)

    # Every checked request has the same length. The final sample has not yet entered KV.
    tokens = requests[0]["prompt_tokens"] + requests[0]["output_tokens"] - 1
    expected = [check_layout(report, cfg, method, tokens) for report in reports]
    total = {k: sum(rank[k] for rank in expected) for k in expected[0]}
    peaks = [0] * cfg.tp
    for item in requests:
        memory = item["memory_by_rank"] if cfg.tp > 1 else [item["memory"]]
        snapshots = item["allocator_memory_by_rank"] if cfg.tp > 1 else [item["allocator_memory"]]
        if (len(memory) != cfg.tp or len(snapshots) != cfg.tp
                or any(rank[k] != v for rank, layout in zip(memory, expected) for k, v in layout.items())
                or any(item["memory"][k] != v for k, v in total.items())):
            raise ValueError("Inconsistent per-rank KV or allocator reports")
        peaks = [max(peak, allocation_peak(snapshot, report))
                 for peak, snapshot, report in zip(peaks, snapshots, reports)]
    times = [item["e2e_s"] for item in requests]
    return {
        "e2e_s": times, "median_e2e_s": median(times),
        "median_ttft_s": median(item["ttft_s"] for item in requests),
        "median_tpot_s": median(item["mean_decode_s"] for item in requests),
        "active_kv_bytes_per_rank": [rank["effective_kv_bytes"] for rank in expected],
        "peak_allocated_bytes_per_rank": peaks,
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
