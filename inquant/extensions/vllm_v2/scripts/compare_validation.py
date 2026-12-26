"""Compare K4/V2 experiments over identical tokenized requests."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from run_validation import PASSKEY_PROTOCOL, method_label, passkey_result, passkey_stops, shutdown_issues

REFERENCES = {"fused": "reference", "uniform-fused": "uniform"}


def worker_caches(result):
    return result["cache_by_rank"] if "cache_by_rank" in result else [result["cache"]]


def request_e2e_s(row):
    expected = row["ttft_s"] + row["mean_decode_s"] * (row["output_tokens"] - 1)
    elapsed = row.get("e2e_s", expected)
    if not math.isfinite(elapsed) or elapsed <= 0 or not math.isclose(elapsed, expected, rel_tol=1e-6):
        raise ValueError(f"Inconsistent end-to-end timing for {row['trial']}")
    return elapsed


def request_identity(row):
    return tuple(row.get(k) for k in ("trial", "prompt_sha256", "prompt_tokens", "output_tokens", "passkey"))


def check_protocol(result, *, tokenizer=None):
    config = result["config"]
    protocol = result.get("passkey_protocol")
    stops = result.get("passkey_stop_token_ids")
    if protocol is not None:
        if (protocol != PASSKEY_PROTOCOL or not isinstance(stops, list) or not stops
                or not all(type(t) is int and t >= 0 for t in stops)):
            raise ValueError("Invalid passkey protocol or stop tokens")
    elif stops is not None or "diagnostic_only" in config:
        raise ValueError("Missing passkey protocol")
    if config.get("audit_pages", False) not in (False, "0"):
        raise ValueError("Page audit adds synchronization and cannot be used for timing comparisons")
    rows, warmups = result["requests"], result.get("warmup_requests", [])
    if not rows:
        raise ValueError("Missing measured requests")
    profile = [result["profile_request"]] if "profile_request" in result else []
    per_length = config.get("warmups_per_length")
    if bool(config.get("profile_trace")) != ("profile_request" in result):
        raise ValueError("Missing or unexpected profile request")
    if "prompt_lengths" in config:
        lengths = config["prompt_lengths"]
        expected = [(f"{length}-{i}", length) for length in lengths for i in range(config["repetitions"])]
        if [(r["trial"], r["prompt_tokens"]) for r in rows] != expected:
            raise ValueError("Wrong trial count or order")
        if per_length is not None:
            expected = [(f"warmup-{length}-{i}", length) for length in lengths for i in range(per_length)]
        else:
            # Early reports did not store the single shortest-prompt warmup.
            expected = [("warmup", min(lengths))] if "build_sha256" in result or warmups else []
        if [(r["trial"], r["prompt_tokens"]) for r in warmups] != expected:
            raise ValueError("Wrong warmup coverage")
        if profile and (len(lengths) != 1 or profile[0]["trial"] != f"profile-{lengths[0]}"
                        or profile[0]["prompt_tokens"] != lengths[0]):
            raise ValueError("Wrong profile request")
        keys = config.get("keys")
        if keys is not None or protocol is not None:
            if not isinstance(keys, list) or not keys or not all(type(k) is int for k in keys):
                raise ValueError("Missing passkeys")
            for batch, count in ((rows, config["repetitions"]), (warmups, per_length or 1), (profile, 1)):
                for index, row in enumerate(batch):
                    if row.get("passkey") != keys[(index % count) % len(keys)]:
                        raise ValueError(f"Wrong passkey in {row['trial']}")
    elif protocol is not None:
        raise ValueError("Missing prompt lengths")
    if per_length is not None and (per_length < 1 or not warmups):
        raise ValueError("Missing warmup requests")
    if "build_sha256" in result:
        digest = result["build_sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid benchmark build identity")
    for r in rows:
        monitored = "allocator_memory" in r or "allocator_memory_by_rank" in r
        if monitored != bool(config.get("measure_memory_peaks")):
            raise ValueError("Inconsistent allocator measurement")
    for r in rows + warmups + profile:
        if ("mode" in config or protocol is not None or "correct" in r) and r.get("correct") is not True:
            raise ValueError(f"Failed passkey retrieval: {r['trial']}")
        if r["output_tokens"] != config.get("decode_tokens", r["output_tokens"]):
            raise ValueError(f"Wrong output length: {r['trial']}")
        ids = r.get("output_token_ids")
        if ("mode" in config or protocol is not None or ids is not None) and (
                not isinstance(ids, list) or not ids or len(ids) != r["output_tokens"]
                or not all(type(t) is int and t >= 0 for t in ids)):
            raise ValueError(f"Incomplete output: {r['trial']}")
        if ("finish_reason" in r or protocol is not None) and r.get("finish_reason") != "length":
            raise ValueError(f"Unexpected finish reason: {r['trial']}")
        if protocol is not None:
            end = next((i for i, t in enumerate(ids) if t in stops), len(ids))
            key = str(r["passkey"])
            if (not end or r.get("answer_token_ids") != ids[:end]
                    or r.get("answer_before_eos") != key or not isinstance(r.get("text"), str)
                    or not r["text"].lstrip().startswith(key)):
                raise ValueError(f"Inconsistent answer before EOS: {r['trial']}")
            if tokenizer is not None and not passkey_result(tokenizer, ids, stops, r["passkey"])["correct"]:
                raise ValueError(f"Decoded answer before EOS does not match passkey: {r['trial']}")
        if (per_length is not None) != ("stream_updates" in r):
            raise ValueError("Inconsistent stream capture")
        if "stream_updates" in r:
            updates = r["stream_updates"]
            times = [u["elapsed_s"] for u in updates]
            if (not times or any(u["token_count"] < 1 for u in updates)
                    or sum(u["token_count"] for u in updates) != r["output_tokens"]
                    or any(not math.isfinite(t) or t <= 0 for t in times)
                    or any(a >= b for a, b in zip(times, times[1:]))
                    or times[0] != r["ttft_s"] or not math.isclose(times[-1], request_e2e_s(r))):
                raise ValueError(f"Incomplete stream or inconsistent timing: {r['trial']}")
    if config.get("diagnostic_only", False) is not False:
        raise ValueError("Diagnostic-only results cannot be used for timing comparisons")


def paired_requests(baseline, candidate):
    keys = ("model", "platform", "block_size", "decode_tokens", "gpu_memory_utilization",
            "kv_cache_memory_bytes", "prompt_lengths", "repetitions", "warmups_per_length",
            "measure_memory_peaks", "keys")
    a, b = baseline["config"], candidate["config"]
    if REFERENCES.get(b.get("mode")) == a.get("mode") and "mode" in a:
        keys += ("value_group_size",)
        if a["mode"] == "reference":
            keys += ("donor_policy", "borrow_pairs")
    for name in keys:
        if a.get(name) != b.get(name):
            raise ValueError(f"Different comparison setting: {name}")
    if bool(a.get("profile_trace")) != bool(b.get("profile_trace")):
        raise ValueError("Different profile settings")
    if a.get("tensor_parallel_size", 1) != b.get("tensor_parallel_size", 1):
        raise ValueError("Different tensor parallel sizes")
    for name in ("max_model_len", "timing_scope", "ignore_eos", "fixed_output_length", "build_sha256",
                 "passkey_protocol", "passkey_stop_token_ids"):
        if baseline.get(name) != candidate.get(name):
            raise ValueError(f"Different measured protocol: {name}")
    devices = lambda run: [cache["device"] for cache in worker_caches(run)]
    if baseline["versions"] != candidate["versions"] or devices(baseline) != devices(candidate):
        raise ValueError("Different software or accelerators")
    rows = baseline["requests"]
    by_trial = {row["trial"]: row for row in rows}
    trials = [row["trial"] for row in candidate["requests"]]
    if not by_trial or len(by_trial) != len(rows) or trials != list(by_trial):
        raise ValueError("Different or duplicate trials")
    check_protocol(baseline)
    check_protocol(candidate)
    warmups = [list(map(request_identity, run.get("warmup_requests", []))) for run in (baseline, candidate)]
    if warmups[0] != warmups[1]:
        raise ValueError("Different warmup requests")
    if "profile_request" in baseline:
        if request_identity(baseline["profile_request"]) != request_identity(candidate["profile_request"]):
            raise ValueError("Different profile requests")
    for row in candidate["requests"]:
        control = by_trial[row["trial"]]
        if not row["prompt_sha256"] or request_identity(row) != request_identity(control):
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


def load_result(path):
    raw = path.read_bytes()
    log = path.with_suffix(".log")
    issues = shutdown_issues(log, result_sha256=hashlib.sha256(raw).hexdigest())
    if issues:
        raise ValueError(f"{log}: {', '.join(issues)}")
    result = json.loads(raw)
    if result.get("passkey_protocol") != PASSKEY_PROTOCOL:
        raise ValueError(f"{path}: missing or invalid passkey protocol")
    return result


def check_answers(configs, model):
    from transformers import AutoTokenizer

    if model is None:
        model = Path(next(iter(configs.values()))["config"]["model"])
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    stops = passkey_stops(tokenizer, config)
    for mode, result in configs.items():
        if result["passkey_stop_token_ids"] != stops:
            raise ValueError(f"{mode}: stop tokens differ from the local checkpoint")
        check_protocol(result, tokenizer=tokenizer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+", help="JSON results with matching sibling .log files")
    parser.add_argument("--model", type=Path, help="Local checkpoint for decoding if the recorded path has moved")
    parser.add_argument("--decode-breakdown", action="store_true",
                        help="Report delivered-token intervals at page boundaries and ordinary steps")
    args = parser.parse_args()
    configs = {}
    for path in args.results:
        try:
            result = load_result(path)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        mode = result["config"]["mode"]
        if mode in configs:
            parser.error(f"Duplicate mode {mode}")
        configs[mode] = result
    baseline = configs.get("bf16")
    if baseline is None:
        for mode, reference in REFERENCES.items():
            if configs.keys() == {reference, mode}:
                baseline = configs[reference]
                break
        else:
            parser.error("Include BF16 or a reference/fused or uniform/uniform-fused pair")
    try:
        check_answers(configs, args.model)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    decode_rows = []
    print("| mode | input | TTFT ms | decode ms/token | E2E ms | output tok/s | effective KV MiB | active pages MiB | pool MiB | passkey | exact output vs reference |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for mode, result in configs.items():
        label = method_label(mode)
        by_length = collections.defaultdict(list)
        reference = configs.get(REFERENCES.get(mode))
        reference_rows = {}
        try:
            for _, row in paired_requests(baseline, result):
                by_length[row["prompt_tokens"]].append(row)
            if reference is not None:
                reference_rows = {r["trial"]: r for r, _ in paired_requests(reference, result)}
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
            if reference_rows:
                matches = sum(row["output_token_ids"] == reference_rows[row["trial"]]["output_token_ids"] for row in rows)
                agree = f"{matches}/{len(rows)} vs {REFERENCES[mode]}"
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
