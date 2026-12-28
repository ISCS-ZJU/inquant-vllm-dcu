"""Compare K4/V2 experiments over identical tokenized requests."""
import argparse
import collections
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from run_validation import (
    LEGACY_PASSKEY_PROTOCOL, PASSKEY_PROTOCOL, make_prompt, method_label, passkey_result, passkey_stops,
    READABLE_PROTOCOLS, shutdown_issues, tensor_parallel_shape, token_vocabulary, tokenizer_identity,
    validate_execution, validate_rank_caches, validate_rank_probes, validate_worker_mode,
)

REFERENCES = {"fused": "reference", "uniform-fused": "uniform"}
TURBOQUANT_MODES = ("turboquant_4bit_nc", "turboquant_3bit_nc")


def worker_caches(result):
    return result["cache_by_rank"] if "cache_by_rank" in result else [result["cache"]]


def check_ranks(result, reports, config):
    tp = result["config"].get("tensor_parallel_size", 1)
    if (type(tp) is not int or tp < 1 or not isinstance(reports, list) or len(reports) != tp
            or ("cache" in result) != (tp == 1) or ("cache_by_rank" in result) != (tp > 1)):
        raise ValueError("Missing or ambiguous rank reports")
    if tp == 1:
        return
    probes = result.get("ranks")
    if (not isinstance(probes, list) or len(probes) != tp
            or any(not isinstance(p, dict) or any(type(p.get(k)) is not int
                    for k in ("rank", "device_index", "world_size", "reduced")) for p in probes)):
        raise ValueError("Missing or incomplete tensor parallel probes")
    validate_rank_probes(probes, tp)
    if not probes[0].get("backend") or any(p["backend"] != probes[0]["backend"] for p in probes):
        raise ValueError("Missing or inconsistent collective backend")
    heads = config["num_key_value_heads"]
    if (heads % tp or type(result.get("kv_heads_per_rank")) is not int
            or result["kv_heads_per_rank"] != heads // tp):
        raise ValueError("KV heads per rank differ from the local checkpoint")
    for rank, (probe, report) in enumerate(zip(probes, reports)):
        if (probe["rank"] != rank or not probe.get("device")
                or probe["device"] != report["device"]):
            raise ValueError(f"Collective probe does not match Worker rank {rank}")


def request_e2e_s(row):
    ttft, decode = row["ttft_s"], row["mean_decode_s"]
    # A single delivery may contain every output token, giving zero decode time.
    if (not all(type(t) in (int, float) and math.isfinite(t) for t in (ttft, decode))
            or ttft <= 0 or decode < 0):
        raise ValueError(f"Invalid first-token or decode timing for {row['trial']}")
    expected = ttft + decode * (row["output_tokens"] - 1)
    elapsed = row.get("e2e_s", expected)
    if (type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < ttft
            or not math.isclose(elapsed, expected, rel_tol=1e-6)):
        raise ValueError(f"Inconsistent end-to-end timing for {row['trial']}")
    return elapsed


def request_identity(row):
    return tuple(row.get(k) for k in ("trial", "prompt_sha256", "prompt_tokens", "output_tokens", "passkey"))


def check_protocol(result, *, tokenizer=None, vocabulary=None, allow_page_audit=False, allow_diagnostic=False):
    config = result["config"]
    protocol = result.get("passkey_protocol")
    if allow_diagnostic and (config.get("diagnostic_only") is not True or config.get("mode") != "uniform"
                             or protocol != PASSKEY_PROTOCOL or tokenizer is None):
        raise ValueError("Only explicit uniform diagnostics can record verified passkey misses")
    stops = result.get("passkey_stop_token_ids")
    if protocol is not None:
        if (protocol not in READABLE_PROTOCOLS or not isinstance(stops, list) or not stops
                or not all(type(t) is int and t >= 0 for t in stops)):
            raise ValueError("Invalid passkey protocol or stop tokens")
    elif stops is not None or "diagnostic_only" in config:
        raise ValueError("Missing passkey protocol")
    if not allow_page_audit and config.get("audit_pages", False) not in (False, "0"):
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
    for field in ("build_sha256", "benchmark_sha256"):
        if field not in result:
            continue
        digest = result[field]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid benchmark build identity")
    for r in rows:
        monitored = "allocator_memory" in r or "allocator_memory_by_rank" in r
        if monitored != bool(config.get("measure_memory_peaks")):
            raise ValueError("Inconsistent allocator measurement")
    for r in rows + warmups + profile:
        miss = allow_diagnostic and r.get("correct") is False
        if not miss and ("mode" in config or protocol is not None or "correct" in r) and r.get("correct") is not True:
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
            if (r.get("answer_token_ids") != ids[:end] or not isinstance(r.get("text"), str)
                    or (not miss and (not end or r.get("answer_before_eos") != key
                                      or not r["text"].lstrip().startswith(key)))):
                raise ValueError(f"Inconsistent answer before EOS: {r['trial']}")
            if tokenizer is not None:
                verdict = passkey_result(tokenizer, ids, stops, r["passkey"], vocabulary=vocabulary)
                if (r["correct"] is not verdict["correct"]
                        or r.get("answer_before_eos") != verdict["answer_before_eos"]):
                    raise ValueError(f"Decoded answer before EOS does not match reported verdict: {r['trial']}")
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
    if not allow_diagnostic and config.get("diagnostic_only", False) is not False:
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
                 "benchmark_sha256", "passkey_protocol", "passkey_stop_token_ids", "tokenizer_identity"):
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


def load_result(path, *, allow_legacy=True):
    log = path.with_suffix(".log")
    raw = path.read_bytes() if path.is_file() else None
    issues = shutdown_issues(log, result_sha256=hashlib.sha256(raw).hexdigest() if raw is not None else None)
    if issues:
        raise ValueError(f"{log}: {', '.join(issues)}")
    if raw is None:
        raise ValueError(f"Missing result: {path}")
    result = json.loads(raw)
    protocols = READABLE_PROTOCOLS if allow_legacy else (PASSKEY_PROTOCOL,)
    if result.get("passkey_protocol") not in protocols:
        raise ValueError(f"{path}: missing or invalid passkey protocol")
    if not result.get("build_sha256"):
        raise ValueError(f"{path}: missing benchmark build identity")
    return result


class PasskeyVerifier:
    """Rebuild inputs and answers from a local checkpoint, outside the timed process."""

    def __init__(self, model):
        from transformers import AutoTokenizer

        self.config = json.loads((model / "config.json").read_text(encoding="utf-8"))
        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
        self.identity = tokenizer_identity(model, self.tokenizer)
        self.stops = passkey_stops(self.tokenizer, self.config)
        self.vocabulary = token_vocabulary(self.tokenizer)
        self.prompts = {}

    def prompt_hash(self, length, key):
        if (length, key) not in self.prompts:
            ids = make_prompt(self.tokenizer, length, key, non_thinking=self.config.get("model_type") == "qwen3")
            if len(ids) != length:
                raise ValueError("Rebuilt prompt has the wrong length")
            self.prompts[length, key] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        return self.prompts[length, key]

    def check(self, result, *, allow_page_audit=False, allow_diagnostic=False):
        mode = result["config"]["mode"]
        legacy = result["passkey_protocol"] == LEGACY_PASSKEY_PROTOCOL
        if result["passkey_stop_token_ids"] != self.stops:
            raise ValueError(f"{mode}: stop tokens differ from the local checkpoint")
        if not legacy or "tokenizer_identity" in result:
            identity = result.get("tokenizer_identity")
            if (not isinstance(identity, dict) or any(identity.get(k) != self.identity[k]
                    for k in ("files", "chat_template_sha256"))
                    or not all(identity.get(k) for k in ("transformers", "tokenizers"))):
                raise ValueError(f"{mode}: checkpoint or tokenizer differs from the recorded run")
        check_protocol(result, tokenizer=self.tokenizer, vocabulary=self.vocabulary,
                       allow_page_audit=allow_page_audit, allow_diagnostic=allow_diagnostic)
        reports = worker_caches(result)
        check_ranks(result, reports, self.config)
        for report in reports:
            if mode not in TURBOQUANT_MODES:
                validate_worker_mode(report, mode, allow_legacy=legacy)
            if ("num_hidden_layers" in self.config
                    and len(report["layers"]) != self.config["num_hidden_layers"]):
                raise ValueError(f"{mode}: layer count differs from local checkpoint")
        rows = result["warmup_requests"] + ([result["profile_request"]] if "profile_request" in result else [])
        rows += result["requests"]
        if result["passkey_protocol"] == PASSKEY_PROTOCOL or "execution_start" in result:
            kv_heads = self.config.get("num_key_value_heads", 0) // len(reports)
            validate_execution(result.get("execution_start"), reports, rows, SimpleNamespace(**result["config"]),
                               kv_heads)
        for row in rows:
            if row["prompt_sha256"] != self.prompt_hash(row["prompt_tokens"], row["passkey"]):
                raise ValueError(f"{mode}: prompt differs from local checkpoint for {row['trial']}")
            if self.tokenizer.decode(row["output_token_ids"], skip_special_tokens=True) != row["text"]:
                raise ValueError(f"{mode}: decoded text mismatch for {row['trial']}")
            if not math.isclose(row["output_tokens_per_s"], row["output_tokens"] / request_e2e_s(row)):
                raise ValueError(f"{mode}: inconsistent output rate for {row['trial']}")


def check_turboquant(result, shape, log, query_heads):
    """Only the 32K benchmark produces TurboQuant results. Require the same proofs here."""
    benchmark = Path(__file__).resolve().parents[1] / "turboquant"
    sys.path.insert(0, str(benchmark))
    try:
        from verify_runtime import verify_benchmark

        verify_benchmark(json.loads((benchmark / "runtime.json").read_bytes()))
        from benchmark_results import audit
        from run_32k import DTYPES, MODELS

        args = result["config"]
        method = {mode: key for key, mode in DTYPES.items()}[args["mode"]]
        matches = [cfg for cfg in MODELS.values()
                   if cfg.tp == args["tensor_parallel_size"] and cfg.heads == query_heads
                   and shape == (cfg.kv_heads // cfg.tp, 128, cfg.layers)]
        if len(matches) != 1 or args["block_size"] != 64 or log is None:
            raise ValueError("Expected a supported 32K TurboQuant configuration and launch log")
        audit(result, matches[0], method, args["keys"], {}, {}, log=log)
    finally:
        sys.path.pop(0)


def check_memory(result, shape):
    """Derive KV use from the checkpoint and validated page layout, before taking medians."""
    args = SimpleNamespace(**result["config"])
    args.tensor_parallel_size = tp = getattr(args, "tensor_parallel_size", 1)
    reports = worker_caches(result)
    block = args.block_size
    if type(block) is not int or block not in (64, 128, 256):
        raise ValueError("Invalid KV block size")
    validate_rank_caches(reports, args, shape, allow_legacy=result["passkey_protocol"] != PASSKEY_PROTOCOL)
    heads, dim, layers = shape
    native = args.mode == "bf16"
    exact_token = heads * dim * 4
    payload = 0 if native else block * heads * dim * 6 // 8
    # validate_rank_caches checked each layer's page size against BF16 or PageLayout.
    page = reports[0]["layers"][0]["page_bytes"]
    for report in reports:
        pages = report["pool_pages"]
        if report["block_size"] != block or len({layer["name"] for layer in report["layers"]}) != layers:
            raise ValueError("Invalid KV block size or duplicate layer")
        for layer in report["layers"]:
            if native:
                dims = layer["shape"]
                if (not dims or any(type(n) is not int or n < 1 for n in dims)
                        or math.prod(dims) * 2 != pages * page
                        or (layer["backend"] == "FLASH_ATTN" and dims[-2:] != [heads, dim])
                        or (getattr(args, "native_backend", None) and layer["backend"] != args.native_backend)):
                    raise ValueError("Incorrect native BF16 allocation")
            elif (layer["shape"][0] != pages or layer["page_payload_bytes"] != payload
                  or layer["page_metadata_bytes"] != page - payload
                  or layer["exact_bf16_reserved_bytes"] != (block + 4) * exact_token):
                raise ValueError("Incorrect packed KV allocation")

    for row in result["requests"]:
        # The last sampled token has not passed through attention yet.
        tokens = row["prompt_tokens"] + row["output_tokens"] - 1
        sealed, tail = divmod(tokens, block)
        active = sealed + bool(tail)
        # InQuant page mappings start at 1. Page zero cannot hold request data.
        required = active if native else active + 1
        if tokens < 1 or any(required > report["pool_pages"] for report in reports):
            raise ValueError(f"Request outside KV pool capacity: {row['trial']}")
        # Four exact sink tokens remain live alongside the unsealed tail.
        exact = layers * exact_token * (tokens if native else tail + (4 if sealed else 0))
        packed = 0 if native else layers * sealed
        expected = dict(compressed_payload_bytes=packed * payload,
                        compressed_metadata_bytes=packed * (page - payload),
                        exact_bf16_live_bytes=exact, effective_kv_bytes=exact + packed * page,
                        active_page_capacity_bytes=layers * active * page)
        ranks = row["memory_by_rank"] if tp > 1 else [row["memory"]]
        if not isinstance(ranks, list) or len(ranks) != tp:
            raise ValueError(f"Invalid per-rank KV coverage: {row['trial']}")
        for field, value in expected.items():
            total = row["memory"][field]
            if (type(total) is not int or total != tp * value
                    or any(type(rank[field]) is not int or rank[field] != value for rank in ranks)):
                raise ValueError(f"{args.mode}: inconsistent {field} for {row['trial']}")


def check_timing_traces(result, source, seen):
    """Require independent request timings across every run in this comparison."""
    rows = result["warmup_requests"] + result["requests"]
    if "profile_request" in result:
        rows.append(result["profile_request"])
    for row in rows:
        trace = tuple(update["elapsed_s"] for update in row.get("stream_updates", ()))
        # A single delivery gives only a duration, not a sequence of timestamps.
        if len(trace) < 2:
            continue
        location = f"{source}/{row['trial']}"
        if trace in seen:
            raise ValueError(f"Repeated timing trace: {location} matches {seen[trace]}")
        seen[trace] = location


def check_answers(configs, model, logs):
    if model is None:
        model = Path(next(iter(configs.values()))["config"]["model"])
    verifier = PasskeyVerifier(model)
    traces = {}
    for mode, result in configs.items():
        verifier.check(result)
        check_timing_traces(result, f"{logs[mode]} ({mode})", traces)
        shape = tensor_parallel_shape(model, result["config"].get("tensor_parallel_size", 1))
        if mode in TURBOQUANT_MODES:
            check_turboquant(result, shape, logs[mode], verifier.config["num_attention_heads"])
        else:
            check_memory(result, shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+", help="JSON results with matching sibling .log files")
    parser.add_argument("--model", type=Path, help="Local checkpoint for decoding if the recorded path has moved")
    parser.add_argument("--decode-breakdown", action="store_true",
                        help="Report delivered-token intervals at page boundaries and ordinary steps")
    args = parser.parse_args()
    configs, logs = {}, {}
    for path in args.results:
        try:
            result = load_result(path)
            mode = result["config"]["mode"]
            if not isinstance(mode, str):
                raise ValueError("Invalid mode")
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            parser.error(str(error))
        if mode in configs:
            parser.error(f"Duplicate mode {mode}")
        configs[mode] = result
        logs[mode] = path.with_suffix(".log")
    baseline = configs.get("bf16")
    if baseline is None:
        for mode, reference in REFERENCES.items():
            if configs.keys() == {reference, mode}:
                baseline = configs[reference]
                break
        else:
            parser.error("Include BF16 or a reference/fused or uniform/uniform-fused pair")
    try:
        check_answers(configs, args.model, logs)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError, ImportError) as error:
        parser.error(str(error))
    table, decode_rows = [], []
    table.append("| mode | input | TTFT ms | decode ms/token | E2E ms | output tok/s | effective KV MiB | active pages MiB | pool MiB | passkey | exact output vs reference |")
    table.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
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
            table.append(f"| {label} | {length} | {ttft * 1000:.2f} | {decode * 1000:.2f} | "
                         f"{e2e * 1000:.2f} | {tps:.2f} | {effective:.2f} | {active_pages:.2f} | {pool:.2f} | "
                         f"{correct}/{len(rows)} | {agree} |")
            if args.decode_breakdown:
                complete, boundary, ordinary = decode_intervals(rows, result["config"]["block_size"])
                boundary_ms = f"{median(boundary):.2f}" if boundary else "-"
                ordinary_ms = f"{median(ordinary):.2f}" if ordinary else "-"
                decode_rows.append(f"| {label} | {length} | {complete}/{len(rows)} | "
                                   f"{boundary_ms} ({len(boundary)}) | {ordinary_ms} ({len(ordinary)}) |")
    print("\n".join(table))
    if args.decode_breakdown:
        print("\n| mode | input | single-token streams | page-boundary median ms (steps) | ordinary median ms (steps) |")
        print("| --- | ---: | ---: | ---: | ---: |")
        print("\n".join(decode_rows))


if __name__ == "__main__":
    main()
