"""Generate a resumable V2 quality shard on a single set of allocated cards."""
import argparse
import asyncio
import json
from pathlib import Path
import sqlite3
from time import perf_counter

from prepare_quality import digest, model_input_hashes, validate_prepared
from run_validation import (add_mode_argument, configure_runtime, create_engine, method_label,
                            runtime_versions, tensor_parallel_shape, validate_rank_caches, validate_rank_probes,
                            write_result)


def open_shard(path, header):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=5.0)
    db.execute("PRAGMA synchronous = FULL")
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS records (slot INTEGER PRIMARY KEY, id TEXT UNIQUE, row TEXT NOT NULL)")
            data = json.dumps(header, sort_keys=True)
            db.execute("INSERT OR IGNORE INTO metadata VALUES ('header', ?)", (data,))
            if db.execute("SELECT value FROM metadata WHERE key = 'header'").fetchone()[0] != data:
                raise ValueError("Shard belongs to a different model, frozen input, runtime or placement")
    except Exception:
        db.close()
        raise
    return db


def record_matches(record, case, slot):
    output = record["output_token_ids"]
    return (record["slot"] == slot and record["id"] == case["id"] and record["prompt_sha256"] == case["prompt_sha256"]
            and record["input_tokens"] == len(case["input_ids"]) and record["max_new_tokens"] == case["max_new_tokens"]
            and record["output_tokens"] == len(output) and 0 < len(output) <= case["max_new_tokens"]
            and bool(record["finish_reason"]))


def committed_slots(db, samples, start, stop):
    rows = {}
    for slot, identity, data in db.execute("SELECT slot, id, row FROM records ORDER BY slot"):
        record = json.loads(data)
        if not start <= slot < stop or identity != record["id"] or not record_matches(record, samples[slot], slot):
            raise ValueError(f"Invalid saved example at slot {slot}")
        rows[slot] = record
    return rows


def checked_usage(before, after, prompt, output, block):
    expected_tokens = prompt + output - 1
    if (not before or len(before) != len(after)
            or any(now is None or previous is None or now["active_tokens"] != expected_tokens
                   or now["sealed_pages"] != expected_tokens // block
                   or now["prefill_calls"] - previous["prefill_calls"] != 1
                   or now["decode_calls"] - previous["decode_calls"] != output - 1
                   for previous, now in zip(before, after, strict=True))):
        raise RuntimeError("Worker counters disagree with the completed quality request")
    # 先读后封页。跨过第一完整页的那个 decode 仍读取 BF16 尾部。
    return max(0, output - 1 - max(0, block - prompt))


async def generate(engine, args, case, slot, previous):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    params = SamplingParams(temperature=0, max_tokens=case["max_new_tokens"], output_kind=RequestOutputKind.FINAL_ONLY)
    start = perf_counter()
    final = None
    async for update in engine.generate({"prompt_token_ids": case["input_ids"]}, params, f"quality-{slot}"):
        final = update
    elapsed = perf_counter() - start
    if final is None or not final.finished or len(final.outputs) != 1:
        raise RuntimeError(f"Incomplete generation: {case['id']}")
    result, = final.outputs
    output = list(result.token_ids)
    prompt = len(case["input_ids"])
    row = {"slot": slot, "id": case["id"], "prompt_sha256": case["prompt_sha256"],
           "input_tokens": prompt, "max_new_tokens": case["max_new_tokens"], "prediction": result.text,
           "output_token_ids": output, "output_tokens": len(output), "finish_reason": result.finish_reason,
           "generation_wall_s": elapsed, "compressed_read_steps": 0}
    if not record_matches(row, case, slot):
        raise RuntimeError(f"Invalid generation result: {case['id']}")
    if args.mode != "bf16":
        usage = await engine.collective_rpc("inquant_v2_request_stats")
        row["compressed_read_steps"] = checked_usage(previous, usage, prompt, len(output), args.block_size)
        row["sealed_pages_by_rank"] = [state["sealed_pages"] for state in usage]
        previous = usage
    return row, previous


async def run(args, data, db, existing, receipt_key):
    tp = args.tensor_parallel_size
    shape = tensor_parallel_shape(args.model, tp)
    extension = "check_tensor_parallel.TensorParallelReporter" if tp > 1 else None
    engine = create_engine(args, data["max_model_len"], tensor_parallel_size=tp, worker_extension=extension)
    try:
        ranks = await engine.collective_rpc("inquant_tp_rank_probe") if tp > 1 else []
        if tp > 1:
            validate_rank_probes(ranks, tp)
        before = await engine.collective_rpc("inquant_v2_report")
        validate_rank_caches(before, args, shape, check_execution=False)
        placement = json.dumps([{"device": row["device"], "worker": row["worker"], "pool_pages": row["pool_pages"],
                                 "pool_reserved_bytes": row["pool_reserved_bytes"]} for row in before], sort_keys=True)
        with db:
            db.execute("INSERT OR IGNORE INTO metadata VALUES ('workers', ?)", (placement,))
            if db.execute("SELECT value FROM metadata WHERE key = 'workers'").fetchone()[0] != placement:
                raise ValueError("Worker and cache allocation changed on resume")
        previous = await engine.collective_rpc("inquant_v2_request_stats") if args.mode != "bf16" else None
        observed = False
        for slot in range(args.start, args.stop):
            if slot in existing:
                continue
            case = data["samples"][slot]
            with db:
                # SQLite commits each complete response. An interrupted write leaves the earlier cases resumable.
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT 1 FROM records WHERE slot = ?", (slot,)).fetchone():
                    raise RuntimeError("Another process is using the same shard")
                row, previous = await generate(engine, args, case, slot, previous)
                db.execute("INSERT INTO records VALUES (?, ?, ?)", (slot, row["id"], json.dumps(row, ensure_ascii=False)))
            observed |= row["compressed_read_steps"] > 0
            print("V2_QUALITY_END", method_label(args.mode), data["dataset"], slot, row["id"],
                  row["output_tokens"], flush=True)
        reports = await engine.collective_rpc("inquant_v2_report")
        validate_rank_caches(reports, args, shape, check_execution=observed)
        receipt = {"ranks": ranks, "cache_by_rank": reports}
        with db:
            db.execute("INSERT OR REPLACE INTO metadata VALUES (?, ?)", (receipt_key, json.dumps(receipt)))
        return receipt
    finally:
        engine.shutdown()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--prepared", type=Path, required=True)
    cli.add_argument("--weights-manifest", type=Path, required=True,
                     help="The launcher's independently verified checksum inventory")
    add_mode_argument(cli, ("bf16", "uniform", "fused"), required=True)
    cli.add_argument("--placement", required=True, help="Audited node and physical device identities for this arm")
    cli.add_argument("--source-sha256", required=True, help="Hash of the source package verified by the launcher")
    cli.add_argument("--kv-cache-memory-bytes", type=int, required=True)
    cli.add_argument("--tensor-parallel-size", type=int, default=2)
    cli.add_argument("--value-group-size", type=int, choices=(32, 64), default=64)
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--stop", type=int)
    cli.add_argument("--shard", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    payload = args.prepared.read_bytes()
    data = json.loads(payload)
    validate_prepared(data)
    samples = data["samples"]
    args.stop = len(samples) if args.stop is None else args.stop
    if (not 0 <= args.start < args.stop <= len(samples) or args.kv_cache_memory_bytes <= 0
            or args.tensor_parallel_size < 1 or len(args.source_sha256) != 64
            or any(c not in "0123456789abcdef" for c in args.source_sha256)):
        cli.error("Use a valid shard range, source digest, tensor parallel size and per-rank budget")
    if model_input_hashes(args.model) != data["model_input_sha256"]:
        cli.error("The model's tokenization files or config changed")
    args.platform, args.block_size, args.tile = "dcu", 64, 32
    args.gpu_memory_utilization, args.native_backend, args.direct_write = 0.75, None, False
    args.donor_policy = "min_error"
    args.borrow_pairs = "adaptive" if args.mode == "fused" else 16
    args.value_backend = args.adaptive_k_writer = args.donor = "triton" if args.mode == "fused" else "torch"
    args.seal_batch_pages = None if args.mode == "bf16" else 128
    weights = args.weights_manifest.read_bytes()
    if not weights.strip():
        cli.error("Supply the verified weight inventory")
    header = {"model": data["model"], "dataset": data["dataset"], "prepared_sha256": digest(payload),
              "weights_manifest_sha256": digest(weights), "source_sha256": args.source_sha256,
              "versions": runtime_versions(), "placement": args.placement, "platform": args.platform,
              "tensor_parallel_size": args.tensor_parallel_size, "kv_cache_memory_bytes": args.kv_cache_memory_bytes,
              "block_size": args.block_size, "max_model_len": data["max_model_len"], "mode": args.mode,
              "value_group_size": args.value_group_size, "slice": [args.start, args.stop]}
    db = open_shard(args.shard, header)
    try:
        existing = committed_slots(db, samples, args.start, args.stop)
        receipt_key = "verified_receipt"
        receipt = db.execute("SELECT value FROM metadata WHERE key = ?", (receipt_key,)).fetchone()
        if len(existing) < args.stop - args.start or receipt is None:
            configure_runtime(args)
            receipt = asyncio.run(run(args, data, db, existing, receipt_key))
        else:
            receipt = json.loads(receipt[0])
            print(f"V2_QUALITY_RESUME {method_label(args.mode)} {len(existing)} already verified examples", flush=True)
        records = committed_slots(db, samples, args.start, args.stop)
        if len(records) != args.stop - args.start:
            raise RuntimeError("Shard is incomplete")
        write_result(args.output, {"header": header, "records": list(records.values()), **receipt})
    finally:
        db.close()


if __name__ == "__main__":
    main()
