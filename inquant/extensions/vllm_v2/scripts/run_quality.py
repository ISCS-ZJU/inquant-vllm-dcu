"""Generate a resumable V2 quality shard on a single set of allocated cards."""
import argparse
import asyncio
import json
from pathlib import Path
import sqlite3
import sys
from time import perf_counter
from uuid import uuid4

from inquant.evaluation import fingerprint

from compare_validation import TURBOQUANT_MODES
from prepare_quality import digest, quality_tokenizer, validate_prepared
from run_validation import (add_mode_argument, configure_runtime, create_engine, method_label, passkey_stops,
                            require_mapped_tokens, runtime_versions, start_counters, tensor_parallel_shape,
                            validate_adaptive_k, validate_counter_deltas, validate_rank_caches, validate_rank_probes,
                            write_result)


# A checkpoint is usable only after all its requests pass the Worker checks.
BATCH_SIZE = 64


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
    return (isinstance(output, list) and type(record["slot"]) is int and record["slot"] == slot
            and record["id"] == case["id"] and record["prompt_sha256"] == case["prompt_sha256"]
            and record["input_tokens"] == len(case["input_ids"]) and record["max_new_tokens"] == case["max_new_tokens"]
            and type(record["output_tokens"]) is int and record["output_tokens"] == len(output) and 0 < len(output) <= case["max_new_tokens"]
            and all(type(token) is int and token >= 0 for token in output)
            and (record["finish_reason"] == "stop"
                 or record["finish_reason"] == "length" and len(output) == case["max_new_tokens"]))


def checked_prediction(record, tokenizer, vocabulary):
    """Reconstruct the scoring input, independently of the shard's saved text."""
    ids = record["output_token_ids"]
    require_mapped_tokens(ids, vocabulary)
    # The quality sampler stops at the first EOS. Never join answer text on
    # opposite sides of a stop token, even if the saved text also does so.
    stops = passkey_stops(tokenizer, {})
    cap = record["max_new_tokens"]
    ended = bool(ids) and ids[-1] in stops
    if (not ids or len(ids) > cap or any(token in stops for token in ids[:-1])
            or record["finish_reason"] != ("stop" if ended else "length")
            or not ended and len(ids) != cap):
        raise ValueError(f"Prediction conflicts with EOS or length limit at slot {record['slot']}")
    decoded = tokenizer.decode(ids[:-1] if ended else ids, skip_special_tokens=True)
    saved = record["prediction"]
    if saved != decoded:
        # vLLM can buffer the last incomplete UTF-8 character at a length cap.
        # Only tolerate a missing replacement character and its optional space.
        if not (record["finish_reason"] == "length" and len(ids) == record["max_new_tokens"]
                and isinstance(saved, str) and decoded.startswith(saved)
                and decoded[len(saved):] in ("\ufffd", " \ufffd")):
            raise ValueError(f"Prediction disagrees with output IDs at slot {record['slot']}")
    return decoded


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
    return read_steps(prompt, output, block)


def read_steps(prompt, output, block):
    # 先读后封页。跨过第一完整页的那个 decode 仍读取 BF16 尾部。
    return max(0, output - 1 - max(0, block - prompt))


def request_id(slot):
    return f"quality-{slot}"


async def generate(engine, args, case, slot, previous):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    params = SamplingParams(temperature=0, max_tokens=case["max_new_tokens"], ignore_eos=False,
                            stop_token_ids=args.stop_token_ids, output_kind=RequestOutputKind.FINAL_ONLY)
    # Keep the frozen prompt independent of any list an engine adapter can edit.
    snapshot = tuple(case["input_ids"])
    if fingerprint(snapshot) != case["prompt_sha256"]:
        raise ValueError(f"Frozen prompt changed at slot {slot}")
    inputs = {"prompt_token_ids": list(snapshot)}
    trial = request_id(slot)
    start = perf_counter()
    final = None
    async for update in engine.generate(inputs, params, trial):
        if final is not None:
            raise RuntimeError(f"Multiple final responses at slot {slot}")
        final = update
    elapsed = perf_counter() - start
    if final is None or not final.finished or len(final.outputs) != 1:
        raise RuntimeError(f"Incomplete generation: {case['id']}")
    # RequestOutput carries the external request ID, not the internal scheduler ID.
    returned = getattr(final, "prompt_token_ids", None)
    if (getattr(final, "request_id", None) != trial or not isinstance(returned, (list, tuple))
            or tuple(returned) != snapshot or inputs.get("prompt_token_ids") != list(snapshot)):
        raise RuntimeError(f"Quality response does not match request at slot {slot}")
    response_prompt = fingerprint(returned)
    if response_prompt != case["prompt_sha256"]:
        raise RuntimeError(f"Quality response prompt differs at slot {slot}")
    result, = final.outputs
    output = list(result.token_ids)
    prompt = len(snapshot)
    row = {"slot": slot, "id": case["id"], "prompt_sha256": case["prompt_sha256"],
           "request_id": final.request_id, "response_prompt_sha256": response_prompt,
           "input_tokens": prompt, "max_new_tokens": case["max_new_tokens"], "prediction": result.text,
           "output_token_ids": output, "output_tokens": len(output), "finish_reason": result.finish_reason,
           "generation_wall_s": elapsed, "compressed_read_steps": 0}
    if not record_matches(row, case, slot):
        raise RuntimeError(f"Invalid generation result: {case['id']}")
    if args.mode in TURBOQUANT_MODES:
        # TurboQuant has no InQuant sealed-page counters.
        row["compressed_read_steps"] = None
    elif args.mode != "bf16":
        usage = await engine.collective_rpc("inquant_v2_request_stats")
        row["compressed_read_steps"] = checked_usage(previous, usage, prompt, len(output), args.block_size)
        row["sealed_pages_by_rank"] = [state["sealed_pages"] for state in usage]
        previous = usage
    return row, previous


def quality_settings(args):
    args.platform, args.block_size, args.tile = "dcu", 64, 32
    args.gpu_memory_utilization, args.native_backend, args.direct_write = 0.75, None, False
    args.donor_policy = "min_error"
    args.borrow_pairs = "adaptive" if args.mode == "fused" else 16
    args.value_backend = args.adaptive_k_writer = args.donor = "triton" if args.mode == "fused" else "torch"
    args.seal_batch_pages = 128 if args.mode in ("fused", "uniform") else None


def placement(reports):
    return [(row["device"], row["worker"], row["pool_pages"], row["pool_reserved_bytes"]) for row in reports]


def batch_digest(header, batch, records):
    # Bind the exact rows and runtime to the report. The hash detects changes,
    # but does not authenticate the producer of a shard.
    evidence = {k: v for k, v in batch.items() if k != "sha256"}
    return digest(json.dumps([header, evidence, records], sort_keys=True, allow_nan=False).encode())


def validate_batch(args, shape, batch, rows, *, require_identity=True, header=None):
    tp, block = args.tensor_parallel_size, args.block_size
    ranks, reports = batch["ranks"], batch["cache_by_rank"]
    if len(reports) != tp:
        raise ValueError("Missing Worker cache report")
    if tp > 1:
        validate_rank_probes(ranks, tp)
        if any(probe["rank"] != i or not probe["backend"] or probe["device"] != reports[i]["device"]
               for i, probe in enumerate(ranks)):
            raise ValueError("Worker and tensor parallel rank do not match")
    elif ranks:
        raise ValueError("Unexpected rank probes for a single Worker")

    # A short request may complete with no history reads, or even no decode.
    # Still check allocations, layer counts and every request that did execute.
    tq = args.mode in TURBOQUANT_MODES
    packed = args.mode in ("fused", "uniform")
    decodes = sum(row["output_tokens"] - 1 for row in rows)
    lengths = [row["input_tokens"] + row["output_tokens"] - 1 for row in rows]
    longest = max(lengths)
    active_pages = (longest + block - 1) // block
    sealed = 0
    for slot, (row, length) in enumerate(zip(rows, lengths, strict=True), start=batch["slice"][0]):
        if require_identity and (row.get("request_id") != request_id(slot)
                                 or row.get("response_prompt_sha256") != row["prompt_sha256"]):
            raise ValueError(f"Missing or inconsistent quality response identity at slot {slot}")
        if tq:
            if (not require_identity or not isinstance(row["prediction"], str)
                    or row["compressed_read_steps"] is not None or "sealed_pages_by_rank" in row
                    or length > header["max_model_len"]):
                raise ValueError(f"Invalid TurboQuant quality evidence at slot {slot}")
            continue
        prompt, output = row["input_tokens"], row["output_tokens"]
        pages = length // block
        steps = read_steps(prompt, output, block) if packed else 0
        if (not isinstance(row["prediction"], str) or type(row["compressed_read_steps"]) is not int
                or row["compressed_read_steps"] != steps
                or packed and row["sealed_pages_by_rank"] != [pages] * tp):
            raise ValueError(f"Invalid prediction or cache usage at slot {row['slot']}")
        sealed += pages
    if tq:
        from quality_turboquant import validate_workers

        if batch["start_counters"] != [] or header["mode"] != args.mode:
            raise ValueError("Incompatible TurboQuant execution batch")
        validate_workers(header, shape, reports, decoded=bool(decodes))
        return
    validate_rank_caches(reports, args, shape, check_execution=bool(decodes and sealed))
    starts = batch["start_counters"]
    if len(starts) != (tp if packed else 0):
        raise ValueError("Missing initial layer counters")
    if packed:
        validate_counter_deltas(starts, reports, prefill=len(rows), decode=decodes,
                                page_heads=sealed * shape[0] if args.borrow_pairs == "adaptive" else 0)
    for rank, report in enumerate(reports):
        names = {layer["name"] for layer in report["layers"]}
        if (not report["device"] or report["block_size"] != block or len(names) != shape[2]
                or any(not layer["backend"] for layer in report["layers"])
                or report["pool_pages"] <= 0 or report["pool_reserved_bytes"] <= 0):
            raise ValueError("Inconsistent Worker placement or layer inventory")
        # Compressed pages use physical indices 1 through pool_pages - 1.
        usable = report["pool_pages"] - 1 if packed else report["pool_pages"]
        if active_pages > usable:
            raise ValueError(f"Quality batch needs {active_pages} KV pages on rank {rank}, only {usable} usable")
        if not packed:
            continue
        # The peak spans the Worker's lifetime, but the live cache belongs to the last request.
        for layer in report["layers"]:
            if (layer["shape"][0] != report["pool_pages"]
                    or any(type(layer.get(k)) is not int for k in ("active_tokens", "sealed_pages", "peak_tokens"))
                    or layer["active_tokens"] != lengths[-1] or layer["sealed_pages"] != lengths[-1] // block
                    or not longest <= layer["peak_tokens"] <= usable * block):
                raise ValueError(f"Inconsistent quality cache state on rank {rank}, layer {layer['name']}")
        if args.mode == "fused" and decodes and report["decode_workspace_bytes"] <= 0:
            raise ValueError("Missing fused decode workspace")
        if args.borrow_pairs == "adaptive" and sealed and not decodes:
            for layer in report["layers"]:
                validate_adaptive_k(layer, shape[0])


def verified_prefix(args, header, shape, batches, records, *, require_identity=True):
    """Return the first slot not covered by contiguous, checked receipts."""
    slot = args.start
    seen = set()
    for batch in batches:
        start, stop = batch["slice"]
        if (start != slot or not start < stop <= args.stop or batch["rank_shape"] != list(shape)
                or not batch["id"] or batch["id"] in seen or batch["ranks"] != batches[0]["ranks"]
                or placement(batch["cache_by_rank"]) != placement(batches[0]["cache_by_rank"])):
            raise ValueError("Unexpected execution batch, rank or slot range")
        seen.add(batch["id"])
        if any(i not in records for i in range(start, stop)):
            raise ValueError("Execution receipt covers missing records")
        rows = [records[i] for i in range(start, stop)]
        if batch["sha256"] != batch_digest(header, batch, rows):
            raise ValueError("Execution receipt does not match this shard")
        validate_batch(args, shape, batch, rows, require_identity=require_identity, header=header)
        slot = stop
    return slot


async def run(args, data, db, existing, receipt_key, decoding):
    tp = args.tensor_parallel_size
    shape = tensor_parallel_shape(args.model, tp)
    header = json.loads(db.execute("SELECT value FROM metadata WHERE key = 'header'").fetchone()[0])
    lookup = "SELECT value FROM metadata WHERE key = ?"
    saved = db.execute(lookup, (receipt_key,)).fetchone()
    # Old shard-level receipts have no verifiable slot coverage.
    batches = json.loads(saved[0]).get("execution_batches", []) if saved else []
    first = verified_prefix(args, header, shape, batches, existing)
    for slot in range(args.start, first):
        checked_prediction(existing[slot], *decoding)
    if first == args.stop:
        print(f"V2_QUALITY_RESUME {method_label(args.mode)} {first - args.start} already verified examples", flush=True)
    else:
        await run_pending(args, data, db, header, shape, batches, first, receipt_key, saved, decoding)
    last = batches[-1]
    return {"execution_batches": batches, "ranks": last["ranks"], "cache_by_rank": last["cache_by_rank"]}


async def run_pending(args, data, db, header, shape, batches, first, receipt_key, saved, decoding):
    tp = args.tensor_parallel_size
    tq = args.mode in TURBOQUANT_MODES
    if tq:
        import quality_turboquant

        engine = quality_turboquant.create_engine(args, header, shape)
    else:
        extension = "check_tensor_parallel.TensorParallelReporter" if tp > 1 else None
        engine = create_engine(args, data["max_model_len"], tensor_parallel_size=tp, worker_extension=extension)
    try:
        ranks = await engine.collective_rpc("inquant_tp_rank_probe") if tp > 1 else []
        if tp > 1:
            validate_rank_probes(ranks, tp)
        before = await engine.collective_rpc("inquant_v2_report")
        if tq:
            quality_turboquant.validate_workers(header, shape, before, decoded=False)
        else:
            validate_rank_caches(before, args, shape, check_execution=False)
        if batches and (ranks != batches[0]["ranks"] or placement(before) != placement(batches[0]["cache_by_rank"])):
            raise ValueError("Worker or cache allocation changed on resume")
        previous = None
        if args.mode in ("fused", "uniform"):
            previous = await engine.collective_rpc("inquant_v2_request_stats")
        for start in range(first, args.stop, BATCH_SIZE):
            stop = min(start + BATCH_SIZE, args.stop)
            counters = start_counters(before, args.mode)
            rows = []
            with db:
                # Keep responses and their own Worker verification in the same
                # transaction. A crash can lose at most the unfinished batch.
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT value FROM metadata WHERE key = ?", (receipt_key,)).fetchone() != saved:
                    raise RuntimeError("Another process is using the same shard")
                for slot in range(start, stop):
                    row, previous = await generate(engine, args, data["samples"][slot], slot, previous)
                    checked_prediction(row, *decoding)
                    rows.append(row)
                    db.execute("INSERT INTO records VALUES (?, ?, ?) "
                               "ON CONFLICT(slot) DO UPDATE SET id=excluded.id, row=excluded.row",
                               (slot, row["id"], json.dumps(row, ensure_ascii=False)))
                    print("V2_QUALITY_END", method_label(args.mode), data["dataset"], slot, row["id"],
                          row["output_tokens"], flush=True)
                reports = await engine.collective_rpc("inquant_v2_report")
                batch = {"id": uuid4().hex, "slice": [start, stop], "rank_shape": list(shape), "ranks": ranks,
                         "start_counters": counters, "cache_by_rank": reports}
                validate_batch(args, shape, batch, rows, header=header)
                if placement(reports) != placement(before):
                    raise RuntimeError("Worker placement changed during execution")
                batch["sha256"] = batch_digest(header, batch, rows)
                batches.append(batch)
                saved = (json.dumps({"execution_batches": batches}),)
                db.execute("INSERT OR REPLACE INTO metadata VALUES (?, ?)", (receipt_key, saved[0]))
                before = reports
    finally:
        engine.shutdown()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--prepared", type=Path, required=True)
    cli.add_argument("--weights-manifest", type=Path, required=True,
                     help="The launcher's independently verified checksum inventory")
    add_mode_argument(cli, ("bf16", "uniform", "fused", *TURBOQUANT_MODES), required=True)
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
    if args.mode in TURBOQUANT_MODES:
        from quality_turboquant import launch

        if launch(args.mode, sys.argv[1:]):
            return
    payload = args.prepared.read_bytes()
    data = json.loads(payload)
    validate_prepared(data)
    samples = data["samples"]
    args.stop = len(samples) if args.stop is None else args.stop
    if (not 0 <= args.start < args.stop <= len(samples) or args.kv_cache_memory_bytes <= 0
            or args.tensor_parallel_size < 1 or len(args.source_sha256) != 64
            or any(c not in "0123456789abcdef" for c in args.source_sha256)):
        cli.error("Use a valid shard range, source digest, tensor parallel size and per-rank budget")
    decoding = quality_tokenizer(data, args.model)
    args.stop_token_ids = passkey_stops(decoding[0], {})
    quality_settings(args)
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
        configure_runtime(args)
        receipt = asyncio.run(run(args, data, db, existing, "verified_receipt", decoding))
        records = committed_slots(db, samples, args.start, args.stop)
        if len(records) != args.stop - args.start:
            raise RuntimeError("Shard is incomplete")
        write_result(args.output, {"header": header, "records": list(records.values()), **receipt})
    finally:
        db.close()


if __name__ == "__main__":
    main()
