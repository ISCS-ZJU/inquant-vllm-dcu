"""Prepare and score a separate NarrativeQA/Qasper pilot with Runner V2."""
import argparse
import asyncio
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
import string
from zipfile import ZipFile

from compare_validation import worker_caches
from run_quality import checked_prediction
from run_validation import (
    INQUANT_DCU,
    add_mode_argument,
    allocator_peak,
    collect_final,
    configure_runtime,
    create_engine,
    method_label,
    parse_borrow_pairs,
    passkey_stops,
    runtime_versions,
    tensor_parallel_shape,
    token_vocabulary,
    validate_rank_caches,
    validate_rank_probes,
    write_result,
)


TASKS = ("narrativeqa", "qasper")
MODES = ("bf16", "uniform", "reference", "fused")
SOURCE_REVISION = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
MAX_OUTPUT = 128
MAX_INPUT = 32768 - MAX_OUTPUT
MIN_INPUT = 4096
SEED = 741
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")
SAMPLE_FIELDS = ("id", "dataset", "document_sha256", "prompt_sha256", "answers")


def digest(value):
    return hashlib.sha256(value).hexdigest()


def normalized_words(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def answer_f1(prediction, answers):
    pred = normalized_words(prediction)
    scores = []
    for answer in answers:
        gold = normalized_words(answer)
        common = sum((Counter(pred) & Counter(gold)).values())
        scores.append(2 * common / (len(pred) + len(gold)) if common else 0.0)
    return max(scores)


def document_prompt(tokenizer, doc, question):
    content = ("Read the document, then answer in one short phrase or sentence. "
               "If the answer is missing, reply unanswerable.\n\n"
               f"Document:\n{doc}\n\nQuestion: {question.strip()}")
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    return tokenizer.encode(prompt, add_special_tokens=False)


def select_samples(tasks, tokenizer, per_task):
    samples = []
    for task, rows in tasks.items():
        seen = set()
        ordered = sorted(rows, key=lambda row: digest(f"{SEED}/{task}/{row['_id']}".encode()))
        for row in ordered:
            doc = row["context"]
            doc_hash = digest(doc.encode())
            if doc_hash in seen:
                continue
            answers = row["answers"]
            if not answers or not all(isinstance(answer, str) and answer.strip() for answer in answers):
                continue
            ids = document_prompt(tokenizer, doc, row["input"])
            if not MIN_INPUT <= len(ids) <= MAX_INPUT:
                continue
            # 按固定顺序挑选能容纳完整原文的样本，同一篇长文只保留一道题。
            seen.add(doc_hash)
            samples.append({"id": f"{task}:{row['_id']}", "dataset": task, "document_sha256": doc_hash,
                            "prompt_sha256": digest(json.dumps(ids).encode()), "input_ids": ids,
                            "answers": answers})
            if len(seen) == per_task:
                break
        if not seen:
            raise ValueError(f"{task} provides no in-budget documents")
    return samples


def balance_samples(samples, total):
    first, second = ([row for row in samples if row["dataset"] == task] for task in TASKS)
    # 优先均分样本。某个任务的完整长文不足时，按固定顺序由另一个任务补足。
    first_count = min(len(first), (total + 1) // 2)
    second_count = min(len(second), total - first_count)
    first_count = min(len(first), total - second_count)
    if first_count + second_count != total:
        raise ValueError(f"Only {first_count + second_count} eligible unique documents for {total} samples")
    return first[:first_count] + second[:second_count]


def prepare(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tasks = {}
    source_files = {}
    with ZipFile(args.archive) as archive:
        for task in TASKS:
            name = f"data/{task}.jsonl"
            raw = archive.read(name)
            tasks[task] = [json.loads(row) for row in raw.splitlines() if row.strip()]
            source_files[name] = digest(raw)
    total = args.total_samples
    samples = select_samples(tasks, tokenizer, total if total is not None else args.per_task)
    if total is not None:
        samples = balance_samples(samples, total)
    counts = Counter(sample["dataset"] for sample in samples)
    selection = {"total_samples": total} if total is not None else {"per_task": args.per_task}
    write_result(args.output, {
        "protocol": {"source": "zai-org/LongBench", "revision": SOURCE_REVISION, "source_files": source_files,
                     "min_input": MIN_INPUT, "max_input": MAX_INPUT, "max_output": MAX_OUTPUT,
                     "seed": SEED, **selection, "sample_counts": counts,
                     "tokenizer_sha256": {name: digest((args.model / name).read_bytes())
                                          for name in TOKENIZER_FILES}},
        "samples": samples,
    })
    for task in TASKS:
        lengths = [len(row["input_ids"]) for row in samples if row["dataset"] == task]
        print(task, len(lengths), min(lengths), max(lengths))


def read_prepared(path, model):
    from transformers import AutoTokenizer

    blob = path.read_bytes()
    prepared = json.loads(blob)
    samples, protocol = prepared["samples"], prepared["protocol"]
    if protocol["tokenizer_sha256"] != {name: digest((model / name).read_bytes()) for name in TOKENIZER_FILES}:
        raise ValueError("Tokenizer does not match the frozen prompts")
    counts = Counter(row["dataset"] for row in samples)
    if (not samples or counts != protocol["sample_counts"] or protocol["max_output"] != MAX_OUTPUT
            or len({row["id"] for row in samples}) != len(samples)):
        raise ValueError("Incomplete or duplicate QA samples")
    if any(digest(json.dumps(row["input_ids"]).encode()) != row["prompt_sha256"] for row in samples):
        raise ValueError("Prepared token IDs do not match the sample hashes")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    return blob, prepared, tokenizer


def decode_answer(row, tokenizer, vocabulary):
    return checked_prediction({"slot": row["id"], "max_new_tokens": MAX_OUTPUT,
                               "output_token_ids": row["token_ids"], "finish_reason": row["finish_reason"],
                               "prediction": row["prediction"]}, tokenizer, vocabulary)


async def generate_qa_requests(engine, samples, tokenizer):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    params = SamplingParams(temperature=0, max_tokens=MAX_OUTPUT, stop_token_ids=passkey_stops(tokenizer, {}),
                            output_kind=RequestOutputKind.FINAL_ONLY)
    vocabulary = token_vocabulary(tokenizer)
    results = []
    for sample in samples:
        print(f"LONGQA_BEGIN {sample['id']} {len(sample['input_ids'])}", flush=True)
        response = await collect_final(engine, sample["input_ids"], params, sample["id"])
        answer, = response.outputs
        row = {key: sample[key] for key in SAMPLE_FIELDS}
        row.update(request_id=response.request_id,
                   response_prompt_sha256=digest(json.dumps(response.prompt_token_ids).encode()),
                   input_tokens=len(sample["input_ids"]), prediction=answer.text,
                   token_ids=list(answer.token_ids), finish_reason=answer.finish_reason)
        row["prediction"] = decode_answer(row, tokenizer, vocabulary)
        row["score"] = answer_f1(row["prediction"], sample["answers"])
        results.append(row)
        print(f"LONGQA_END {sample['id']} {row['score']:.6f}", flush=True)
    return results


async def evaluate(args):
    blob, prepared, tokenizer = read_prepared(args.prepared, args.model)
    samples = prepared["samples"]
    max_len = max(len(sample["input_ids"]) for sample in samples) + MAX_OUTPUT
    protocol = prepared["protocol"]
    if "final_set" in protocol:
        # 正式清单按预定上限分配，四条路径均使用 32768 上下文和相同生成上限。
        locked_max_len = protocol["max_input"] + protocol["max_output"]
        if (protocol["max_output"] != MAX_OUTPUT or max_len > locked_max_len
                or min(len(sample["input_ids"]) for sample in samples) < protocol["min_input"]):
            raise ValueError("The frozen evaluation prompts do not fit their length protocol")
        max_len = locked_max_len
    tp = args.tensor_parallel_size
    shape = tensor_parallel_shape(args.model, tp)
    extension = "check_tensor_parallel.TensorParallelReporter" if tp > 1 else None
    engine = create_engine(args, max_len, tensor_parallel_size=tp, worker_extension=extension)
    try:
        if tp > 1:
            ranks = await engine.collective_rpc("inquant_tp_rank_probe")
            validate_rank_probes(ranks, tp)
        before = await engine.collective_rpc("inquant_v2_report")
        validate_rank_caches(before, args, shape, check_execution=False)
        peaks = None
        if getattr(args, "borrow_pairs", 16) == "adaptive":
            memory_before = await engine.collective_rpc("inquant_v2_memory_snapshot", args=(True,))
        results = await generate_qa_requests(engine, samples, tokenizer)
        if getattr(args, "borrow_pairs", 16) == "adaptive":
            memory_after = await engine.collective_rpc("inquant_v2_memory_snapshot")
            if len(memory_before) != tp or len(memory_after) != tp:
                raise RuntimeError(f"Expected {tp} allocator snapshots for adaptive K")
            peaks = [allocator_peak(start, end) for start, end in zip(memory_before, memory_after, strict=True)]
        caches = await engine.collective_rpc("inquant_v2_report")
        validate_rank_caches(caches, args, shape)
    finally:
        engine.shutdown()
    result = {"config": vars(args), "versions": runtime_versions(),
              "prepared_sha256": digest(blob), "protocol": protocol, "requests": results}
    if "final_set" in protocol:
        result["max_model_len"] = max_len
    if peaks is not None:
        result["allocator_peaks_by_rank"] = peaks
    if tp > 1:
        result.update(ranks=ranks, cache_by_rank=caches, kv_heads_per_rank=shape[0])
    else:
        result["cache"] = caches[0]
    return result


def summarize(root, *, model=None, prepared=None):
    runs = {mode: json.loads((root / f"{mode}.json").read_text(encoding="utf-8")) for mode in MODES}
    baseline = runs["bf16"]
    reference = runs["reference"]
    blob, data, tokenizer = read_prepared(prepared or Path(baseline["config"]["prepared"]),
                                          model or Path(baseline["config"]["model"]))
    if set(data["protocol"]["sample_counts"]) != set(TASKS):
        raise ValueError("Expected NarrativeQA and Qasper for this pilot summary")
    vocabulary = token_vocabulary(tokenizer)
    layout = ("page_bytes", "page_payload_bytes", "page_metadata_bytes", "exact_bf16_reserved_bytes")
    reference_storage = [(cache["pool_reserved_bytes"], [[row[key] for key in layout] for row in cache["layers"]])
                         for cache in worker_caches(reference)]
    for mode, run in runs.items():
        if (run["config"]["mode"] != mode or run["versions"] != baseline["versions"]
                or run.get("ranks") != baseline.get("ranks")
                or run["config"]["kv_cache_memory_bytes"] != baseline["config"]["kv_cache_memory_bytes"]
                or run["prepared_sha256"] != digest(blob) or run["protocol"] != data["protocol"]):
            raise ValueError(f"Mismatched QA inputs or runtime for {mode}")
        for sample, row in zip(data["samples"], run["requests"], strict=True):
            if (any(row[key] != sample[key] for key in SAMPLE_FIELDS)
                    or row["input_tokens"] != len(sample["input_ids"]) or row.get("request_id") != sample["id"]
                    or row.get("response_prompt_sha256") != sample["prompt_sha256"]):
                raise ValueError(f"Mismatched QA response for {mode}: {sample['id']}")
            prediction = decode_answer(row, tokenizer, vocabulary)
            if row["score"] != answer_f1(prediction, sample["answers"]):
                raise ValueError(f"Score did not reproduce for {mode}: {sample['id']}")
        if mode != "bf16":
            storage = [(cache["pool_reserved_bytes"], [[row[key] for key in layout] for row in cache["layers"]])
                       for cache in worker_caches(run)]
            if storage != reference_storage:
                raise ValueError(f"Compressed layout or budget differed for {mode}")

    print("| 路径 | NarrativeQA F1 | Qasper F1 | 全部 F1 | 与 BF16 相同输出 token |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for mode, run in runs.items():
        rows = run["requests"]
        scores = [100 * mean(row["score"] for row in rows if row["dataset"] == task) for task in TASKS]
        exact = sum(row["token_ids"] == base["token_ids"] for row, base in zip(rows, baseline["requests"], strict=True))
        print(f"| {method_label(mode)} | {scores[0]:.2f} | {scores[1]:.2f} | {100 * mean(row['score'] for row in rows):.2f} | "
              f"{exact}/{len(rows)} |")
    for task in TASKS:
        lengths = [row["input_tokens"] for row in baseline["requests"] if row["dataset"] == task]
        print(f"{task} 输入 {min(lengths)}–{max(lengths)} token，共 {len(lengths)} 条。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--archive", type=Path, required=True)
    prep.add_argument("--model", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    selection = prep.add_mutually_exclusive_group()
    selection.add_argument("--per-task", type=int, default=12)
    selection.add_argument("--total-samples", type=int)
    run = commands.add_parser("run")
    run.add_argument("--prepared", type=Path, required=True)
    run.add_argument("--model", type=Path, required=True)
    add_mode_argument(run, MODES, required=True)
    run.add_argument("--tensor-parallel-size", type=int, default=1)
    run.add_argument("--kv-cache-memory-bytes", type=int, default=3 * 2**30)
    run.add_argument("--value-backend", choices=("torch", "triton"), default="torch")
    run.add_argument("--value-group-size", type=int, choices=(32, 64), default=64)
    run.add_argument("--donor-policy", choices=("min_error", "neighbors"), default="min_error")
    run.add_argument("--borrow-pairs", choices=(8, 16, "adaptive"), type=parse_borrow_pairs, default=16)
    run.add_argument("--share-adaptive-k", action="store_true")
    run.add_argument("--check-k-by-layer", action="store_true")
    run.add_argument("--adaptive-k-writer", choices=("torch", "triton"), default="torch")
    run.add_argument("--seal-batch-pages", type=int, help="Override full-page batching during InQuant prefill")
    run.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("summary")
    report.add_argument("results", type=Path)
    report.add_argument("--model", type=Path, help="Tokenizer directory if the checkpoint moved")
    report.add_argument("--prepared", type=Path, help="Original prepared file if the inputs moved")
    args = parser.parse_args()
    if args.command == "prepare":
        if args.per_task < 1 or (args.total_samples is not None and args.total_samples < len(TASKS)):
            parser.error("Each task needs at least one sample")
        prepare(args)
    elif args.command == "summary":
        summarize(args.results, model=args.model, prepared=args.prepared)
    else:
        if args.tensor_parallel_size < 1 or args.kv_cache_memory_bytes < 1:
            parser.error("Use a positive tensor parallel size and KV cache budget")
        if args.borrow_pairs == "adaptive" and (args.mode not in ("reference", "fused")
                                                or args.donor_policy != "min_error"):
            parser.error(f"Adaptive borrow pairs require reference/{INQUANT_DCU}, min_error and staged writes")
        if args.value_backend == "triton" and not (args.mode == "fused" or args.borrow_pairs == "adaptive"):
            parser.error(f"Triton V2 in LongBench requires {INQUANT_DCU} direct writes or adaptive borrow pairs")
        if args.share_adaptive_k and args.borrow_pairs != "adaptive":
            parser.error("--share-adaptive-k requires --borrow-pairs adaptive")
        if args.check_k_by_layer and args.borrow_pairs != "adaptive":
            parser.error("--check-k-by-layer requires --borrow-pairs adaptive")
        if args.adaptive_k_writer != "torch" and args.borrow_pairs != "adaptive":
            parser.error("--adaptive-k-writer triton requires --borrow-pairs adaptive")
        if args.seal_batch_pages is not None and (args.seal_batch_pages < 1 or args.mode == "bf16"):
            parser.error("Use a positive seal batch page count only for InQuant modes")
        args.platform, args.block_size, args.tile = "dcu", 64, 32
        args.gpu_memory_utilization = 0.75
        args.native_backend = None
        # 正式首批默认每次封 64 页。交付复跑显式传 128 页以核验性能候选。
        if args.mode != "bf16" and args.seal_batch_pages is None:
            args.seal_batch_pages = 64
        args.direct_write = args.mode == "fused" and args.borrow_pairs != "adaptive"
        args.donor = "triton" if args.mode in ("reference", "fused") else "torch"
        configure_runtime(args)
        write_result(args.output, asyncio.run(evaluate(args)))


if __name__ == "__main__":
    main()
