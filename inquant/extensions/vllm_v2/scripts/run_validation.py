"""Run one configuration per process and report actual pages and streamed timing."""
import argparse
import asyncio
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter


UNIFORM_MODES = ("uniform", "uniform-fused")
FUSED_MODES = ("fused", "uniform-fused")
INQUANT_DCU = "InQuant_DCU"
PASSKEY_PROTOCOL = "exact-before-eos-v3"
LEGACY_PASSKEY_PROTOCOL = "exact-before-eos-v1"
READABLE_PROTOCOLS = (PASSKEY_PROTOCOL, "exact-before-eos-v2", LEGACY_PASSKEY_PROTOCOL)


def tokenizer_identity(model, tokenizer):
    """Record the files used for tokenization and the template actually selected by Transformers."""
    model = Path(model)
    names = ("config.json", "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt",
             "added_tokens.json", "special_tokens_map.json", "chat_template.jinja")
    files = {name: hashlib.sha256((model / name).read_bytes()).hexdigest()
             for name in names if (model / name).is_file()}
    template = tokenizer.get_chat_template() if tokenizer.chat_template else None
    return dict(files=files, chat_template_sha256=hashlib.sha256(template.encode()).hexdigest() if template else None,
                transformers=importlib.metadata.version("transformers"), tokenizers=importlib.metadata.version("tokenizers"))


def token_vocabulary(tokenizer):
    # The model vocabulary may include padding or holes. get_vocab also covers added tokens.
    return frozenset(tokenizer.get_vocab().values())


def require_mapped_tokens(ids, vocabulary):
    for token in ids:
        if type(token) is not int or token < 0 or token not in vocabulary:
            raise ValueError(f"Unmapped token ID: {token!r}")


def passkey_stops(tokenizer, model_config):
    """Qwen checkpoints can use both an end-of-turn token and end-of-text."""
    stops = set()
    for value in (tokenizer.eos_token_id, model_config.get("eos_token_id")):
        for token in value if isinstance(value, (list, tuple)) else [value]:
            if type(token) is int and token >= 0:
                stops.add(token)
    for name in ("<|im_end|>", "<|endoftext|>"):
        if name in tokenizer.all_special_tokens:
            stops.add(tokenizer.convert_tokens_to_ids(name))
    if not stops:
        raise ValueError("Missing end-of-answer token for the passkey test")
    return sorted(stops)


def passkey_result(tokenizer, tokens, stops, key, *, vocabulary=None):
    require_mapped_tokens(tokens, token_vocabulary(tokenizer) if vocabulary is None else vocabulary)
    # Fixed-length timing deliberately continues after the model finishes.
    end = next((i for i, token in enumerate(tokens) if token in stops), len(tokens))
    answer = tokenizer.decode(tokens[:end], skip_special_tokens=False).strip()
    return {"answer_before_eos": answer, "answer_token_ids": list(tokens[:end]), "correct": answer == str(key)}


def method_label(mode):
    return INQUANT_DCU if mode == "fused" else mode


def add_mode_argument(parser, choices, **kwargs):
    # Keep the serialized mode and existing experiment commands compatible.
    visible = ",".join(map(method_label, choices))
    parser.add_argument("--mode", choices=choices, metavar=f"{{{visible}}}",
                        type=lambda value: "fused" if value == INQUANT_DCU else value, **kwargs)


def parse_borrow_pairs(value):
    return value if value == "adaptive" else int(value)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--platform", choices=("dcu",), default="dcu")
    add_mode_argument(parser, ("bf16", "uniform", "uniform-fused", "reference", "fused"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--diagnostic-only", action="store_true",
                        help="Record uniform ablation misses without treating this run as an acceptance test")
    parser.add_argument("--prompt-lengths", nargs="+", type=int, default=[255, 4095, 32703])
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--max-model-len", type=int,
                        help="Use a shared engine context limit across different fixed-output arms")
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--warmups-per-length", type=int,
                        help="Run and report this many full warmup requests at each measured length")
    parser.add_argument("--profile-trace", type=Path,
                        help="Capture one warmed request in the Worker to a .json.gz trace")
    parser.add_argument("--measure-memory-peaks", action="store_true",
                        help="Record Worker allocator peaks for each measured request")
    parser.add_argument("--block-size", choices=[64, 128, 256], type=int, default=64)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--kv-cache-memory-bytes", type=int)
    parser.add_argument("--native-backend", help="Override the platform's native BF16 backend")
    parser.add_argument("--donor", choices=["torch", "triton"], default="torch")
    parser.add_argument("--donor-policy", choices=["min_error", "neighbors"], default="min_error")
    parser.add_argument("--borrow-pairs", choices=[8, 16, "adaptive"], type=parse_borrow_pairs, default=16)
    parser.add_argument("--share-adaptive-k", action="store_true",
                        help="Share K statistics and ordinary 4-bit codes between the adaptive candidates")
    parser.add_argument("--check-k-by-layer", action="store_true",
                        help="Validate the K for all pages to be sealed once per prefill layer")
    parser.add_argument("--adaptive-k-writer", choices=("torch", "triton"), default="torch",
                        help="Assemble the selected adaptive K fields into a staged page")
    parser.add_argument("--value-backend", choices=["torch", "triton"], default="torch")
    parser.add_argument("--value-group-size", type=int, choices=(32, 64), default=64)
    parser.add_argument("--direct-write", action="store_true")
    parser.add_argument("--seal-batch-pages", type=int, help="Override full-page batching during InQuant prefill")
    parser.add_argument("--tile", choices=[16, 32, 64], type=int, default=32)
    parser.add_argument("--keys", type=int, nargs="+", default=[87264, 31957, 64083])
    args = parser.parse_args(argv)
    if args.diagnostic_only and args.mode not in UNIFORM_MODES:
        parser.error("--diagnostic-only is limited to uniform ablations")
    if not args.model.is_dir() or not (args.model / "config.json").is_file():
        parser.error("Supply the local Qwen checkpoint directory")
    if args.decode_tokens < 2 or args.repetitions < 1 or min(args.prompt_lengths) < 128:
        parser.error("Use prompts >=128 tokens, >=2 output tokens and >=1 repetition")
    if len(set(args.prompt_lengths)) != len(args.prompt_lengths):
        parser.error("Prompt lengths must be distinct to identify trials")
    if args.max_model_len is not None and args.max_model_len < max(args.prompt_lengths) + args.decode_tokens:
        parser.error("The engine context limit must fit the longest prompt and its complete output")
    if args.tensor_parallel_size < 1:
        parser.error("Tensor parallel size must be positive")
    if args.warmups_per_length is not None and args.warmups_per_length < 1:
        parser.error("Use at least one warmup per length")
    if args.profile_trace is not None and (not args.warmups_per_length
                                          or len(args.prompt_lengths) != 1
                                          or args.repetitions < 2
                                          or not args.profile_trace.name.endswith(".json.gz")):
        parser.error("Profiling needs one length, explicit warmups, two or more clean requests, "
                     "and a .json.gz trace path")
    if args.direct_write and (args.mode == "bf16" or args.mode in UNIFORM_MODES):
        parser.error("Direct writes currently require mixed K4")
    if args.borrow_pairs == "adaptive" and (args.mode not in ("reference", "fused")
                                            or args.donor_policy != "min_error" or args.direct_write):
        parser.error(f"Adaptive borrow pairs require reference/{INQUANT_DCU}, min_error and staged writes")
    if args.value_backend == "triton" and not (args.direct_write or args.borrow_pairs == "adaptive"):
        parser.error("Triton V2 packing requires --direct-write or --borrow-pairs adaptive")
    if args.share_adaptive_k and args.borrow_pairs != "adaptive":
        parser.error("--share-adaptive-k requires --borrow-pairs adaptive")
    if args.check_k_by_layer and args.borrow_pairs != "adaptive":
        parser.error("--check-k-by-layer requires --borrow-pairs adaptive")
    if args.adaptive_k_writer != "torch" and args.borrow_pairs != "adaptive":
        parser.error("--adaptive-k-writer triton requires --borrow-pairs adaptive")
    if args.seal_batch_pages is not None and (args.seal_batch_pages < 1 or args.mode == "bf16"):
        parser.error("A seal batch must be a positive page count on an InQuant path")
    return args


def make_prompt(tokenizer, length, key, *, non_thinking=False):
    instruction = "Find the hidden passcode.\n"
    question = "\nWhat is the hidden passcode? Answer with the number only."
    if non_thinking:
        # Qwen3 由权重自带的模板关闭思考，填充 token 仍放在用户消息内。
        slot = "INQUANT_PASSKEY_SLOT"
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": instruction + slot + question}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        prefix, found, suffix = rendered.partition(slot)
        if not found or slot in suffix:
            raise ValueError("Expected exactly one passkey insertion point in the chat template")
    else:
        prefix = "<|im_start|>user\n" + instruction
        suffix = question + "<|im_end|>\n<|im_start|>assistant\n"
    start = tokenizer.encode(prefix, add_special_tokens=False)
    marker = tokenizer.encode(f"\nThe hidden passcode is {key}.\n", add_special_tokens=False)
    suffix = tokenizer.encode(suffix, add_special_tokens=False)
    filler = tokenizer.encode(" The lantern is blue. A tree grows near the stream.\n", add_special_tokens=False)
    remaining = length - len(start) - len(marker) - len(suffix)
    padding = (filler * math.ceil(remaining / len(filler)))[:remaining]
    offset = remaining // 3
    return start + padding[:offset] + marker + padding[offset:] + suffix


def effective_bytes(report, mode, tokens):
    # 有效 KV 只计活动 token 的 payload、元数据和 BF16 数据。活动页容量与预留池独立记录。
    payload = metadata = exact = active = 0
    block = report["block_size"]
    for row in report["layers"]:
        active += math.ceil(tokens / block) * row["page_bytes"]
        if mode == "bf16":
            exact += tokens * row["page_bytes"] // block
        else:
            sealed, tail = divmod(tokens, block)
            payload += sealed * row["page_payload_bytes"]
            metadata += sealed * row["page_metadata_bytes"]
            exact_tokens = tail + (min(tokens, 4) if sealed else 0)
            exact += row["exact_bf16_reserved_bytes"] * exact_tokens // (block + 4)
    return dict(compressed_payload_bytes=payload, compressed_metadata_bytes=metadata,
                exact_bf16_live_bytes=exact, effective_kv_bytes=payload + metadata + exact,
                active_page_capacity_bytes=active)


def validate_worker_mode(report, mode, *, check_execution=True, allow_legacy=False):
    """Check one rank's actual layer dispatch and shared decode workspace."""
    if mode not in ("bf16", "reference", "fused", *UNIFORM_MODES):
        raise RuntimeError(f"Unsupported Worker mode: {mode}")
    layers = report.get("layers") if isinstance(report, dict) else None
    if not isinstance(layers, list) or not layers or any(not isinstance(row, dict) for row in layers):
        raise RuntimeError("Missing Worker layer reports")
    fused = mode in FUSED_MODES
    workspace = report.get("decode_workspace_bytes")
    if type(workspace) is not int or workspace < 0:
        raise RuntimeError("Invalid Worker decode workspace size")
    if not fused and workspace:
        raise RuntimeError(f"Unexpected fused decode workspace in {mode} mode")
    if fused and check_execution and not workspace:
        raise RuntimeError("No fused decode workspace was used")

    # Earlier reports have no decode_mode on any layer. Partial evidence is invalid.
    legacy = allow_legacy and all("decode_mode" not in row for row in layers)
    expected = "fused" if fused else "reference"
    policies = ("uniform",) if mode in UNIFORM_MODES else ("min_error", "neighbors")
    for row in layers:
        if mode == "bf16":
            if (row.get("dtype") != "torch.bfloat16" or not row.get("backend")
                    or row["backend"] == "CUSTOM" or "decode_mode" in row):
                raise RuntimeError(f"Missing native BF16 allocation: {row}")
        elif (row.get("backend") != "CUSTOM" or row.get("dtype") != "torch.uint8"
              or row.get("donor_policy") not in policies
              or (not legacy and row.get("decode_mode") != expected)):
            raise RuntimeError(f"Worker did not apply the requested decode mode {mode}: {row}")


def validate_dispatch(layer, args):
    if (type(layer.get("tile")) is not int or layer["tile"] != getattr(args, "tile", 32)
            or layer.get("donor_backend") != getattr(args, "donor", "torch")
            or layer.get("direct_write") is not getattr(args, "direct_write", False)):
        raise RuntimeError(f"Worker tile, donor backend or direct write differs at {layer['name']}")


def validate(report, args, *, check_execution=True, kv_heads=4, allow_legacy=False):
    if not report["model_runner_v2"] or not report["layers"]:
        raise RuntimeError(f"Missing Model Runner V2 allocations: {report['runner']}")
    if not report["worker"].startswith("vllm_hcu."):
        raise RuntimeError(f"DCU validation must use the HCU Worker: {report['worker']}")
    validate_worker_mode(report, args.mode, check_execution=check_execution, allow_legacy=allow_legacy)
    if args.mode == "bf16":
        return
    from inquant.paged_kv.layout import PageLayout

    uniform = args.mode in UNIFORM_MODES
    value_group_size = getattr(args, "value_group_size", 64)
    page_bytes = PageLayout(args.block_size, kv_heads, value_group_size=value_group_size).page_bytes
    for row in report["layers"]:
        if not allow_legacy:
            validate_dispatch(row, args)
        if row["shape"][1:] != [1, 1, row["page_bytes"]] or row["page_bytes"] != page_bytes:
            raise RuntimeError(f"Missing packed allocation: {row}")
        elif check_execution and (row["prefill_calls"] == 0 or row["decode_calls"] == 0):
            raise RuntimeError(f"Missing packed execution: {row}")
        elif row.get("value_backend", "torch") != getattr(args, "value_backend", "torch"):
            raise RuntimeError(f"Worker did not apply the requested V2 backend: {row}")
        elif row.get("value_group_size", 64) != value_group_size:
            raise RuntimeError(f"Worker did not apply the requested V2 group size: {row}")
        elif (row["donor_policy"] != ("uniform" if uniform else getattr(args, "donor_policy", "min_error"))
              or row["borrow_pairs"] != (0 if uniform else getattr(args, "borrow_pairs", 16))
              or row.get("share_adaptive_k", False) != getattr(args, "share_adaptive_k", False)
              or row.get("check_k_by_layer", False) != getattr(args, "check_k_by_layer", False)
              or row.get("adaptive_k_writer", "torch") != getattr(args, "adaptive_k_writer", "torch")):
            raise RuntimeError(f"Worker did not apply the requested K codec: {row}")
        elif (getattr(args, "seal_batch_pages", None) is not None
              and row.get("seal_batch_pages") != args.seal_batch_pages):
            raise RuntimeError(f"Worker did not apply the requested prefill seal batch: {row}")
        elif check_execution and row["borrow_pairs"] == "adaptive":
            validate_adaptive_k(row, kv_heads)


def validate_adaptive_k(row, kv_heads):
    choice = row.get("adaptive_k")
    if choice is None:
        raise RuntimeError(f"No adaptive K decisions were recorded for {row['name']}")
    histogram = choice["pages_by_eight_heads"]
    page_heads = sum(histogram) * kv_heads
    heads8 = sum(heads * count for heads, count in enumerate(histogram))
    if (len(histogram) != kv_heads + 1 or min(histogram) < 0 or not page_heads
            or choice["page_heads"] != page_heads
            or choice["borrow_pair_counts"] != {"8": heads8, "16": page_heads - heads8}):
        raise RuntimeError(f"Inconsistent adaptive K page/head counts: {row}")
    mse = choice["mean_mse"]
    if (any(not math.isfinite(value) or value < 0 for value in mse.values())
            or any(mse["selected"] > mse[pairs] and not math.isclose(mse["selected"], mse[pairs], rel_tol=1e-5)
                   for pairs in ("8", "16"))):
        raise RuntimeError(f"Inconsistent adaptive K reconstruction errors: {row}")


def tensor_parallel_shape(model, size):
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    query_heads, kv_heads = config["num_attention_heads"], config["num_key_value_heads"]
    if query_heads % size or kv_heads % size:
        raise ValueError(f"Expected heads ({query_heads}, {kv_heads}) divisible across {size} ranks")
    head_dim = config.get("head_dim", config["hidden_size"] // query_heads)
    return kv_heads // size, head_dim, config["num_hidden_layers"]


def validate_rank_probes(probes, size):
    expected = size * (size + 1) // 2
    if (len(probes) != size or {row["rank"] for row in probes} != set(range(size))
            or {row["device_index"] for row in probes} != set(range(size))
            or any(row["world_size"] != size or row["reduced"] != expected for row in probes)):
        raise RuntimeError(f"Unexpected device placement or collective result: {probes}")


def check_pool(report, budget):
    # The backing storage can include padding to a 4 KiB boundary.
    pages, pool = report["pool_pages"], report["pool_reserved_bytes"]
    if type(pages) is not int or pages < 1 or type(pool) is not int:
        raise ValueError("Invalid KV pool dimensions")
    # A single legacy descriptor still identifies which views share one allocation.
    if "pool_storages" in report or len(report.get("pool_descriptors", [])) == 1:
        from inquant_vllm_v2.report import validate_pool_storage

        validate_pool_storage(report)
    if budget is not None and pool > budget:
        raise ValueError("KV pool exceeds its budget")
    if "pool_storages" not in report:
        # Older reports only record the combined extent.
        size = pages * sum(layer["page_bytes"] for layer in report["layers"])
        if pool not in (size, (size + 4095) // 4096 * 4096):
            raise ValueError("KV pool size differs from the allocated pages")
        return

    layers = {row["name"]: row for row in report["layers"]}
    descriptors = {frozenset(d["layers"]): d for d in report.get("pool_descriptors", [])}
    for store in report["pool_storages"]:
        rows = [layers[name] for name in store["layers"]]
        size = pages * sum(row["page_bytes"] for row in rows)
        if store["size_bytes"] in (size, (size + 4095) // 4096 * 4096):
            continue
        # A native allocation can contain padded layer slots. Require both the
        # descriptor and the actual view offsets to corroborate that footprint.
        desc = descriptors.get(frozenset(store["layers"]), {})
        stride = desc.get("layer_stride_bytes")
        offsets = sorted(row["storage_offset_bytes"] + row.get("storage_base_bytes", 0) for row in rows)
        if (len(rows) > 1 and all(row["dtype"] == "torch.bfloat16" for row in rows)
                and type(stride) is int and stride > 0 and stride % 4096 == 0
                and store["size_bytes"] == stride * len(rows) == desc["size_bytes"]
                and offsets == [i * stride for i in range(len(rows))]):
            continue
        raise ValueError("KV pool storage size differs from the allocated pages")


def validate_rank_caches(reports, args, shape, *, check_execution=True, allow_legacy=False):
    if len(reports) != args.tensor_parallel_size:
        raise RuntimeError(f"Expected {args.tensor_parallel_size} worker cache reports")
    kv_heads, head_dim, layers = shape
    if args.mode == "bf16":
        # 每 rank 的原生页包含本地 KV heads 的 K 和 V，每个 BF16 元素占 2 B。
        page_bytes = kv_heads * head_dim * args.block_size * 4
    else:
        from inquant.paged_kv.layout import PageLayout

        page_bytes = PageLayout(args.block_size, kv_heads, head_dim,
                                value_group_size=getattr(args, "value_group_size", 64)).page_bytes
    for report in reports:
        validate(report, args, check_execution=check_execution, kv_heads=kv_heads, allow_legacy=allow_legacy)
        if (len(report["layers"]) != layers
                or any(row["page_bytes"] != page_bytes for row in report["layers"])):
            raise RuntimeError(f"Unexpected layer count or per-rank KV page size in {report['runner']}")
        check_pool(report, getattr(args, "kv_cache_memory_bytes", None))
        if "pool_storages" not in report and len(report.get("pool_descriptors", [])) != 1:
            raise ValueError("Missing physical KV storage assignments")


def start_counters(reports, mode):
    """Copy the live counters before any requests, including warmups."""
    if mode not in ("fused", "reference", *UNIFORM_MODES):
        return []
    return _layer_counters(reports)


def _layer_counters(reports):
    starts = []
    for report in reports:
        rank = {}
        for layer in report["layers"]:
            name = layer["name"]
            if not isinstance(name, str) or not name or name in rank:
                raise ValueError("Invalid or duplicate Worker layer name")
            adaptive = layer.get("adaptive_k")
            rank[name] = [layer["prefill_calls"], layer["decode_calls"],
                          0 if adaptive is None else adaptive["page_heads"]]
        starts.append(rank)
    return starts


def validate_counter_deltas(starts, reports, *, prefill, decode, page_heads):
    """Each request prefills once. Its first generated token needs no decode call."""
    ends = _layer_counters(reports)
    if not isinstance(starts, list) or not ends or len(starts) != len(ends):
        raise ValueError("Missing initial Worker counters")
    for rank, (before, after) in enumerate(zip(starts, ends, strict=True)):
        if not isinstance(before, dict) or not after or before.keys() != after.keys():
            raise ValueError(f"Worker layer inventory changed on rank {rank}")
        for name, final in after.items():
            initial = before[name]
            if (not isinstance(initial, list) or len(initial) != 3
                    or any(type(n) is not int or n < 0 for n in initial + final)):
                raise ValueError(f"Invalid Worker counters at rank {rank}, layer {name}")
            delta = tuple(b - a for a, b in zip(initial, final, strict=True))
            if delta != (prefill, decode, page_heads):
                raise ValueError(f"Worker counter deltas at rank {rank}, layer {name}: "
                                 f"got {delta}, expected {(prefill, decode, page_heads)}")


def validate_execution(starts, reports, requests, args, kv_heads):
    if args.mode not in ("fused", "reference", *UNIFORM_MODES):
        return
    decodes = sum(row["output_tokens"] - 1 for row in requests)
    lengths = [row["prompt_tokens"] + row["output_tokens"] - 1 for row in requests]
    pages = sum(n // args.block_size for n in lengths)
    adaptive = getattr(args, "borrow_pairs", 16) == "adaptive"
    if adaptive and kv_heads < 1:
        raise ValueError("Missing per-rank head count for adaptive K")
    validate_counter_deltas(starts, reports, prefill=len(requests), decode=decodes,
                            page_heads=pages * kv_heads if adaptive else 0)
    longest = max(lengths)
    for report in reports:
        usable = (report["pool_pages"] - 1) * args.block_size
        for layer in report["layers"]:
            validate_dispatch(layer, args)
            peak = layer.get("peak_tokens")
            if type(peak) is not int or not longest <= peak <= usable:
                raise ValueError(f"Worker peak cache length differs at {layer['name']}")
            if (layer["active_tokens"] != lengths[-1]
                    or layer["sealed_pages"] != lengths[-1] // args.block_size):
                raise ValueError(f"Worker final cache length differs at {layer['name']}")
            if adaptive and pages:
                validate_adaptive_k(layer, kv_heads)


def create_async_engine(engine_args):
    """Give the offline worker time to exit and keep AsyncLLM.__del__ idempotent."""
    from vllm.v1.engine.async_llm import AsyncLLM

    class OfflineAsyncLLM(AsyncLLM):
        _inquant_shutdown_complete = False

        def shutdown(self, timeout=None):
            # The pinned AsyncLLM calls self.shutdown() again during finalization,
            # potentially after Python has cleared module globals.
            if self._inquant_shutdown_complete:
                return
            # EngineCore can still be exiting after 15s on HCU, even once
            # Python finalizers have run. Bound the wait for this offline
            # worker separately from request draining and keep explicit limits.
            grace = 60.0 if timeout is None else timeout
            try:
                print(f"INQUANT_SHUTDOWN_BEGIN timeout={grace}", file=sys.stderr, flush=True)
            finally:
                # A closed log pipe must never keep the worker alive.
                super().shutdown(timeout=grace)
                self._inquant_shutdown_complete = True
            print("INQUANT_SHUTDOWN_END", file=sys.stderr, flush=True)

    return OfflineAsyncLLM.from_engine_args(engine_args)


def shutdown_issues(log, *, result_sha256=None):
    """Inspect the complete child log, including events after result serialization."""
    markers = []
    results = []
    problems = set()
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if line.startswith("INQUANT_SHUTDOWN_BEGIN "):
                markers.append("begin")
            elif "[shutdown] MPClient: complete" in line:
                markers.append("client_complete")
            elif line.strip() == "INQUANT_SHUTDOWN_END":
                markers.append("end")
            elif line.startswith("INQUANT_RESULT_SHA256 "):
                results.append(line.split(" ", 1)[1].strip())
                if markers != ["begin", "client_complete", "end"]:
                    problems.add("result_before_shutdown")
            if "[shutdown]" in line and ("force killing remaining process" in line or "SIGKILL" in line):
                problems.add("forced_worker_exit")
            if "Exception ignored in:" in line and "AsyncLLM.__del__" in line:
                problems.add("async_llm_finalizer")
    if markers != ["begin", "client_complete", "end"]:
        problems.add("incomplete_or_repeated_shutdown")
    if result_sha256 is not None and results != [result_sha256]:
        problems.add("missing_or_mismatched_result")
    return sorted(problems)


def create_engine(args, max_len, *, tensor_parallel_size=1, worker_extension=None):
    from vllm.engine.arg_utils import AsyncEngineArgs

    atn = {"backend": "CUSTOM"} if args.mode != "bf16" else {}
    if args.mode == "bf16" and args.native_backend:
        atn["backend"] = args.native_backend
    profile_trace = getattr(args, "profile_trace", None)
    if worker_extension is None:
        worker_extension = ("dcu_profile_worker.ProfileReporter" if profile_trace is not None
                            else "inquant_vllm_v2.report.MemoryReporter")
    engine_args = AsyncEngineArgs(
        model=str(args.model), dtype="bfloat16", tensor_parallel_size=tensor_parallel_size,
        enforce_eager=True, max_num_seqs=1, max_model_len=max_len,
        max_num_batched_tokens=max_len, block_size=args.block_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        kv_cache_memory_bytes=args.kv_cache_memory_bytes,
        enable_prefix_caching=False, enable_chunked_prefill=False, async_scheduling=False,
        worker_extension_cls=worker_extension,
        attention_config=atn, disable_log_stats=True,
    )
    return create_async_engine(engine_args)


def runtime_versions():
    versions = {}
    for name in ("vllm", "vllm_hcu", "torch", "triton"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def benchmark_identity(model, identity=None):
    """Identify actual installed code when distinct builds share a version."""
    if identity is None:
        from transformers import AutoTokenizer
        identity = tokenizer_identity(model, AutoTokenizer.from_pretrained(model, local_files_only=True))
    paths = {"run_validation.py": Path(__file__), "config.json": model / "config.json"}
    manifest = model / "inquant_download_manifest.json"
    if manifest.is_file():
        paths[manifest.name] = manifest
    for package in ("inquant", "inquant_vllm_v2"):
        spec = importlib.util.find_spec(package)
        if not spec or not spec.origin:
            raise ImportError(f"Cannot identify installed {package}")
        root = Path(spec.origin).parent
        for source in root.rglob("*.py"):
            paths[f"{package}/{source.relative_to(root).as_posix()}"] = source
    digests = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    digests["tokenizer"] = identity
    return hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()


def allocator_peak(before, after):
    return {
        "before": before, "after": after,
        "peak_extra_allocated_bytes": after["peak_allocated_bytes"] - before["allocated_bytes"],
        "peak_extra_reserved_bytes": after["peak_reserved_bytes"] - before["reserved_bytes"],
    }


async def collect_final(engine, ids, params, trial):
    """Require one FINAL_ONLY response for the exact prompt submitted by this caller."""
    snapshot = tuple(ids)
    inputs = {"prompt_token_ids": list(snapshot)}

    def check_prompt(tokens):
        if (not isinstance(tokens, (list, tuple)) or tuple(tokens) != snapshot
                or any(type(token) is not int for token in tokens)):
            raise RuntimeError(f"Prompt changed or missing for {trial}")

    final = None
    async for update in engine.generate(inputs, params, trial):
        if final is not None or getattr(update, "finished", None) is not True:
            raise RuntimeError(f"Expected one final response for {trial}")
        if getattr(update, "request_id", None) != trial:
            raise RuntimeError(f"Unexpected response ID for {trial}")
        check_prompt(getattr(update, "prompt_token_ids", None))
        outputs = getattr(update, "outputs", None)
        if not isinstance(outputs, (list, tuple)) or len(outputs) != 1:
            raise RuntimeError(f"Expected one output sequence for {trial}")
        index = getattr(outputs[0], "index", None)
        if type(index) is not int or index != 0:
            raise RuntimeError(f"Unexpected output index for {trial}")
        final = update
    if final is None:
        raise RuntimeError(f"Missing response for {trial}")
    check_prompt(inputs.get("prompt_token_ids"))
    return final


async def collect_stream(engine, ids, params, trial, *, record_stream):
    """Collect a single-sequence DELTA stream for one fixed-length request."""
    # Keep the original prompt private so an adapter cannot change the expected input.
    inputs = {"prompt_token_ids": ids.copy()}
    expected = params.max_tokens

    def check_prompt(tokens):
        if isinstance(tokens, tuple):
            tokens = list(tokens)
        if not isinstance(tokens, list) or tokens != ids:
            raise RuntimeError(f"Prompt changed or missing for {trial}")

    generated, updates = [], []
    first = last = echo = None
    finished = False
    if record_stream:
        print(f"REQUEST_BEGIN {trial}", flush=True)
    start = perf_counter()
    async for update in engine.generate(inputs, params, trial):
        if finished or getattr(update, "request_id", None) != trial:
            raise RuntimeError(f"Unexpected or trailing response for {trial}")
        outputs = getattr(update, "outputs", None)
        if not isinstance(outputs, (list, tuple)) or len(outputs) != 1:
            raise RuntimeError(f"Expected one output sequence for {trial}")
        output, = outputs
        index = getattr(output, "index", None)
        if type(index) is not int or index != 0:
            raise RuntimeError(f"Unexpected output index for {trial}")
        token_ids = output.token_ids
        if token_ids:
            last = perf_counter()
            if first is None:
                first = last
            if record_stream:
                # 记录每次实际交付的时间和 token 数，避免把合并交付当成逐 token 计时。
                updates.append(dict(elapsed_s=last - start, token_count=len(token_ids)))
            generated.extend(token_ids)

        # vLLM reuses the prompt list. Check it at the boundaries of each run
        # of identical references, without scanning a 32K prompt per token.
        returned = getattr(update, "prompt_token_ids", None)
        if echo is None or returned is not echo:
            if echo is not None:
                check_prompt(echo)
            check_prompt(returned)
            echo = returned
        finished = getattr(update, "finished", None)
        reason = getattr(output, "finish_reason", None)
        if not ((finished is False and reason is None) or (finished is True and reason == "length")):
            raise RuntimeError(f"Invalid completion state for {trial}")
    if record_stream:
        print(f"REQUEST_END {trial}", flush=True)
    count = len(generated)
    if count != expected or first is None or not finished:
        raise RuntimeError(f"Unexpected output length or unfinished stream for {trial}")
    check_prompt(inputs.get("prompt_token_ids"))
    check_prompt(echo)
    elapsed = last - start
    result = {
        "output_tokens": count, "output_token_ids": generated,
        "ttft_s": first - start, "mean_decode_s": (last - first) / (count - 1),
        "e2e_s": elapsed, "finish_reason": reason, "output_tokens_per_s": count / elapsed,
    }
    if record_stream:
        result["stream_updates"] = updates
    return result


async def benchmark(args):
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    audit_pages = os.getenv("INQUANT_V2_AUDIT_PAGES") == "1"
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    identity = tokenizer_identity(args.model, tokenizer)
    build_sha256 = benchmark_identity(args.model, identity)
    vocabulary = token_vocabulary(tokenizer)
    model_config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    stops = passkey_stops(tokenizer, model_config)
    non_thinking = model_config.get("model_type") == "qwen3"
    max_len = getattr(args, "max_model_len", None) or max(args.prompt_lengths) + args.decode_tokens
    tp = getattr(args, "tensor_parallel_size", 1)
    shape = tensor_parallel_shape(args.model, tp)
    profile_trace = getattr(args, "profile_trace", None)
    extension = "check_tensor_parallel.TensorParallelReporter" if tp > 1 and profile_trace is None else None
    results = []
    warmups = []
    profile_request = None
    profile_traces = None
    record_stream = args.warmups_per_length is not None

    async def request(length, key, trial, *, measure_memory=False):
        ids = make_prompt(tokenizer, length, key, non_thinking=non_thinking)
        if len(ids) != length:
            raise RuntimeError("Could not build the requested prompt length")
        params = SamplingParams(
            temperature=0, max_tokens=args.decode_tokens, ignore_eos=True,
            output_kind=RequestOutputKind.DELTA,
        )
        before = None
        if measure_memory:
            before = await engine.collective_rpc("inquant_v2_memory_snapshot", args=(True,))
        stream = await collect_stream(engine, ids, params, trial, record_stream=record_stream)
        generated = stream["output_token_ids"]
        verdict = passkey_result(tokenizer, generated, stops, key, vocabulary=vocabulary)
        text = tokenizer.decode(generated, skip_special_tokens=True)
        result = {
            "trial": trial, "prompt_tokens": length,
            "prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            **stream, "text": text, "passkey": key, **verdict,
        }
        if before is not None:
            after = await engine.collective_rpc("inquant_v2_memory_snapshot")
            if len(before) != tp or len(after) != tp:
                raise RuntimeError(f"Expected {tp} worker allocator snapshots")
            peaks = [allocator_peak(start, end) for start, end in zip(before, after)]
            if tp > 1:
                result["allocator_memory_by_rank"] = peaks
            else:
                result["allocator_memory"] = peaks[0]
        return result

    engine = create_engine(args, max_len, tensor_parallel_size=tp, worker_extension=extension)
    try:
        # Validate the live Worker and check the layer views before measuring requests.
        if tp > 1:
            ranks = await engine.collective_rpc("inquant_tp_rank_probe")
            validate_rank_probes(ranks, tp)
        reports = await engine.collective_rpc("inquant_v2_report")
        # 单卡也按模型的真实 KV head 数和层数检查分配。
        validate_rank_caches(reports, args, shape, check_execution=False)
        execution_start = start_counters(reports, args.mode)
        if not record_stream:
            warmups.append(await request(min(args.prompt_lengths), args.keys[0], "warmup"))
        for length in args.prompt_lengths:
            if record_stream:
                # 同长度的完整请求覆盖实际解码形状，预热数据另存以便区分首轮与稳态。
                for index in range(args.warmups_per_length):
                    warmups.append(await request(length, args.keys[index % len(args.keys)],
                                                 f"warmup-{length}-{index}"))
            for index in range(args.repetitions):
                if profile_trace is not None and index == args.repetitions // 2:
                    # 在实际执行模型的 Worker 开关采样。采样请求独立保存，前后保留干净对照。
                    await engine.collective_rpc("inquant_profile_start", args=(args.mode,))
                    try:
                        profile_request = await request(length, args.keys[0], f"profile-{length}")
                    finally:
                        profile_traces = await engine.collective_rpc("inquant_profile_stop",
                                                                     args=(str(profile_trace.resolve()),))
                results.append(await request(length, args.keys[index % len(args.keys)], f"{length}-{index}",
                                             measure_memory=getattr(args, "measure_memory_peaks", False)))
        reports = await engine.collective_rpc("inquant_v2_report")
        validate_rank_caches(reports, args, shape)
        extra = [profile_request] if profile_request is not None else []
        validate_execution(execution_start, reports, warmups + extra + results, args, shape[0])
        if tp == 1:
            report, = reports
        for row in results:
            tokens = row["prompt_tokens"] + row["output_tokens"] - 1
            if tp > 1:
                # 各 rank 的页与工作区独立。总量来自各卡快照之和，同时保留逐卡数字供审计。
                by_rank = [effective_bytes(cache, args.mode, tokens) for cache in reports]
                row["memory_by_rank"] = by_rank
                row["memory"] = {key: sum(values[key] for values in by_rank) for key in by_rank[0]}
            else:
                row["memory"] = effective_bytes(report, args.mode, tokens)
    finally:
        engine.shutdown()
    result = dict(config={**vars(args), "audit_pages": audit_pages}, versions=runtime_versions(),
                  passkey_protocol=PASSKEY_PROTOCOL, passkey_stop_token_ids=stops, tokenizer_identity=identity,
                  requests=results, max_model_len=max_len, execution_start=execution_start,
                  build_sha256=build_sha256, warmup_requests=warmups,
                  fixed_output_length=True, ignore_eos=True,
                  timing_scope={"start": "submit_to_engine", "end": "last_delivered_token",
                                "includes": ["scheduler", "prefill", "decode"],
                                "excludes": ["tokenization", "engine_initialization", "warmup", "profile_request",
                                             "allocator_snapshot_rpc"], "max_active_requests": 1})
    if tp > 1:
        result.update(ranks=ranks, kv_heads_per_rank=shape[0], cache_by_rank=reports)
    else:
        result["cache"] = report
    if profile_request is not None:
        result["profile_request"] = profile_request
        if tp > 1:
            if len(profile_traces) != tp or {row["rank"] for row in profile_traces} != set(range(tp)):
                raise RuntimeError(f"Expected {tp} distinct rank traces")
            result["profile_traces"] = profile_traces
    return result


def configure_runtime(selection):
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ["INQUANT_VLLM"] = "0"
    # 性能对照可令均匀 K4/V2 和借槽路径都直接读取相同格式的压缩页。
    os.environ["INQUANT_V2_MODE"] = "fused" if selection.mode in FUSED_MODES else "reference"
    os.environ["INQUANT_V2_UNIFORM"] = "1" if selection.mode in UNIFORM_MODES else "0"
    os.environ["INQUANT_V2_DONOR"] = selection.donor
    os.environ["INQUANT_V2_DONOR_POLICY"] = getattr(selection, "donor_policy", "min_error")
    os.environ["INQUANT_V2_BORROW_PAIRS"] = str(getattr(selection, "borrow_pairs", 16))
    os.environ["INQUANT_V2_SHARE_ADAPTIVE_K"] = "1" if getattr(selection, "share_adaptive_k", False) else "0"
    os.environ["INQUANT_V2_CHECK_K_BY_LAYER"] = "1" if getattr(selection, "check_k_by_layer", False) else "0"
    os.environ["INQUANT_V2_ADAPTIVE_K_WRITER"] = getattr(selection, "adaptive_k_writer", "torch")
    os.environ["INQUANT_V2_VALUE_BACKEND"] = getattr(selection, "value_backend", "torch")
    os.environ["INQUANT_V2_VALUE_GROUP_SIZE"] = str(getattr(selection, "value_group_size", 64))
    os.environ["INQUANT_V2_DIRECT_WRITE"] = "1" if selection.direct_write else "0"
    if selection.seal_batch_pages is not None:
        os.environ["INQUANT_V2_SEAL_BATCH_PAGES"] = str(selection.seal_batch_pages)
    else:
        os.environ.pop("INQUANT_V2_SEAL_BATCH_PAGES", None)
    os.environ["INQUANT_V2_TILE"] = str(selection.tile)


def write_result(output, result):
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".partial")
    data = (json.dumps(result, indent=2, default=str) + "\n").encode("utf-8")
    temp.write_bytes(data)
    temp.replace(output)
    return hashlib.sha256(data).hexdigest()


def finish_validation(output, result):
    """Persist failed runs too. A completed generation is not a retrieval verdict."""
    digest = write_result(output, result)
    print(f"INQUANT_RESULT_SHA256 {digest}", file=sys.stderr, flush=True)
    rows = result["requests"]
    if not rows:
        raise SystemExit("Missing passkey requests")
    checked = rows + result["warmup_requests"]
    if "profile_request" in result:
        checked.append(result["profile_request"])
    misses = [r["trial"] for r in checked if r.get("correct") is not True]
    if misses:
        message = f"Failed passkey retrieval in {output}: {', '.join(misses)}"
        config = result["config"]
        if config.get("diagnostic_only") is not True or config["mode"] not in UNIFORM_MODES:
            raise SystemExit(message)
        print(f"Diagnostic only. {message}", file=sys.stderr)


if __name__ == "__main__":
    selection = arguments()
    configure_runtime(selection)
    finish_validation(selection.output, asyncio.run(benchmark(selection)))
