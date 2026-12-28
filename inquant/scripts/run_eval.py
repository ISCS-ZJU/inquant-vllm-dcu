#!/usr/bin/env python3
"""Measure the SnapKV baseline for the DCU cache comparison."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inquant.evaluation import fingerprint, read_jsonl
from inquant.benchmarks import (generation_budget, grading_protocol, score_row,
                                tokenizer_fingerprint, validate_resume_row)

SNAPKV_WINDOW = 64


def cache_bytes(cache):
    if hasattr(cache, "nbytes"):
        return cache.nbytes
    # Count allocations, not just a potentially small view of a retained allocation.
    storages = {}
    for tensor in cache.key_cache + cache.value_cache:
        if hasattr(tensor, "untyped_storage"):
            storage = tensor.untyped_storage()
            storages[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
    return sum(storages.values())


def snapkv_cache_stats(cache, allocated_bytes):
    layers = []
    for index, (key, value) in enumerate(zip(cache.key_cache, cache.value_cache, strict=True)):
        if key.shape != value.shape or key.ndim != 4 or key.device != value.device:
            raise ValueError(f"Unexpected SnapKV cache layout at layer {index}")
        layers.append({
            "layer": index, "device": str(key.device), "key_dtype": str(key.dtype), "value_dtype": str(value.dtype),
            "shape": list(key.shape), "retained_tokens": key.shape[-2],
            "effective_kv_bytes": key.numel() * key.element_size() + value.numel() * value.element_size(),
        })
    if not layers:
        raise ValueError("SnapKV did not return any cache layers")
    return {"layers": layers, "effective_kv_bytes": sum(row["effective_kv_bytes"] for row in layers),
            "allocated_kv_storage_bytes": allocated_bytes}


def software_versions():
    result = {}
    for name in ("torch", "transformers", "kvpress", "math-verify"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def snapkv_skip_reason(input_length, window_size, compression_ratio):
    """The requested budget must retain the entire observation window.

    KVpress 0.2 uses top-k over tied maximum scores for that window. With a
    smaller budget it arbitrarily drops recent tokens, including the chat
    suffix. Keep short prompts intact rather than violating SnapKV's window.
    """
    if input_length <= window_size:
        return "prompt_not_longer_than_observation_window"
    if int(input_length * (1 - compression_ratio)) <= window_size:
        return "retained_budget_not_larger_than_observation_window"
    return None


def validate_measurement(record, config):
    """Check the generated sequence and both cache snapshots before counting a request."""
    repeat = record.get("repeat")
    if type(repeat) is not int or not 0 <= repeat < config["repeats"]:
        raise ValueError("Invalid SnapKV repeat index")
    n, budget = record.get("generated_tokens"), record.get("max_new_tokens")
    ids = record.get("generated_token_ids")
    arch = record.get("model_architecture")
    fields = ("vocab_size", "head_dim", "num_hidden_layers", "num_key_value_heads")
    if not isinstance(arch, dict) or any(type(arch.get(k)) is not int or arch[k] <= 0 for k in fields):
        raise ValueError("Invalid SnapKV model geometry")
    if (type(n) is not int or type(budget) is not int or not 1 <= n <= budget <= config["max_new_tokens"]
            or not isinstance(ids, list) or len(ids) != n
            or any(type(i) is not int or not 0 <= i < arch["vocab_size"] for i in ids)):
        raise ValueError("Invalid SnapKV generated tokens")
    fixed, reason = config["fixed_output_length"], record.get("finish_reason")
    if fixed:
        valid_stop = n == budget and reason == "fixed_length"
    else:
        valid_stop = reason == "eos" or (reason == "length" and n == budget)
    if record.get("fixed_output_length") is not fixed or not valid_stop:
        raise ValueError("SnapKV output length does not match the stopping rule")
    length = record.get("input_tokens")
    if type(length) is not int or length < 1:
        raise ValueError("Invalid SnapKV input length")
    ratio = config["compression_ratio"]
    skip = snapkv_skip_reason(length, SNAPKV_WINDOW, ratio)
    if (record.get("press_skipped_short_prompt") is not (skip is not None)
            or record.get("press_skip_reason") != skip):
        raise ValueError("SnapKV compression status does not match the prompt budget")
    retained = length if skip else int(length * (1 - ratio))
    heads, width = arch["num_key_value_heads"], arch["head_dim"]
    placements = []
    for stage, tokens in (("prefill", retained), ("final", retained + n - 1)):
        stats = record.get(f"{stage}_cache_stats")
        layers = stats.get("layers") if isinstance(stats, dict) else None
        if not isinstance(layers, list) or len(layers) != arch["num_hidden_layers"]:
            raise ValueError(f"Missing SnapKV {stage} layers")
        layer_bytes = tokens * heads * width * 2 * 2  # K and V, two bytes per BF16 element
        devices = []
        for i, layer in enumerate(layers):
            if (not isinstance(layer, dict)
                    or any(type(layer.get(k)) is not int for k in ("layer", "retained_tokens", "effective_kv_bytes"))
                    or layer["layer"] != i
                    or layer.get("shape") != [1, heads, tokens, width]
                    or any(type(d) is not int for d in layer["shape"])
                    or layer.get("key_dtype") != "torch.bfloat16" or layer.get("value_dtype") != "torch.bfloat16"
                    or layer.get("retained_tokens") != tokens or layer.get("effective_kv_bytes") != layer_bytes
                    or layer.get("device") not in record["kv_devices"]):
                raise ValueError(f"Invalid SnapKV {stage} cache at layer {i}")
            devices.append(layer["device"])
        if set(devices) != set(record["kv_devices"]) or (placements and devices != placements):
            raise ValueError(f"Inconsistent SnapKV {stage} layer placement")
        placements = devices
        effective = len(layers) * layer_bytes
        allocated = stats.get("allocated_kv_storage_bytes")
        if (type(stats.get("effective_kv_bytes")) is not int or stats["effective_kv_bytes"] != effective
                or type(allocated) is not int or type(record.get(f"{stage}_kv_bytes")) is not int
                or allocated < effective or record.get(f"{stage}_kv_bytes") != allocated):
            raise ValueError(f"Inconsistent SnapKV {stage} byte counts")
    if (type(record.get("kv_cache_bytes")) is not int
            or record["kv_cache_bytes"] != max(record["prefill_kv_bytes"], record["final_kv_bytes"])):
        raise ValueError("Inconsistent SnapKV cache storage")


def parse_workload():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/qwen2.5_7b.json")
    p.add_argument("--data", required=True)
    p.add_argument("--method", choices=("snapkv",), default="snapkv")
    p.add_argument("--output", required=True)
    p.add_argument("--model", help="Override model ID with a local checkpoint path")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--shard-snapkv", action="store_true", help="Place the SnapKV model across the visible GPUs")
    p.add_argument("--limit", type=int, help="Smoke test only; not valid for full accuracy acceptance")
    p.add_argument("--compression-ratio", type=float, help="KVpress fraction of tokens REMOVED")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true", help="Resume matching complete JSONL records without overwriting")
    p.add_argument("--min-free-gib", type=float, default=24, help="Fail early if the selected GPU lacks this much free memory")
    args = p.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.model:
        config["model"] = args.model
    if args.compression_ratio is not None:
        config["compression_ratio"] = args.compression_ratio
    if not config.get("model"):
        p.error("Pass --model /path/to/model for this preset")
    rows = read_jsonl(args.data)
    if args.limit is not None:
        if args.limit < 1:
            p.error("--limit must be positive")
        rows = rows[:args.limit]
    if not rows:
        p.error("Dataset is empty")
    if len({(row["dataset"], row["id"]) for row in rows}) != len(rows):
        p.error("Duplicate dataset IDs")
    if config["max_new_tokens"] < 1 or config["warmup_runs"] < 0 or config["repeats"] < 1:
        p.error("Invalid generation/repetition configuration")
    local_config = Path(config["model"]) / "config.json"
    context = None
    if local_config.is_file() and not config.get("rope_scaling"):
        context = json.loads(local_config.read_bytes()).get("max_position_embeddings")
    for row in rows:
        budget = generation_budget(row, config)
        if context and "input_ids" in row and len(row["input_ids"]) + budget > context:
            p.error("Input + output exceeds the local model context window")
    return args, config, rows


def write_results(args, config, rows, metadata, data_hash, check_implementation, generate):
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if args.resume and path.exists():
        allowed = {(row["dataset"], row["id"]): row for row in rows}
        for previous in read_jsonl(path):
            if previous.get("config") != config or previous.get("method") != args.method:
                raise ValueError("Resume file was generated with a different method/configuration")
            for key in ("model_revision", "model_repo", "model_architecture", "model_config_sha256",
                        "software", "device_name", "kv_devices", "device_map", "device_type",
                        "model", "backend", "dtype", "attention", "batch_size", "warmup_runs"):
                if previous.get(key) != metadata.get(key):
                    raise ValueError(f"Resume identity mismatch: {key}")
            pair = (previous["dataset"], previous["id"])
            if pair not in allowed:
                raise ValueError("Resume file contains samples outside this run")
            if check_implementation and previous.get('implementation_fingerprint') != metadata['implementation_fingerprint']:
                raise ValueError('Resume implementation fingerprint mismatch')
            row = allowed[pair]
            validate_resume_row(previous, row, data_hash, config)
            if (previous.get("answer") != row["answer"]
                    or ("input_ids" in row and previous.get("input_tokens") != len(row["input_ids"]))):
                raise ValueError("Resume input length or reference answer mismatch")
            validate_measurement(previous, config)
            key = (*pair, previous["repeat"])
            if key in completed:
                raise ValueError("Resume file has duplicate records")
            completed.add(key)
    if len(completed) == len(rows) * config["repeats"]:
        print("All requested records are already complete.", flush=True)
        return
    mode = "a" if args.resume and path.exists() else "x"
    with path.open(mode, encoding="utf-8") as target:
        for _ in range(config["warmup_runs"]):
            generate(rows[0])
        for repeat in range(config["repeats"]):
            for row in rows:
                if (row["dataset"], row["id"], repeat) in completed:
                    continue
                result = generate(row)
                result["repeat"] = repeat
                validate_measurement(result, config)
                target.write(json.dumps(result, ensure_ascii=False) + "\n")
                target.flush()
                print(json.dumps({k: result[k] for k in ("method", "dataset", "id", "repeat", "correct", "e2e_s", "kv_cache_bytes")}), flush=True)


def main():
    args, config, rows = parse_workload()
    if args.dry_run:
        print(json.dumps({"method": args.method, "config": config, "samples": len(rows),
                          "execution": "not_started", "output": args.output}, indent=2))
        return

    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache
    if not transformers.__version__.startswith("4.53."):
        raise RuntimeError("The DCU SnapKV comparison requires transformers 4.53.x")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: no GPU measurements will be produced")
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    devices = [device]
    if args.shard_snapkv:
        if device.type != "cuda" or torch.cuda.device_count() < 2:
            raise ValueError("Sharded SnapKV requires two or more visible GPUs")
        devices = [torch.device("cuda", index) for index in range(torch.cuda.device_count())]
    if device.type == "cuda":
        for target in devices:
            free_bytes, _ = torch.cuda.mem_get_info(target)
            if free_bytes < args.min_free_gib * 1024**3:
                raise RuntimeError(f"{target} has only {free_bytes / 1024**3:.2f} GiB free; wait for an available GPU")
    if config["dtype"] != "bfloat16":
        raise ValueError("This experiment protocol requires BF16 model weights and activations")
    if any(row["dataset"] in ("math500", "math_train") for row in rows):
        import math_verify  # Fail before loading the model if the official grader is unavailable.
    if version("kvpress") != "0.2.0":
        raise RuntimeError("The DCU SnapKV comparison requires kvpress==0.2.0")
    from kvpress import SnapKVPress

    press = SnapKVPress(compression_ratio=config["compression_ratio"], window_size=SNAPKV_WINDOW)
    torch.manual_seed(config["seed"])
    load_options = {"revision": config["revision"],
                    "local_files_only": config.get("local_files_only", False)}
    if load_options["local_files_only"] and not Path(config["model"]).is_dir():
        raise ValueError("This preset requires a complete local checkpoint; pass --model /path/to/model")
    tokenizer = AutoTokenizer.from_pretrained(config["model"], **load_options)
    prepared_tokenizer_hashes = {row["tokenizer_fingerprint"] for row in rows if "tokenizer_fingerprint" in row}
    if prepared_tokenizer_hashes and prepared_tokenizer_hashes != {tokenizer_fingerprint(tokenizer)}:
        raise ValueError("Prepared benchmark tokenizer does not match the loaded tokenizer")
    hf_config = AutoConfig.from_pretrained(config["model"], **load_options)
    pretokenized_qwen3 = hf_config.model_type == "qwen3" and all("input_ids" in row for row in rows)
    if (hf_config.model_type != "qwen2" and not pretokenized_qwen3) or getattr(hf_config, "num_experts", 0):
        raise ValueError("Expected dense Qwen2 or pre-tokenized dense Qwen3")
    if config.get("rope_scaling"):
        hf_config.rope_scaling = config["rope_scaling"]
        hf_config.max_position_embeddings = int(config["rope_scaling"]["original_max_position_embeddings"] * config["rope_scaling"]["factor"])
    placement = {"device_map": "balanced"} if args.shard_snapkv else {}
    model = AutoModelForCausalLM.from_pretrained(
        config["model"], **load_options, config=hf_config,
        torch_dtype=torch.bfloat16, attn_implementation=config["attention"], **placement,
    ).eval()
    if args.shard_snapkv:
        if {param.device for param in model.parameters()} != set(devices):
            raise RuntimeError("The sharded model must place its parameters on all selected GPUs")
        device = model.get_input_embeddings().weight.device
    else:
        model = model.to(device)
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    metadata = {
        "model": config["model"], "model_revision": getattr(hf_config, "_commit_hash", None) or config["revision"],
        "backend": "transformers-reference", "dtype": config["dtype"], "attention": config["attention"],
        "batch_size": 1, "max_new_tokens": config["max_new_tokens"], "rope_scaling": config.get("rope_scaling"),
        "device_type": device.type, "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "software": software_versions(), "grading": "explicit-boxed-gsm8k+math-verify-0.8.0",
        "method": args.method, "config": config, "warmup_runs": config["warmup_runs"],
        "fixed_output_length": config["fixed_output_length"],
        "production_backend": False,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "model_repo": config["model"],
        "kv_devices": [str(target) for target in devices],
        "model_architecture": {key: getattr(hf_config, key) for key in
                               ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "vocab_size")},
    }
    metadata["model_architecture"]["head_dim"] = (getattr(hf_config, "head_dim", None)
                                                  or hf_config.hidden_size // hf_config.num_attention_heads)
    config_path = Path(config["model"]) / "config.json"
    if config_path.is_file():
        metadata["model_config_sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    if args.shard_snapkv:
        metadata["device_map"] = model.hf_device_map
    if prepared_tokenizer_hashes:
        source_root = Path(__file__).resolve().parents[1]
        source_files = [Path(__file__).resolve(), *sorted((source_root / 'src/inquant').glob('*.py'))]
        metadata['implementation_fingerprint'] = fingerprint({
            str(path.relative_to(source_root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_files})
    data_hash = fingerprint(rows)
    download_manifest = Path(config["model"]) / "inquant_download_manifest.json"
    if download_manifest.exists():
        downloaded = json.loads(download_manifest.read_text(encoding="utf-8"))
        metadata["model_revision"] = downloaded["revision"]
        metadata["model_repo"] = downloaded["repo"]

    def synchronize():
        if device.type == "cuda":
            for target in devices:
                torch.cuda.synchronize(target)

    @torch.inference_mode()
    def generate(row):
        max_new_tokens = generation_budget(row, config)
        cache = DynamicCache()
        synchronize()
        if device.type == "cuda":
            for target in devices:
                torch.cuda.reset_peak_memory_stats(target)
        start = time.perf_counter()
        if "input_ids" in row:
            if row.get("tokenizer_model") != config["model"] and not Path(config["model"]).exists():
                raise ValueError("Pre-tokenized workload tokenizer does not match model")
            token_ids = row["input_ids"]
        else:
            prompt = row["question"] + "\nSolve step by step. Put your final answer in \\boxed{...}."
            messages = [{"role": "user", "content": prompt}]
            if hf_config.model_type == "qwen2":
                messages.insert(0, {"role": "system", "content": "You are a helpful assistant."})
            token_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        input_length = len(token_ids)
        if input_length + max_new_tokens > hf_config.max_position_embeddings:
            raise ValueError("Input + output exceeds the model context window; shorten the workload or use separately validated RoPE scaling")
        inputs = torch.tensor([token_ids], dtype=torch.long, device=device)
        # The official SnapKV window must be strictly shorter than q_len.
        # A skipped short prompt remains part of accuracy evaluation and is logged.
        skip_reason = snapkv_skip_reason(input_length, press.window_size, press.compression_ratio)
        short_snapkv = skip_reason is not None
        active_press = press if not short_snapkv else None
        with active_press(model) if active_press else contextlib.nullcontext():
            output = model(input_ids=inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
        token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
        generated = [int(token.item())]
        del output
        synchronize()
        ttft = time.perf_counter() - start
        prefill_bytes = cache_bytes(cache)
        prefill_stats = snapkv_cache_stats(cache, prefill_bytes)
        decode_start = time.perf_counter()
        observer_seconds = decode_start - start - ttft
        for step in range(1, max_new_tokens):
            if not config["fixed_output_length"] and generated[-1] in eos_ids:
                break
            # Absolute RoPE positions are independent of the number of tokens retained by a press.
            position = torch.tensor([input_length + step - 1], device=device)
            output = model(input_ids=token.to(device), past_key_values=cache, use_cache=True,
                           position_ids=position.unsqueeze(0), cache_position=position, logits_to_keep=1)
            token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            generated.append(int(token.item()))
            del output
        synchronize()
        prediction = tokenizer.decode(generated, skip_special_tokens=True)
        wall_seconds = time.perf_counter() - start
        elapsed = wall_seconds - observer_seconds
        final_bytes = cache_bytes(cache)
        final_stats = snapkv_cache_stats(cache, final_bytes)
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        finish_reason = ("fixed_length" if config["fixed_output_length"] else
                         "eos" if generated[-1] in eos_ids else "length")
        score = score_row(row, prediction, finish_reason=finish_reason)
        record = {**metadata, "max_new_tokens": max_new_tokens, "grading": grading_protocol(row), "dataset": row["dataset"], "id": row["id"], "status": "ok",
                  "dataset_split": row.get("split", "synthetic" if row["dataset"] in ("passkey", "passkey32k") else "test"),
                  "dataset_fingerprint": row.get("dataset_fingerprint") or data_hash,
                  "prompt_sha256": fingerprint(token_ids), "input_tokens": input_length,
                  "generated_tokens": len(generated), "generated_token_ids": generated,
                  "prediction": prediction, "answer": row["answer"],
                  "correct": score == 1.0, "score": score,
                  "task": row.get("task"), "context_budget": row.get("context_budget"),
                  "benchmark_source": row.get("benchmark_source"),
                  "finish_reason": finish_reason,
                  "e2e_s": elapsed, "ttft_s": ttft,
                  "excluded_observer_s": observer_seconds, "wall_with_observer_s": wall_seconds,
                  "tpot_s": (elapsed - ttft) / max(1, len(generated) - 1),
                  "output_tokens_per_s": len(generated) / elapsed,
                  "prefill_kv_bytes": prefill_bytes, "final_kv_bytes": final_bytes,
                  "kv_cache_bytes": max(prefill_bytes, final_bytes, getattr(cache, "peak_nbytes", 0)), "peak_allocated_bytes": peak,
                  "prefill_cache_stats": prefill_stats,
                  "final_cache_stats": final_stats,
                  "effective_cache_config": None,
                  "press_skipped_short_prompt": short_snapkv,
                  "press_skip_reason": skip_reason,
                  "fused_decode_calls": 0,
                  "kv_measurement": "persistent_snapkv_storage; effective_bytes_from_retained_kv_tensors"}
        if args.shard_snapkv:
            record["peak_allocated_bytes_by_device"] = {str(target): torch.cuda.max_memory_allocated(target)
                                                       for target in devices}
        del cache
        return record

    write_results(args, config, rows, metadata, data_hash, bool(prepared_tokenizer_hashes), generate)


if __name__ == "__main__":
    main()
