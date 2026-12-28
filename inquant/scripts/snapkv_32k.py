#!/usr/bin/env python3
"""Prepare and check the two 32K requests used for the SnapKV space comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "extensions/vllm_v2"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(EXT / "scripts"))
from run_eval import fingerprint, read_jsonl, validate_measurement
from recompute_delivery import EVIDENCE, KV_GEOMETRY, SHAPE, kv_bytes, require
from run_validation import make_prompt

PRESET = json.loads((ROOT / "configs/snapkv_32k.json").read_bytes())
RUNTIME = json.loads((EXT / "turboquant/runtime.json").read_bytes())
KEYS = (87264, 31957)


def prompt_hashes(model):
    family = "qwen3" if model.startswith("Qwen3-") else "qwen2"
    return RUNTIME["prompt_sha256"][family]


def config_hash(model):
    manifest = (EXT / "turboquant/checksums" / f"{model}.sha256").read_bytes()
    require(hashlib.sha256(manifest).hexdigest() == RUNTIME["models"][model]["manifest_sha256"],
            f"Unexpected checkpoint manifest for {model}")
    return next(line.split()[0] for line in manifest.decode().splitlines() if line.split()[1] == "config.json")


def prepare(model, weights, output):
    from transformers import AutoTokenizer

    require(hashlib.sha256((weights / "config.json").read_bytes()).hexdigest() == config_hash(model),
            f"Wrong checkpoint configuration for {model}")
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    rows = []
    for key in KEYS:
        ids = make_prompt(tokenizer, SHAPE[0], key, non_thinking=model.startswith("Qwen3-"))
        require(len(ids) == SHAPE[0] and fingerprint(ids) == prompt_hashes(model)[str(key)],
                f"Unexpected prompt tokens for {model}, passkey {key}")
        rows.append(dict(dataset="passkey32k", id=str(key), answer=str(key),
                         input_ids=ids, max_new_tokens=SHAPE[1]))
    with output.open("x", encoding="utf8") as target:
        for row in rows:
            target.write(json.dumps(row) + "\n")
    return {row["id"]: fingerprint(row["input_ids"]) for row in rows}


def check(model, records):
    require(len(records) == len(KEYS), "Expected exactly two SnapKV records")
    layers, heads, _ = KV_GEOMETRY[model]
    # HF places whole layers across cards. The 14B HF run uses a single card.
    cards = 4 if "72B" in model else 2 if "32B" in model else 1
    devices = [f"cuda:{i}" for i in range(cards)]
    expected_hash = config_hash(model)
    checkpoint = records[0].get("model")
    require(isinstance(checkpoint, str) and checkpoint, "Missing local checkpoint path")
    config = {**PRESET, "model": checkpoint}
    sizes = kv_bytes(model)
    paired = json.loads(EVIDENCE.read_bytes())["models"][model]["snapkv"]["requests"]
    require(paired == [[*SHAPE, sizes["snapkv"], sizes["fused"]]] * len(KEYS),
            "Published SnapKV/InQuant bytes disagree with the model geometry")
    results = []
    for record, key in zip(records, KEYS, strict=True):
        expected = {
            "status": "ok", "method": "snapkv", "backend": "transformers-reference",
            "dataset": "passkey32k", "id": str(key), "answer": str(key),
            "prompt_sha256": prompt_hashes(model)[str(key)], "input_tokens": SHAPE[0],
            "max_new_tokens": SHAPE[1], "generated_tokens": SHAPE[1], "finish_reason": "fixed_length",
            "model": checkpoint, "model_config_sha256": expected_hash, "config": config,
            "device_type": "cuda", "kv_devices": devices, "batch_size": 1, "warmup_runs": 0,
            "attention": "sdpa", "dtype": "bfloat16",
        }
        for field, value in expected.items():
            require(record.get(field) == value, f"Unexpected SnapKV {field} for passkey {key}")
        software = record["software"]
        require(software["transformers"] == "4.53.3" and software["kvpress"] == "0.2.0",
                "Expected Transformers 4.53.3 and KVPress 0.2.0")
        arch = record["model_architecture"]
        require((arch["num_hidden_layers"], arch["num_key_value_heads"], arch["head_dim"]) == (layers, heads, 128),
                f"Unexpected SnapKV architecture for {model}")
        validate_measurement(record, config)
        final = record["final_cache_stats"]
        total = final["effective_kv_bytes"]
        require(total == sizes["snapkv"], "SnapKV effective bytes differ from the paired measurement")
        per_device = {device: 0 for device in devices}
        for layer in final["layers"]:
            per_device[layer["device"]] += layer["effective_kv_bytes"]
        results.append({
            "id": str(key), "prompt_sha256": record["prompt_sha256"], "generated_tokens": SHAPE[1],
            "prefill_rows": record["prefill_cache_stats"]["layers"][0]["retained_tokens"],
            "final_rows": final["layers"][0]["retained_tokens"], "final_bytes_by_device": per_device,
            "snapkv_effective_bytes": total, "published_inquant_effective_bytes": sizes["fused"],
            "inquant_savings_pct": 100 * (1 - sizes["fused"] / total),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("prepare")
    generate.add_argument("--weights", type=Path, required=True)
    generate.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("check")
    verify.add_argument("--records", type=Path, required=True)
    for command in (generate, verify):
        command.add_argument("--model", choices=sorted(KV_GEOMETRY), required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.model, args.weights, args.output)
    else:
        result = check(args.model, read_jsonl(args.records))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
