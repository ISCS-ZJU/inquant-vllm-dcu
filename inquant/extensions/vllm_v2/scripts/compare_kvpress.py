"""Estimate a SnapKV baseline using paired BF16 and InQuant_DCU results."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from compare_validation import paired_requests, worker_caches
from run_validation import effective_bytes, write_result


def snapkv_tokens(prompt_tokens, generated_tokens, compression_ratio, window_size):
    kept = int(prompt_tokens * (1 - compression_ratio))
    if kept <= window_size or prompt_tokens <= window_size:
        kept = prompt_tokens
    # 最后一个已交付 token 尚未回灌到两条路径的 KV cache。
    return kept, kept + generated_tokens - 1


def compare(native, fused, compression_ratio=0.5, window_size=64):
    if native["config"]["mode"] != "bf16" or fused["config"]["mode"] != "fused":
        raise ValueError("Require the native BF16 and InQuant_DCU validation results")
    if not 0 <= compression_ratio < 1 or window_size < 1:
        raise ValueError("Use a compression ratio in [0, 1) and a positive observation window")
    rank_pairs = list(zip(worker_caches(native), worker_caches(fused), strict=True))
    if not rank_pairs:
        raise ValueError("Missing real cache reports")
    for a, b in rank_pairs:
        names = [row["name"] for row in a["layers"]]
        widths = [row["page_bytes"] for row in a["layers"]]
        if (not names or names != [row["name"] for row in b["layers"]]
                or a["block_size"] != b["block_size"] or any(width % a["block_size"] for width in widths)
                or any(row["dtype"] != "torch.bfloat16" or row["backend"] == "CUSTOM" for row in a["layers"])
                or any(row["dtype"] != "torch.uint8" or row["backend"] != "CUSTOM" for row in b["layers"])):
            raise ValueError("Mismatched BF16 and packed layer layouts")
    lengths = defaultdict(list)
    for control, candidate in paired_requests(native, fused):
        prompt, output = candidate["prompt_tokens"], candidate["output_tokens"]
        live = prompt + output - 1
        retained, snapkv_live = snapkv_tokens(prompt, output, compression_ratio, window_size)
        by_rank = []
        for index, (a, b) in enumerate(rank_pairs):
            packed = effective_bytes(b, "fused", live)
            token_bytes_by_layer = {layer["name"]: layer["page_bytes"] // a["block_size"] for layer in a["layers"]}
            ref = sum(token_bytes_by_layer.values()) * snapkv_live
            by_rank.append({"rank": index, "native_effective_bytes": effective_bytes(a, "bf16", live)["effective_kv_bytes"],
                            "kvpress_effective_bytes": ref, "kvpress_bytes_per_retained_token_by_layer": token_bytes_by_layer,
                            "inquant": packed, "inquant_persistent_workspace_bytes": b["decode_workspace_bytes"],
                            "inquant_pool_reserved_bytes": b["pool_reserved_bytes"],
                            "native_pool_reserved_bytes": a["pool_reserved_bytes"]})
        inquant_bytes = sum(rank["inquant"]["effective_kv_bytes"] for rank in by_rank)
        kvpress_bytes = sum(rank["kvpress_effective_bytes"] for rank in by_rank)
        if (inquant_bytes != candidate["memory"]["effective_kv_bytes"]
                or sum(rank["native_effective_bytes"] for rank in by_rank) != control["memory"]["effective_kv_bytes"]):
            raise ValueError(f"Recorded effective KV disagrees with real pages: {candidate['trial']}")
        lengths[prompt, output].append({"trial": candidate["trial"], "prompt_sha256": candidate["prompt_sha256"],
                                       "prompt_tokens": prompt, "output_tokens": output,
                                       "prefill_tokens_retained": retained, "kvpress_live_tokens": snapkv_live,
                                       "kvpress_effective_bytes": kvpress_bytes, "inquant_effective_bytes": inquant_bytes,
                                       "kvpress_saving_estimate": 1 - inquant_bytes / kvpress_bytes, "by_rank": by_rank})
    return {"baseline": {"version": "kvpress==0.2.0", "press": "SnapKVPress", "compression_ratio": compression_ratio,
                         "window_size": window_size, "compression_boundary": "entire_paired_prompt"},
            "evidence_kind": "analytical", "scope": "effective_live_kv_bytes", "workspace_measured_for_kvpress": False,
            "configured_target_saving": 0.20, "model": native["config"].get("model"),
            "groups": [{"prompt_tokens": n, "output_tokens": m, "requests": rows}
                       for (n, m), rows in sorted(lengths.items())]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", required=True, type=Path)
    parser.add_argument("--fused", required=True, type=Path)
    parser.add_argument("--compression-ratio", type=float, default=0.5)
    parser.add_argument("--window-size", type=int, default=64)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = compare(json.loads(args.native.read_bytes()), json.loads(args.fused.read_bytes()),
                     args.compression_ratio, args.window_size)
    write_result(args.output, report)


if __name__ == "__main__":
    main()
