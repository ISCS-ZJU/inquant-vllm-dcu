"""Measure the workspace and numerical behavior of the BF16 prefill fallback."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from inquant_vllm_v2.paged_attention import dense_attention, prefill_attention


def attention_inputs(tokens):
    generator = torch.Generator(device="cuda").manual_seed(57)
    query = torch.randn(tokens, 28, 128, generator=generator, device="cuda", dtype=torch.bfloat16)
    key, value = torch.randn(2, tokens, 4, 128, generator=generator, device="cuda", dtype=torch.bfloat16)
    return query, key, value


def measure(forward, repeats):
    timings, peaks = [], []
    for _ in range(repeats):
        torch.cuda.synchronize()
        initial = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        forward()
        torch.cuda.synchronize()
        timings.append((perf_counter() - start) * 1000)
        peaks.append(torch.cuda.max_memory_allocated() - initial)
    return {"latency_ms_median": median(timings), "peak_workspace_bytes": max(peaks)}


@torch.inference_mode()
def run(comparison_tokens, long_tokens):
    scale = 128 ** -0.5
    query, key, value = attention_inputs(comparison_tokens)
    baseline, bounded = torch.empty_like(query), torch.empty_like(query)

    def full():
        baseline.copy_(dense_attention(query, key, value, scale, causal=True))

    def sliced():
        if not prefill_attention(query, key, value, scale, bounded):
            raise AssertionError("The bounded path did not split this workload")

    with sdpa_kernel(SDPBackend.MATH):
        full()
        sliced()
        full_result = measure(full, 3)
        bounded_result = measure(sliced, 3)
    torch.testing.assert_close(bounded, baseline, atol=0.005, rtol=0.025)
    comparison_error = (bounded.float() - baseline.float()).abs().max().item()
    del query, key, value, baseline, bounded

    query, key, value = attention_inputs(long_tokens)
    output = torch.empty_like(query)

    def long_sliced():
        if not prefill_attention(query, key, value, scale, output):
            raise AssertionError("The long prefill did not split the workload")

    positions = [0, 1, long_tokens // 3, long_tokens // 2, long_tokens - 2, long_tokens - 1]
    with sdpa_kernel(SDPBackend.MATH):
        long_result = measure(long_sliced, 1)
        sampled = torch.cat([dense_attention(query[pos:pos + 1], key[:pos + 1], value[:pos + 1], scale)
                             for pos in positions])
    torch.testing.assert_close(output[positions], sampled, atol=0.005, rtol=0.025)
    long_error = (output[positions].float() - sampled.float()).abs().max().item()
    return {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "comparison": {
            "tokens": comparison_tokens, "full_math": full_result, "bounded_math": bounded_result,
            "max_abs_error": comparison_error,
        },
        "long_context": {
            "tokens": long_tokens, "bounded_math": long_result, "checked_query_positions": positions,
            "max_abs_error": long_error,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-tokens", type=int, default=3072)
    parser.add_argument("--long-tokens", type=int, default=32703)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stats = json.dumps(run(args.comparison_tokens, args.long_tokens), indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(stats, encoding="utf-8")
    print(stats, end="")
