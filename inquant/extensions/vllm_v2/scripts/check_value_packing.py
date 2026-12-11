"""Check and time the fused 2-bit V packer against the exact PyTorch page bytes."""
import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from inquant.paged_kv.layout import PageLayout, pack_pages, pack_pages_into
from inquant.paged_kv.packing import quantize_v2
from inquant.value_codec import quantize_values


def inputs(block, pages=3):
    generator = torch.Generator(device="cuda").manual_seed(741)
    keys = torch.randn((pages, 4, block, 128), dtype=torch.bfloat16, device="cuda", generator=generator)
    # 间隔写入构造非连续值。添加 FP16 元数据边界和舍入到偶数的专门样本。
    values = torch.randn((pages, 4, block, 256), dtype=torch.bfloat16, device="cuda",
                         generator=generator)[..., ::2]
    values[0, 0, 0].fill_(-0.0)
    values[0, 0, 1].zero_()
    values[0, 0, 1, ::2].fill_(-0.0)
    ties = torch.tensor([0, 1, 3, 5, 6], dtype=torch.bfloat16, device="cuda").repeat(13)[:64]
    values[0, 0, 2] = torch.cat((ties, ties - 3))
    values[0, 0, 3] *= 1e-6
    values[0, 0, 4].fill_(-0.125)
    return keys, values


def byte_diff(actual, expected):
    return int(torch.count_nonzero(actual.view(torch.uint8) != expected.view(torch.uint8)).item())


def check_pages(block, group_size=64):
    keys, values = inputs(block)
    packed = quantize_v2(values, group_size=group_size)
    reference = quantize_values(values, group_size=group_size)
    fields = {name: byte_diff(packed.tensors[name], tensor) for name, tensor in reference.tensors.items()}
    layout = PageLayout(block, 4, value_group_size=group_size)
    ids = torch.tensor([7, 1, 5], dtype=torch.int32, device=keys.device)
    source = torch.full((9, 2, layout.page_bytes), 0xA9, dtype=torch.uint8, device=keys.device)
    expected, actual = source.clone(), source.clone()
    staged = pack_pages(keys, values, layout, donor_backend="triton")
    expected[:, 0].index_copy_(0, ids.long(), staged)
    pack_pages_into(keys, values, layout, actual[:, 0], ids, donor_backend="triton", value_backend="triton")
    scatter_diff = byte_diff(actual, expected)
    # 复用其中一个物理页，邻层与空闲页的哨兵继续参与逐字节比较。
    expected[:, 0].index_copy_(0, ids[1:2].long(), staged[:1])
    pack_pages_into(keys[:1], values[:1], layout, actual[:, 0], ids[1:2], donor_backend="triton",
                    value_backend="triton")
    return {"block": block, "codec_byte_differences": fields, "scattered_byte_differences": scatter_diff,
            "reused_byte_differences": byte_diff(actual, expected)}


def check_invalid(group_size=64):
    cases = {"nan": float("nan"), "infinity": float("inf"), "fp16_offset_overflow": 70000}
    result = {}
    for name, bad in cases.items():
        value = torch.zeros((1, 1, 1, 128), dtype=torch.bfloat16, device="cuda")
        value[..., :64] = bad
        checks = []
        for encode in (quantize_values, quantize_v2):
            try:
                encode(value, group_size=group_size)
            except ValueError as error:
                checks.append("must be finite" in str(error))
            else:
                checks.append(False)
        result[name] = all(checks)
    return result


def measure(encode, values, repeats):
    for _ in range(3):
        encode(values)
    torch.cuda.synchronize()
    samples = []
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    for _ in range(repeats):
        start = perf_counter()
        start_event.record()
        encode(values)
        end_event.record()
        end_event.synchronize()
        samples.append({"event_ms": start_event.elapsed_time(end_event), "wall_ms": (perf_counter() - start) * 1000})
    return {"event_ms": median(sample["event_ms"] for sample in samples),
            "wall_ms": median(sample["wall_ms"] for sample in samples), "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--timing-pages", type=int, nargs="+", default=(1, 64))
    parser.add_argument("--value-group-size", type=int, choices=(32, 64), default=64)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.timing_pages) < 1:
        parser.error("Use positive page counts and timing repetitions")
    checks = [check_pages(block, args.value_group_size) for block in (64, 128, 256)]
    invalid = check_invalid(args.value_group_size)
    valid = all(invalid.values()) and all(
        not any(row["codec_byte_differences"].values())
        and not row["scattered_byte_differences"] and not row["reused_byte_differences"]
        for row in checks
    )
    report = {"device": torch.cuda.get_device_name(), "value_group_size": args.value_group_size,
              "checks": checks, "invalid": invalid, "passed": valid}
    if valid:
        timings = {}
        for pages in args.timing_pages:
            generator = torch.Generator(device="cuda").manual_seed(741)
            values = torch.randn((pages, 4, 64, 128), dtype=torch.bfloat16, device="cuda",
                                 generator=generator)
            timings[pages] = {name: measure(partial(encode, group_size=args.value_group_size), values, args.repeats)
                              for name, encode in (("torch", quantize_values), ("triton", quantize_v2))}
        report["timings"] = timings
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not valid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
