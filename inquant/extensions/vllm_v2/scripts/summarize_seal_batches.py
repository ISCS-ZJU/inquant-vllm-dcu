"""Compare the 32K end-to-end seal-batch runs and the identical-input packing replay."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


BATCH_SIZES = (8, 32, 64)
LAYER_LAYOUT = ("name", "backend", "dtype", "shape", "strides", "storage_offset_bytes",
                "page_bytes", "page_payload_bytes", "page_metadata_bytes", "exact_bf16_reserved_bytes")
MIB = 2**20


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def config_match(result):
    return {name: value for name, value in result["config"].items() if name not in ("output", "seal_batch_pages")}


def allocation(result):
    cache = result["cache"]
    return (
        cache["runner"], cache["worker"], cache["block_size"], cache["pool_pages"],
        cache["pool_reserved_bytes"], cache["pool_descriptors"], cache["decode_workspace_bytes"],
        [[row[key] for key in LAYER_LAYOUT] for row in cache["layers"]],
    )


def outputs(result):
    return [(row["prompt_sha256"], row["output_token_ids"]) for row in result["requests"]]


def jit_events(path):
    active = None
    events = []
    marker = "Triton kernel JIT compilation during inference: "
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("REQUEST_BEGIN "):
            active = line.split()[1]
        elif line.startswith("REQUEST_END "):
            active = None
        elif marker in line:
            events.append((active, line.split(marker, 1)[1].split(".", 1)[0]))
    return events


def validate(base, result, operator, batch):
    config = result["config"]
    if (config_match(result) != config_match(base) or result["versions"] != base["versions"]
            or config["seal_batch_pages"] != batch or config["mode"] != "fused"
            or config["donor"] != "triton" or not config["direct_write"]
            or not config["measure_memory_peaks"] or config["profile_trace"] is not None):
        raise ValueError(f"Expected a seal-only contrast for {batch}")
    layers = result["cache"]["layers"]
    if (allocation(result) != allocation(base) or not layers
            or any(row["seal_batch_pages"] != batch for row in layers)):
        raise ValueError(f"Unexpected live KV layout or seal batch for {batch}")
    rows = result["requests"]
    if (len(rows) != config["repetitions"] or outputs(result) != outputs(base)
            or not all(row["correct"] and row["output_tokens"] == config["decode_tokens"] for row in rows)
            or [row["memory"] for row in rows] != [row["memory"] for row in base["requests"]]):
        raise ValueError(f"Input, output or effective KV changed for {batch}")
    for row in rows:
        memory = row["allocator_memory"]
        for kind in ("allocated", "reserved"):
            current = f"{kind}_bytes"
            peak = f"peak_{kind}_bytes"
            observed = memory["after"][peak] - memory["before"][current]
            if (memory["before"][peak] != memory["before"][current]
                    or memory["after"][peak] < memory["after"][current]
                    or observed < 0 or observed != memory[f"peak_extra_{kind}_bytes"]):
                raise ValueError(f"Invalid {kind} peak in {row['trial']} of batch {batch}")
    if (operator["pages"] != config["prompt_lengths"][0] // config["block_size"]
            or operator["page_bytes"] != layers[0]["page_bytes"]):
        raise ValueError("Isolated operator shape differs from the Worker pages")


def spread(rows, key):
    values = [row[key] * 1000 for row in rows]
    return f"{median(values):.2f} [{min(values):.2f}, {max(values):.2f}]"


def first_decode_ms(rows):
    intervals = []
    for row in rows:
        events = row["stream_updates"]
        if len(events) < 2 or any(event["token_count"] != 1 for event in events):
            return "—"
        intervals.append(1000 * (events[1]["elapsed_s"] - events[0]["elapsed_s"]))
    return f"{median(intervals):.2f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    runs = {batch: load_json(args.results / f"batch{batch}.json") for batch in BATCH_SIZES}
    operator = load_json(args.results / "operator.json")
    replay = {row["batch_pages"]: row for row in operator["results"]}
    hashes = {row["packed_sha256"] for row in replay.values()}
    if len(hashes) != 1 or tuple(replay) != BATCH_SIZES or any(len(row["trials"]) != 3 for row in replay.values()):
        raise ValueError("Incomplete packing comparison or different packed bytes")
    jit = {}
    for batch, result in runs.items():
        validate(runs[8], result, operator, batch)
        jit[batch] = jit_events(args.results / f"batch{batch}.log")
        measured = {row["trial"] for row in result["requests"]}
        if any(trial in measured for trial, _ in jit[batch]):
            raise ValueError(f"Triton compiled during a measured request for batch {batch}")

    print("正式请求按输入逐条复核，三组输出 token、passkey、有效 KV 与预留池一致。")
    print("算子对相同 BF16 输入和置换页号生成相同的压缩页 SHA256", next(iter(hashes)))
    print()
    print("| 封页数/批 | 批/层 | TTFT ms，中位数 [范围] | TPOT ms，中位数 [范围] | 首解码间隔 ms | 输出 token/s |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for batch, result in runs.items():
        rows = result["requests"]
        batches = math.ceil(operator["pages"] / batch)
        throughput = median(row["output_tokens_per_s"] for row in rows)
        print(f"| {batch} | {batches} | {spread(rows, 'ttft_s')} | {spread(rows, 'mean_decode_s')} | "
              f"{first_decode_ms(rows)} | {throughput:.2f} |")
    print()
    print("| 封页数/批 | 请求前分配 MiB | 请求峰值分配 MiB | 请求临时峰值 MiB | 请求峰值预留 MiB | "
          "封页算子临时峰值 MiB | 封 510 页 ms，中位数 |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for batch, result in runs.items():
        memory = [row["allocator_memory"] for row in result["requests"]]
        before = median(row["before"]["allocated_bytes"] for row in memory) / MIB
        peak = max(row["after"]["peak_allocated_bytes"] for row in memory) / MIB
        extra = max(row["peak_extra_allocated_bytes"] for row in memory) / MIB
        reserved = max(row["after"]["peak_reserved_bytes"] for row in memory) / MIB
        trials = replay[batch]["trials"]
        op_extra = max(row["peak_extra_allocated_bytes"] for row in trials) / MIB
        op_time = median(row["elapsed_ms"] for row in trials)
        print(f"| {batch} | {before:.2f} | {peak:.2f} | {extra:.2f} | {reserved:.2f} | {op_extra:.2f} | {op_time:.2f} |")
    print()
    print("临时峰值相对于请求或算子开始前的分配量，采用所有试次中最大差值。")
    print("请求峰值预留来自 PyTorch allocator。vLLM KV 预留池为",
          f"{runs[8]['cache']['pool_reserved_bytes'] / MIB:.2f} MiB。")
    print("分配与预留统计覆盖 allocator 管理的显存。")
    print("Triton 编译日志", jit)


if __name__ == "__main__":
    main()
