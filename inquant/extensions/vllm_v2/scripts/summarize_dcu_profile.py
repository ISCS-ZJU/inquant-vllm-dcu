"""Summarize a matched BF16 and InQuant 32K Worker profile from Kineto traces."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from statistics import median

from compare_validation import worker_caches


RANGE_PREFIX = "inquant-dcu/"
DEVICE_CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset"}
RUNTIME_CATEGORIES = {"cuda_runtime", "cuda_driver", "hip_runtime", "hip_driver"}
TRITON_KERNELS = ("_select", "_write_pages", "_paged_partials", "_reduce_partials")


@dataclass
class Stage:
    calls: int = 0
    host_us: float = 0
    device_events: int = 0
    kernels: int = 0
    device_us: float = 0
    sync_calls: int = 0
    sync_us: float = 0
    scalar_reads: int = 0
    scalar_us: float = 0


def ancestors(path):
    phase, *stages = path
    return ((phase, stage) for stage in stages)


def device_timeline(intervals):
    ordered = sorted(intervals)
    first = end = ordered[0][0]
    busy = 0
    for start, stop in ordered:
        busy += max(0, stop - max(start, end))
        end = max(end, stop)
    return (end - first) / 1000, busy / 1000


def analyze_trace(path):
    with gzip.open(path, "rt", encoding="utf-8") as trace:
        events = json.load(trace)["traceEvents"]

    host_threads = defaultdict(list)
    activity = []
    totals = defaultdict(Stage)
    for event in events:
        if event.get("ph") != "X" or event.get("dur", 0) <= 0:
            continue
        category = event.get("cat")
        if category in DEVICE_CATEGORIES:
            activity.append(event)
        elif category in RUNTIME_CATEGORIES or category in {"cpu_op", "user_annotation"}:
            host_threads[event["pid"], event["tid"]].append(event)

    by_external = defaultdict(set)
    by_correlation = defaultdict(set)
    first_key_read = Counter()
    for thread in host_threads.values():
        scopes = []
        first_key_in_layer = False
        for event in sorted(thread, key=lambda item: (item["ts"], -item["dur"])):
            timestamp = event["ts"]
            while scopes and scopes[-1][0] <= timestamp:
                scopes.pop()
            name = event["name"]
            if name.startswith(RANGE_PREFIX):
                phase, stage = name.removeprefix(RANGE_PREFIX).split("/")
                end = timestamp + event["dur"]
                if scopes and (phase != scopes[-1][1] or end > scopes[-1][0] + 0.01):
                    raise ValueError(f"Overlapping profile ranges: {name}")
                scopes.append((end, phase, stage))
                totals[phase, stage].calls += 1
                totals[phase, stage].host_us += event["dur"]
                if (phase, stage) == ("prefill", "attention_total"):
                    first_key_in_layer = True
            chain = (scopes[0][1], *(row[2] for row in scopes)) if scopes else ()
            args = event.get("args", {})
            external = args.get("External id", 0)
            if external:
                by_external[external].add(chain)
            if name == "aten::_local_scalar_dense" and chain:
                for key in ancestors(chain):
                    totals[key].scalar_reads += 1
                    totals[key].scalar_us += event["dur"]
                if first_key_in_layer and chain[0] == "prefill" and chain[-1] == "quant_k":
                    first_key_read.update(calls=1, host_us=event["dur"])
                    first_key_in_layer = False
            if event.get("cat") in RUNTIME_CATEGORIES:
                correlation = args.get("correlation", 0)
                if correlation:
                    by_correlation[correlation].add(chain)
                if name.endswith("Synchronize") and chain:
                    for key in ancestors(chain):
                        totals[key].sync_calls += 1
                        totals[key].sync_us += event["dur"]

    coverage = defaultdict(Stage)
    triton = defaultdict(Counter)
    kernels = defaultdict(Counter)
    timelines = defaultdict(list)
    for event in activity:
        args = event.get("args", {})
        runtime = by_correlation.get(args.get("correlation"), set())
        external = by_external.get(args.get("External id"), set())
        # ROCTracer 可重复报告同一 correlation。以 CPU 范围核对归属，冲突单独计数。
        candidates = runtime & external if runtime and external else runtime or external
        chain = next(iter(candidates)) if len(candidates) == 1 else ()
        if chain:
            group = "in_runner"
            for key in ancestors(chain):
                totals[key].device_events += 1
                totals[key].device_us += event["dur"]
                totals[key].kernels += event["cat"] == "kernel"
            timelines[chain[0]].append((event["ts"], event["ts"] + event["dur"]))
            if event["cat"] == "kernel":
                kernels[chain[0], chain[-1]][event["name"]] += event["dur"]
        else:
            group = "outside_runner" if candidates == {()} else "unresolved"
        coverage[group].device_events += 1
        coverage[group].device_us += event["dur"]
        if event["cat"] == "kernel":
            for name in TRITON_KERNELS:
                if event["name"] == name or event["name"].startswith(f"{name}_"):
                    triton[name]["all"] += 1
                    triton[name][chain[0] if chain else group] += 1
    return totals, coverage, triton, kernels, timelines, first_key_read


def validate_results(bf16, direct):
    base = bf16["config"]
    test = direct["config"]
    for key in ("model", "platform", "prompt_lengths", "decode_tokens", "repetitions",
                "warmups_per_length", "block_size", "tile", "kv_cache_memory_bytes", "keys"):
        if base[key] != test[key]:
            raise ValueError(f"Configuration differs for {key}")
    if (bf16["versions"] != direct["versions"] or base.get("tensor_parallel_size", 1) != test.get("tensor_parallel_size", 1)
            or bf16.get("ranks") != direct.get("ranks") or base["mode"] != "bf16" or test["mode"] != "fused"
            or test["donor"] != "triton" or not test["direct_write"]):
        raise ValueError("Expected matching stacks running BF16 and Triton direct-write")
    for result in (bf16, direct):
        clean = result["requests"]
        sample = result["profile_request"]
        expected_count = result["config"]["repetitions"]
        expected_length = result["config"]["decode_tokens"]
        matching = [row for row in clean if row["prompt_sha256"] == sample["prompt_sha256"]]
        if (len(clean) != expected_count or not matching
                or not all(row["correct"] and row["output_tokens"] == expected_length for row in [*clean, sample])
                or any(sample["output_token_ids"] != row["output_token_ids"] for row in matching)):
            raise ValueError("Profile changed the output of its matching clean request")
    if [row["prompt_sha256"] for row in bf16["requests"]] != [row["prompt_sha256"] for row in direct["requests"]]:
        raise ValueError("Mismatched prompt tokens between paths")


def validate_ranges(totals, triton, result):
    layers = len(worker_caches(result)[0]["layers"])
    ordinary = result["config"]["decode_tokens"] - 2
    phases = {"prefill": 1, "decode_first": 1, "decode": ordinary}
    for phase, count in phases.items():
        if (totals[phase, "runner"].calls != count
                or totals[phase, "attention"].calls != count * layers
                or totals[phase, "attention"].device_events == 0):
            raise ValueError(f"Missing Runner V2 or device attention coverage for {phase}")
    if result["config"]["mode"] == "fused":
        for kernel, stage in zip(TRITON_KERNELS, ("donor", "write_pages", "attention", "attention")):
            expected = {phase: totals[phase, stage].calls for phase in phases if phase != "prefill"
                        or stage != "attention"}
            if (triton[kernel]["all"] != sum(expected.values())
                    or any(triton[kernel][phase] != count for phase, count in expected.items())):
                raise ValueError(f"Incomplete or inconsistent device coverage for {kernel}")


def trace_files(root, name, result):
    tp = result["config"].get("tensor_parallel_size", 1)
    if tp == 1:
        return [(name, result, root / f"{name}.trace.json.gz")]
    rows = result["profile_traces"]
    paths = {row["rank"]: Path(row["path"]).name for row in rows}
    expected = {rank: f"{name}.trace.rank{rank}.json.gz" for rank in range(tp)}
    if len(rows) != tp or paths != expected:
        raise ValueError(f"Unexpected trace files for {name}")
    return [(f"{name} rank {rank}", result, root / file) for rank, file in expected.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    root = parser.parse_args().results
    names = ("bf16", "triton-direct")
    reports = [json.loads((root / f"{name}.json").read_text(encoding="utf-8")) for name in names]
    validate_results(*reports)

    print("所有正式与 profile 请求均通过 passkey，profile 输出与本组同输入的无 profile 请求逐 token 一致。")
    print("| 路径 | 无采样 TTFT ms | 无采样 TPOT ms | 采样 TTFT ms | 采样 TPOT ms |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, result in zip(names, reports):
        clean = result["requests"]
        sample = result["profile_request"]
        print(f"| {name} | {1000 * median(row['ttft_s'] for row in clean):.2f} | "
              f"{1000 * median(row['mean_decode_s'] for row in clean):.2f} | "
              f"{1000 * sample['ttft_s']:.2f} | {1000 * sample['mean_decode_s']:.2f} |")
    print("\n无采样请求依次为 TTFT ms / TPOT ms，前半在 trace 前，后半在 trace 后。")
    for name, result in zip(names, reports):
        timing = ", ".join(f"{1000 * row['ttft_s']:.2f} / {1000 * row['mean_decode_s']:.2f}"
                           for row in result["requests"])
        print(f"{name}  {timing}")

    print("\n表中设备时间为归属到该阶段的 kernel、memcpy、memset 时长之和。")
    print("主机列含异步提交、等待和 profiler 开销。父子范围有包含关系。")
    traces = []
    for name, result in zip(names, reports):
        traces.extend(trace_files(root, name, result))
    if len(traces) > len(names):
        print("各 rank 分开报告，设备时间跨卡重叠。")
    for label, result, path in traces:
        totals, coverage, triton, kernels, timelines, first_key_read = analyze_trace(path)
        validate_ranges(totals, triton, result)
        print(f"\n{label}")
        print("| 阶段 | 范围 | 调用 | 主机 ms | 设备事件 | Kernel | 设备 ms | 范围内同步 API 次数 | 同步 API ms |")
        print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for phase in ("prefill", "decode_first", "decode"):
            for stage in ("runner", "metadata", "attention_total", "attention", "native_kv_update", "communication",
                          "seal", "quant_k", "donor", "quant_v", "write_pages"):
                row = totals[phase, stage]
                if row.calls:
                    print(f"| {phase} | {stage} | {row.calls} | {row.host_us / 1000:.2f} | "
                          f"{row.device_events} | {row.kernels} | {row.device_us / 1000:.2f} | "
                          f"{row.sync_calls} | {row.sync_us / 1000:.2f} |")
        print("设备事件归属", {key: [row.device_events, round(row.device_us / 1000, 2)]
                              for key, row in sorted(coverage.items())})
        span, busy = device_timeline(timelines["prefill"])
        print(f"Prefill 设备时间轴跨度 {span:.2f} ms，活动区间并集 {busy:.2f} ms，间隔 {span - busy:.2f} ms。")
        print("主机读取设备标量（次数与 host ms）")
        for (phase, stage), row in sorted(totals.items()):
            if row.scalar_reads:
                print(f"{phase}/{stage}  {row.scalar_reads}  {row.scalar_us / 1000:.2f}")
        if first_key_read:
            row = totals["prefill", "quant_k"]
            print(f"各层首个 K 读回共 {first_key_read['calls']} 次，{first_key_read['host_us'] / 1000:.2f} ms。"
                  f"其余 {row.scalar_reads - first_key_read['calls']} 次，"
                  f"{(row.scalar_us - first_key_read['host_us']) / 1000:.2f} ms。")
        if triton:
            print("Triton kernel 次数", {key: dict(triton[key]) for key in TRITON_KERNELS})
        for key, events in sorted(kernels.items()):
            top = ", ".join(f"{kernel[:150]} ({elapsed / 1000:.2f} ms)"
                            for kernel, elapsed in events.most_common(3))
            print(f"{'/'.join(key)}  {top}")


if __name__ == "__main__":
    main()
