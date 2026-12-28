"""Recompute delivery metrics from the repository's numeric evidence with Python alone."""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median


EVIDENCE = Path(__file__).resolve().parents[1] / "evidence" / "measurements.json"
CORE = ("Qwen2.5-7B-Instruct", "Qwen2.5-32B-Instruct", "Qwen3-32B")
ADDENDUM = "Qwen2.5-72B-Instruct"
# Per-rank limits from the TP4 capacity runs, including storage padding.
CAPACITY_BUDGET_BYTES = {
    "bf16-32k": 5 * 2**30,
    "fused-32k": 5 * 2**30,
    "fused-small-32k": 2**30,
}
# Freeze the expected models and diagnostic configurations independently of
# the data being scored. Only the five delivery cells enter the acceptance gate.
TRIALS = {
    "Qwen2.5-7B-Instruct": "tailk512",
    "Qwen2.5-32B-Instruct": "fusedk512",
    "Qwen3-32B": "fusedk512",
    "Qwen3-8B": "fused512",
    "Qwen3-14B": "fused512",
    ADDENDUM: "fused512",
}
MATH_CASES = {"gsm8k": 1319, "math500": 500}
RULER_TASKS = {"niah_multikey_1", "vt"}
MODES = ("bf16", "fused")
SHAPE = [32640, 128]
# Attention layers, global KV heads and value group size. Keep this check
# independent of the measured byte counts and the installed inference stack.
KV_GEOMETRY = {
    "Qwen2.5-7B-Instruct": (28, 4, 64),
    "Qwen2.5-32B-Instruct": (64, 8, 64),
    ADDENDUM: (80, 8, 64),
    "Qwen3-8B": (36, 8, 64),
    "Qwen3-14B": (40, 8, 32),
    "Qwen3-32B": (64, 8, 64),
}
BLOCK = 64
LIVE_TOKENS = sum(SHAPE) - 1


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_fields(items):
    fields = dict(items)
    require(len(fields) == len(items), "Duplicate JSON field in delivery evidence")
    return fields


def positive_seconds(value):
    return type(value) in (float, int) and isfinite(value) and value > 0


def math_result(scores, size):
    require(scores.keys() == set(MODES) and all(isinstance(s, str) for s in scores.values()),
            "Expected two binary score strings")
    baseline, fused = (scores[mode] for mode in MODES)
    require(len(baseline) == len(fused) == size and set(baseline + fused) <= {"0", "1"},
            "Wrong math score coverage")
    native_correct, fused_correct = baseline.count("1"), fused.count("1")
    pairs = list(zip(baseline, fused, strict=True))
    loss = (native_correct - fused_correct) * 100 / size
    return {"pairs": size, "bf16_correct": native_correct, "fused_correct": fused_correct,
            "bf16_only": pairs.count(("1", "0")), "fused_only": pairs.count(("0", "1")),
            "loss_pp": loss, "passed": loss <= 3}


def ruler_result(tasks):
    require(tasks.keys() == RULER_TASKS, "Missing a RULER task")
    results = {}
    # Both tasks have 500 examples. Score in fifths so the inclusive
    # three-percentage-point boundary does not depend on float rounding.
    units = dict.fromkeys(MODES, 0)
    for name, rows in tasks.items():
        allowed = (0, 1) if name == "niah_multikey_1" else (0, .2, .4, .6, .8, 1)
        require(len(rows) == 500 and all(len(row) == 2 and all(type(v) in (float, int) and v in allowed
                                                              for v in row) for row in rows),
                f"Wrong RULER score coverage for {name}")
        results[name] = {}
        for mode, column in zip(MODES, zip(*rows, strict=True), strict=True):
            score = sum(int(v * 5) for v in column)
            units[mode] += score
            results[name][mode] = score / (5 * len(rows))
    total = 5 * 1000
    scores = {mode: value / total for mode, value in units.items()}
    loss = (units["bf16"] - units["fused"]) * 100
    return {**scores, "tasks": results, "pairs": 1000, "loss_pp": loss / total, "passed": loss <= 3 * total}


def latency_result(evidence):
    require(evidence["arms"].keys() == {f"round{i}-{mode}" for mode in MODES for i in (1, 2)},
            "Wrong timing arm coverage")
    inputs_valid = True
    rounds = []
    for number in (1, 2):
        medians = {}
        for mode in MODES:
            arm = evidence["arms"][f"round{number}-{mode}"]
            rows = arm["requests"]
            require(arm["warmups"] == 2 and len(rows) == 5 and all(
                len(row) == 4 and isinstance(row[2], bool) and positive_seconds(row[3]) for row in rows),
                    f"Wrong timing coverage for {mode} round {number}")
            inputs_valid &= all(row[:2] == SHAPE and row[2] for row in rows)
            medians[mode] = median(row[3] for row in rows)
        ratio = medians["fused"] / medians["bf16"]
        rounds.append({"median_seconds": medians, "fused_over_bf16": ratio})
    return {"rounds": rounds, "requests_including_warmups": 28,
            "input_32k_passed": inputs_valid}


def followup_result(followup, recorded_medians):
    arms = followup["arms"]
    require(followup["warmups_per_arm"] == 2 and arms.keys() == {"bf16", "fused128", "fused512"},
            "Wrong candidate timing protocol")
    medians, hits = {}, {}
    for arm, rows in arms.items():
        require(len(rows) == 5 and all(len(row) == 4 and row[:2] == SHAPE
                and isinstance(row[2], bool) and positive_seconds(row[3]) for row in rows),
                f"Wrong candidate request coverage for {arm}")
        medians[arm] = median(row[3] for row in rows)
        hits[arm] = sum(row[2] for row in rows)
    require(isclose(medians["bf16"], recorded_medians["bf16"])
            and isclose(medians["fused512"], recorded_medians["candidate"])
            and medians["fused512"] <= medians["fused128"], "Candidate timing differs from the request rows")
    matches = followup["output_matches"]
    require(matches.keys() == {"bf16/fused128", "bf16/fused512", "fused128/fused512"}
            and all(len(rows) == 5 and all(isinstance(value, bool) for value in rows) for rows in matches.values()),
            "Wrong candidate output comparison coverage")
    return {"median_seconds": medians, "hits": hits, "outputs_matching": {pair: sum(rows) for pair, rows in matches.items()},
            "fused512_vs_fused128_pct": 100 * (medians["fused512"] / medians["fused128"] - 1)}


def parity_results(diagnostics):
    require(diagnostics.keys() == TRIALS.keys(), "Wrong diagnostic model coverage")
    results = {}
    for name, row in diagnostics.items():
        require(row["trial"] == TRIALS[name] and ("followup" in row) == (TRIALS[name] == "fused512"),
                f"Wrong diagnostic configuration for {name}")
        ratio, delta = row["candidate_to_bf16_e2e"], row["candidate_e2e_delta_s"]
        medians = row["median_seconds"]
        bf16, candidate = medians["bf16"], medians["candidate"]
        require(positive_seconds(bf16) and positive_seconds(candidate) and isfinite(ratio) and isfinite(delta)
                and isclose(candidate / bf16, ratio) and isclose(candidate - bf16, delta, abs_tol=1e-12),
                f"Candidate latency data differs for {name}")
        ratio, delta = candidate / bf16, candidate - bf16
        results[name] = {"trial": row["trial"], "median_seconds": medians,
                         "candidate_to_bf16_e2e": ratio, "candidate_e2e_delta_s": delta,
                         "relative_e2e_change_pct": 100 * (ratio - 1)}
        if "followup" in row:
            results[name]["followup"] = followup_result(row["followup"], medians)
    return results


def kv_bytes(model):
    """Derive full-model live KV totals and per-layer page widths before tensor parallelism."""
    layers, heads, group = KV_GEOMETRY[model]
    token = heads * 128 * 2 * 2  # K and V, both BF16
    # 96 payload bytes per token/head, 832 K metadata bytes per page/head
    # and a pair of FP16 value statistics per group.
    page = heads * (BLOCK * (96 + 4 * (128 // group)) + 832)
    sealed, tail = divmod(LIVE_TOKENS, BLOCK)
    fused = layers * (sealed * page + (tail + 4) * token)
    snap = layers * (SHAPE[0] // 2 + SHAPE[1] - 1) * token
    return {"bf16": layers * LIVE_TOKENS * token, "fused": fused, "snapkv": snap,
            "bf16_page": BLOCK * token, "fused_page": page}


def space_result(evidence):
    rows = evidence["requests"]
    require(len(rows) == 2 and all(len(row) == 4 and row[:2] == SHAPE
            and all(type(v) is int for v in row) and 0 < row[3] <= row[2] for row in rows),
            "Wrong SnapKV paired measurements")
    reductions = [(snapkv - fused) / snapkv for _, _, snapkv, fused in rows]
    passed = all(5 * (snapkv - fused) >= snapkv for _, _, snapkv, fused in rows)
    return {"reductions": reductions, "passed": passed}


def capacity_result(evidence):
    arms = evidence["arms"]
    require(arms.keys() == CAPACITY_BUDGET_BYTES.keys(), "Wrong 72B capacity arms")
    layers, _, _ = KV_GEOMETRY[ADDENDUM]
    tp = 4
    sizes = kv_bytes(ADDENDUM)
    active = (LIVE_TOKENS + BLOCK - 1) // BLOCK
    for name, arm in arms.items():
        for field, count in (("effective_kv_bytes", 2), ("page_bytes_by_rank", tp),
                             ("pool_reserved_bytes_by_rank", tp)):
            require(len(arm[field]) == count and all(type(v) is int and v > 0 for v in arm[field]),
                    f"Wrong 72B capacity coverage for {field}")
        mode = name.split("-")[0]
        width = sizes[f"{mode}_page"] // tp
        require(arm["page_bytes_by_rank"] == [width] * tp
                and arm["effective_kv_bytes"] == [sizes[mode]] * 2,
                f"Wrong 72B KV accounting in {name}")
        # IQ reserves page zero. The allocator may pad the storage to 4 KiB.
        required = active + 1 if mode == "fused" else active
        for rank, pool in enumerate(arm["pool_reserved_bytes_by_rank"]):
            require(pool <= CAPACITY_BUDGET_BYTES[name],
                    f"72B KV pool exceeds budget in {name} on rank {rank}")
            pages, padding = divmod(pool, layers * width)
            require(pages >= required and padding in (0, (-pages * layers * width) % 4096),
                    f"Invalid 72B KV capacity in {name} on rank {rank}")
    baseline = arms["bf16-32k"]["effective_kv_bytes"]
    fused = arms["fused-32k"]["effective_kv_bytes"]
    correct = all(arm["hits"] == 2 and arm["formal_shapes"] == [SHAPE, SHAPE] for arm in arms.values())
    same_pool_outputs = evidence["matching_fused_sequences"]
    return {"requests": evidence["requests"], "matching_fused_sequences": same_pool_outputs,
            "kv_reduction_vs_bf16": [1 - b / a for a, b in zip(baseline, fused, strict=True)],
            "passed": correct and evidence["requests"] == 9 and same_pool_outputs == 2}


def recompute(evidence):
    require(evidence["schema"] == 1, "Unknown evidence schema")
    require(evidence["models"].keys() == TRIALS.keys(), "Wrong delivery model coverage")
    models = {}
    for name, data in evidence["models"].items():
        require(data["math"].keys() == MATH_CASES.keys(), f"Wrong math tasks for {name}")
        require(("capacity" in data) == (name == ADDENDUM), f"Wrong capacity coverage for {name}")
        math = {task: math_result(data["math"][task], size) for task, size in MATH_CASES.items()}
        ruler = ruler_result(data["ruler"])
        latency = latency_result(data["e2e"])
        space = space_result(data["snapkv"])
        sizes = kv_bytes(name)
        require(all(row[2:] == [sizes["snapkv"], sizes["fused"]] for row in data["snapkv"]["requests"]),
                f"Incorrect SnapKV or InQuant effective bytes for {name}")
        capacity = capacity_result(data["capacity"]) if name == ADDENDUM else {"passed": latency["input_32k_passed"]}
        cells = {task: item["passed"] for task, item in math.items()}
        cells.update(ruler_32k=ruler["passed"], input_32k=capacity["passed"],
                     kvpress_space=space["passed"])
        models[name] = {"cells": cells, "math": math, "ruler": ruler, "latency": latency,
                        "space": space, "capacity": capacity}
    primary = [name for name in models if name != ADDENDUM]
    groups = {"primary": primary, "core": CORE, "72b": [ADDENDUM]}
    totals = {group: {"passed": sum(sum(models[name]["cells"].values()) for name in names),
                      "total": sum(len(models[name]["cells"]) for name in names)}
              for group, names in groups.items()}
    acceptance = {
        "primary_passed": 5 * totals["primary"]["passed"] >= 4 * totals["primary"]["total"]
                          and totals["core"]["passed"] == totals["core"]["total"],
        "72b_all_cells_passed": totals["72b"]["passed"] == totals["72b"]["total"],
    }
    return {"totals": totals, "acceptance": acceptance, "models": models,
            "parity_diagnostics": parity_results(evidence["parity_diagnostics"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="Also require both acceptance groups and valid 32K timing inputs")
    args = parser.parse_args()
    report = recompute(json.loads(EVIDENCE.read_bytes(), object_pairs_hook=unique_fields))
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.check:
        # A 72B capacity pass does not establish validity of its separate timing run.
        valid_inputs = all(model["latency"]["input_32k_passed"] for model in report["models"].values())
        if not all(report["acceptance"].values()) or not valid_inputs:
            raise SystemExit("Delivery acceptance or 32K request validation failed")


if __name__ == "__main__":
    main()
