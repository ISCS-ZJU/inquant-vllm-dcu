"""Recompute delivery metrics from the repository's numeric evidence with Python alone."""

import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median


EVIDENCE = Path(__file__).resolve().parents[1] / "evidence" / "measurements.json"
CORE = ("Qwen2.5-7B-Instruct", "Qwen2.5-32B-Instruct", "Qwen3-32B")
ADDENDUM = "Qwen2.5-72B-Instruct"
MATH_CASES = {"gsm8k": 1319, "math500": 500}
RULER_TASKS = {"niah_multikey_1", "vt"}
MODES = ("bf16", "fused")
SHAPE = [32640, 128]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def math_result(scores, size):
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
    for name, rows in tasks.items():
        require(len(rows) == 500 and all(len(row) == 2 and all(0 <= v <= 1 for v in row) for row in rows),
                f"Wrong RULER score coverage for {name}")
        results[name] = dict(zip(MODES, map(mean, zip(*rows, strict=True)), strict=True))
    scores = {mode: mean(result[mode] for result in results.values()) for mode in MODES}
    loss = (scores["bf16"] - scores["fused"]) * 100
    return {**scores, "tasks": results, "pairs": 1000, "loss_pp": loss, "passed": loss <= 3}


def latency_result(evidence):
    inputs_valid = True
    rounds = []
    for number in (1, 2):
        medians = {}
        for mode in MODES:
            arm = evidence["arms"][f"round{number}-{mode}"]
            rows = arm["requests"]
            require(arm["warmups"] == 2 and len(rows) == 5 and all(row[3] > 0 for row in rows),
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
                and isinstance(row[2], bool) and isfinite(row[3]) and row[3] > 0 for row in rows),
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
    results = {}
    for name, row in diagnostics.items():
        ratio, delta = row["candidate_to_bf16_e2e"], row["candidate_e2e_delta_s"]
        medians = row.get("median_seconds")
        if medians is not None:
            bf16, candidate = medians["bf16"], medians["candidate"]
            require(bf16 > 0 and candidate > 0 and isclose(candidate / bf16, ratio)
                    and isclose(candidate - bf16, delta, abs_tol=1e-12),
                    f"Candidate latency data differs for {name}")
            ratio, delta = candidate / bf16, candidate - bf16
        results[name] = {"trial": row["trial"], "median_seconds": medians,
                         "candidate_to_bf16_e2e": ratio, "candidate_e2e_delta_s": delta,
                         "relative_e2e_change_pct": 100 * (ratio - 1)}
        if "followup" in row:
            results[name]["followup"] = followup_result(row["followup"], medians)
    return results


def space_result(evidence):
    rows = evidence["requests"]
    require(len(rows) == 2 and all(row[:2] == SHAPE and 0 < row[3] <= row[2] for row in rows),
            "Wrong SnapKV paired measurements")
    reductions = [1 - fused / snapkv for _, _, snapkv, fused in rows]
    return {"reductions": reductions, "passed": all(value >= 0.20 for value in reductions)}


def capacity_result(evidence):
    arms = evidence["arms"]
    require(arms.keys() == {"bf16-32k", "fused-32k", "fused-small-32k"}, "Missing a 72B capacity arm")
    baseline = arms["bf16-32k"]["effective_kv_bytes"]
    fused = arms["fused-32k"]["effective_kv_bytes"]
    correct = all(arm["hits"] == 2 and arm["formal_shapes"] == [SHAPE, SHAPE] for arm in arms.values())
    same_pool_outputs = evidence["matching_fused_sequences"]
    return {"requests": evidence["requests"], "matching_fused_sequences": same_pool_outputs,
            "kv_reduction_vs_bf16": [1 - b / a for a, b in zip(baseline, fused, strict=True)],
            "passed": correct and evidence["requests"] == 9 and same_pool_outputs == 2}


def recompute(evidence):
    require(evidence["schema"] == 1, "Unknown evidence schema")
    models = {}
    for name, data in evidence["models"].items():
        math = {task: math_result(data["math"][task], size) for task, size in MATH_CASES.items()}
        ruler = ruler_result(data["ruler"])
        latency = latency_result(data["e2e"])
        space = space_result(data["snapkv"])
        capacity = capacity_result(data["capacity"]) if name == ADDENDUM else {"passed": latency["input_32k_passed"]}
        cells = {task: item["passed"] for task, item in math.items()}
        cells.update(ruler_32k=ruler["passed"], input_32k=capacity["passed"],
                     kvpress_space=space["passed"])
        models[name] = {"cells": cells, "math": math, "ruler": ruler, "latency": latency,
                        "space": space, "capacity": capacity}
    primary = [name for name in models if name != ADDENDUM]
    require(len(primary) == 5 and all(name in primary for name in CORE), "Incomplete primary matrix")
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
            "parity_diagnostics": parity_results(evidence.get("parity_diagnostics", {}))}


if __name__ == "__main__":
    print(json.dumps(recompute(json.loads(EVIDENCE.read_bytes())), indent=2))
