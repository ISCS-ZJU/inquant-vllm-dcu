"""Check the historical DCU archive using its recorded grades (GSM8K: gsm_exact).

Require at least 20/25 primary cells, all 15 core cells and all five 72B cells.
For release results run recompute_delivery.py --check.
"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import isclose
import os
from pathlib import Path
import re
from statistics import mean, median
from zipfile import ZipFile


PROJECT = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = PROJECT / "outputs/vllm_v2/dcu-discovery"
RELEASE_RECORD = Path(__file__).resolve().parents[1] / "evidence/release.json"
RELEASE = "p5-delivery-2026-12-07"
FOLLOW_ON = "p3-follow-on-2026-12-04"
SNAPKV = "p3-snapkv-2026-12-06"
STAGE = "stage-evidence-2026-12-07"
P6 = "p6-qwen25-72b-2026-12-07"
P6_CELLS = {"gsm8k": "gsm8k", "math500": "math500", "ruler_32k": "ruler", "input_32k": "capacity",
            "kvpress_space": "snapkv"}
SIZES = {"gsm8k": 1319, "math500": 500}
ARCHIVE_GRADING = {"gsm8k": "gsm_exact", "math500": "math_verify==0.8.0", "ruler": "ruler_v1"}
CORE_MODELS = {"Qwen2.5-7B-Instruct", "Qwen2.5-32B-Instruct", "Qwen3-32B"}
MODEL_NAMES = CORE_MODELS | {"Qwen3-8B", "Qwen3-14B"}


def load(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    signature = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            signature.update(block)
    return signature.hexdigest()


def verify_release(root):
    release = root / RELEASE
    lock = load(release / "delivery-manifest.json")
    source = release / "source.zip"
    require(digest(source) == lock["source_zip_sha256"], "Frozen source hash changed")
    wheels = lock["wheels_sha256"]
    require(len(wheels) == 2, "Incomplete frozen wheel set")
    for wheel, signature in wheels.items():
        require(digest(release / "wheels" / wheel) == signature, f"Frozen wheel hash changed: {wheel}")
    with ZipFile(source) as archive:
        tree = archive.read("source-tree.sha256")
        runtime = archive.read("inquant/extensions/vllm_v2/runtime-lock.json")
        require(sha256(tree).hexdigest() == lock["source_tree_sha256"]
                and sha256(runtime).hexdigest() == lock["runtime_lock_sha256"], "Frozen source manifests changed")
        for row in tree.decode().splitlines():
            expected, name = row.split("  ", 1)
            require(sha256(archive.read(name)).hexdigest() == expected, f"Frozen source member changed: {name}")
    for name, case in lock["evaluation_bundles"].items():
        bundle = root / name
        require(digest(bundle) == case["bundle_sha256"], f"Case bundle changed: {name}")
        with ZipFile(bundle) as archive:
            require(sha256(archive.read("source.zip")).hexdigest() == case["source_sha256"]
                    and sha256(archive.read("weights.sha256")).hexdigest() == case["weights_manifest_sha256"],
                    f"Case source or weights changed: {name}")
            for wheel, signature in wheels.items():
                require(sha256(archive.read("wheels/" + wheel)).hexdigest() == signature,
                        f"Case wheel changed: {name}")
    return {"manifest": f"{RELEASE}/delivery-manifest.json", "source_sha256": lock["source_zip_sha256"],
            "wheels_sha256": wheels, "verified_case_bundles": len(lock["evaluation_bundles"])}


def verify_math(root):
    folders = ("p3-math-q25-32b-full-2026-12-04", "p3-math-parallel-2026-12-04", FOLLOW_ON)
    by_model = defaultdict(dict)
    archives = {}
    for folder in folders:
        for path in sorted((root / folder).rglob("derived-final-*/summary.json")):
            summary = load(path)
            expected = summary["archive_sha256"]
            archive = path.parents[1] / f"final-{expected[:12]}-evidence.tar.gz"
            require(digest(archive) == expected, f"Math archive changed: {archive.name}")
            archives[archive.relative_to(root).as_posix()] = expected
            requests = 0
            for task in summary["tasks"]:
                grades = path.parent / f"quality-{task}.json"
                data = load(grades)
                require(data.get("grading") == ARCHIVE_GRADING[task], f"Unexpected archived grader: {grades}")
                rows = data["paired_results"]
                model = data["model"]
                count = SIZES[task]
                require(data["whole_math_test_split"] and len(rows) == count
                        and len({row["id"] for row in rows}) == count and task not in by_model[model],
                        f"Incomplete or duplicate math evidence: {model} {task}")
                native, fused = ([row[mode]["score"] for row in rows] for mode in ("native", "candidate"))
                require(set(native + fused) <= {0, 1}, f"Unexpected math score: {model} {task}")
                field = data["groups"][task]
                require(isclose(mean(native), field["native_score"]) and isclose(mean(fused), field["candidate_score"]),
                        f"Math count does not reproduce the archived score: {model} {task}")
                by_model[model][task] = {"pairs": count, "bf16_correct": int(sum(native)),
                                         "fused_correct": int(sum(fused)),
                                         "passed": mean(native) - mean(fused) <= 0.03 + 1e-12,
                                         "judgements": grades.relative_to(root).as_posix()}
                requests += len(rows) * 2
            require(requests == summary["verified_requests"] == summary["expected_requests"],
                    f"Math request count differs: {path}")
    require(set(by_model) == MODEL_NAMES and all(set(tasks) == SIZES.keys() for tasks in by_model.values()),
            "Incomplete five-model math matrix")
    return by_model, archives


def verify_ruler(root, score_rows):
    original = load(root / FOLLOW_ON / "ruler-formal-aggregate.json")["models"]
    require(original.keys() == score_rows.keys(), "Incomplete numeric RULER matrix")
    models = {}
    for label, row in score_rows.items():
        expected = original[label]
        require(all(row[field] == expected[field] for field in ("archive_sha256", "model", "scores", "paired_examples")),
                f"RULER replay differs: {label}")
        require(set(row["per_item_scores"]) == {"32768/niah_multikey_1", "32768/vt"}, f"Wrong RULER tasks: {label}")
        tasks = []
        for task, pairs in row["per_item_scores"].items():
            require(len(pairs) == 500 and all(len(p) == 2 and all(0 <= v <= 1 for v in p) for p in pairs),
                    f"Invalid RULER scores: {label} {task}")
            native, fused = map(mean, zip(*pairs))
            stored = expected["scores"][task]
            require(isclose(native, stored["native_score"]) and isclose(fused, stored["candidate_score"]),
                    f"RULER task score differs: {label} {task}")
            tasks.append((native, fused))
        native, fused = map(mean, zip(*tasks))
        models[row["model"]] = {"pairs": 1000, "bf16_score": native, "fused_score": fused,
                                "archive_sha256": expected["archive_sha256"], "passed": native - fused <= 0.03 + 1e-12}
    require(models.keys() == MODEL_NAMES, "Unexpected five-model RULER coverage")
    return models


def verify_e2e(root, numeric):
    results = {}
    for path in sorted((root / FOLLOW_ON).glob("e2e-formal-*/formal-e2e-summary.json")):
        summary = load(path)
        label = path.parent.name
        evidence = numeric[label]
        require(evidence["archive_sha256"] == summary["archive_sha256"], f"Formal latency archive differs: {label}")
        arms = evidence["measurements"]
        require(set(arms) == {f"round{r}-{arm}.json" for r in (1, 2) for arm in ("bf16", "fused")},
                f"Incomplete formal latency arms: {label}")
        capacity = True
        require([row["round"] for row in summary["rounds"]] == [1, 2], f"Unexpected timing rounds: {label}")
        rounds = []
        for row in summary["rounds"]:
            frame = row["round"]
            medians = {}
            for name in ("bf16", "fused"):
                samples = arms[f"round{frame}-{name}.json"]
                rows = samples["requests"]
                require(samples["warmups"] == 2 and len(rows) == 5 and len(samples["fields"]) == 6
                        and samples["fields"] == ["prompt_tokens", "output_tokens", "correct", "ttft_s", "mean_decode_s", "e2e_s"],
                        f"Wrong formal latency protocol: {label}")
                capacity = capacity and all(r[:2] == [32640, 128] for r in rows)
                medians[name] = median(r[5] for r in rows)
                require(sum(r[2] for r in rows) == row[f"{name}_hits"] == 5
                        and isclose(medians[name], row[f"{name}_median_e2e_s"]),
                        f"Formal timing cannot be replayed: {label}")
            ratio = medians["fused"] / medians["bf16"]
            require(isclose(ratio, row["fused_to_bf16_e2e"]), f"Formal timing ratio differs: {label}")
            rounds.append({"median_seconds": medians, "fused_over_bf16": ratio})
        require(summary["requests"] == 28,
                f"Formal timing summary differs: {label}")
        results[summary["model"]] = {"requests": 28, "ratios": [row["fused_over_bf16"] for row in rounds],
                                     "rounds": rounds, "input_32k_passed": capacity,
                                     "summary": path.relative_to(root).as_posix()}
    require(results.keys() == MODEL_NAMES, "Incomplete formal latency matrix")
    return results


def verify_snapkv(root):
    results = {}
    for path in sorted((root / SNAPKV).glob("snapkv-*-formal-*/snapkv-aggregate.json")):
        summary = load(path)
        rows = summary["results"]
        require(len(rows) == summary["requests"] == 2, "Incomplete SnapKV comparison: " + path.parent.name)
        reductions = []
        for row in rows:
            require(row["input_tokens"] == 32640 and row["output_tokens"] == 128
                    and row["snapkv_prefill_tokens"] * 2 == row["input_tokens"] and row["snapkv_hit"],
                    f"SnapKV budget or request differs: {path.parent.name}")
            reduction = 1 - row["v2_fused"]["effective_kv_bytes"] / row["snapkv_final_effective_bytes"]
            require(isclose(reduction, row["effective_kv_reduction_vs_snapkv"]), f"SnapKV ledger differs: {path.parent.name}")
            reductions.append(reduction)
        results[summary["model"]] = {"requests": 2, "reductions": reductions, "passed": min(reductions) >= 0.20,
                                     "summary": path.relative_to(root).as_posix()}
    require(results.keys() == MODEL_NAMES, "Incomplete SnapKV matrix")
    return results


def verify_remote(root, numeric):
    stage = root / STAGE
    cases = load(stage / "remote-cases.json")
    receipts = load(stage / "remote-archives.json")
    require(cases.keys() == receipts.keys() and cases.keys() <= numeric.keys(), "Missing server archive receipts")
    for label, row in cases.items():
        receipt = receipts[label]
        expected = row.get("expected_archive_sha256") or receipt["sha256"]
        proof = numeric[label]
        require(receipt["sha256"] == proof["archive_sha256"] == expected
                and receipt["bytes"] == proof["archive_bytes"] and proof["members"],
                f"Archive receipt differs: {label}")
        bundle = proof["members"].get("input-bundle.sha256")
        if bundle is not None:
            require(bundle["value"] == row["bundle_sha256"], f"Server case changed: {label}")
        else:
            require(row["expected_archive_sha256"], f"No bundle fingerprint for server case: {label}")
    return {"server_originals_verified": len(cases), "server_original_bytes": sum(r["bytes"] for r in receipts.values()),
            "manifest": f"{STAGE}/remote-archives.json", "numeric_records": f"{STAGE}/numeric-archives.json"}


def check_72b_case(path, stage, release, weights_signature):
    report = load(path)
    require(report.get("archive_path"), f"Missing 72B archive path for {stage}")
    candidate = load(path.parent / "candidate.json")
    bundle = path.parent / "bundle.zip"
    require(report["model"] == candidate["model"] == "Qwen2.5-72B-Instruct"
            and report["revision"] == candidate["revision"] == "495f39366efef23836d0cfae4fbe635880d2be31"
            and report["stage"] == candidate["stage"] == stage
            and report["requests"] == candidate["expected_requests"]
            and digest(bundle) == report["bundle_sha256"] == candidate["bundle_sha256"]
            and report["exit_code"] == 0 and not report["oom_killed"] and report["archive_bytes"] > 0
            and re.fullmatch(r"[0-9a-f]{64}", report["archive_sha256"]),
            f"Invalid 72B run identity: {path.parent.name}")
    inputs = candidate["inputs_sha256"]
    with ZipFile(bundle) as archive:
        require(sha256(archive.read("weights.sha256")).hexdigest() == weights_signature == inputs["weights.sha256"],
                f"72B weight inventory differs: {stage}")
        if stage != "snapkv":
            require(report["four_ranks_verified"] and report["devices"] == candidate["devices"]
                    and len(candidate["devices"]) == 4
                    and sha256(archive.read("source.zip")).hexdigest() == candidate["source_sha256"] == release["source_sha256"]
                    and all(sha256(archive.read(f"wheels/{wheel}")).hexdigest() == inputs.get(f"wheels/{wheel}") == signature
                            for wheel, signature in release["wheels_sha256"].items()), f"Invalid 72B TP4 runtime: {stage}")
    return report


def verify_72b_workload(report, stages, input_tokens, output_tokens, measured):
    arms = report["arms"]
    require(set(arms) == set(stages), f"Incomplete 72B arms: {report['stage']}")
    prompts = None
    for arm in arms.values():
        rows = arm["measurements"]
        require(len(rows) == arm["requests"] == measured and sum(row["correct"] for row in rows) == arm["hits"],
                "Incorrect 72B request or hit count")
        require(all(row["prompt_tokens"] == input_tokens and row["output_tokens"] == output_tokens
                    and len(row["output_token_ids"]) == output_tokens for row in rows), "Changed 72B workload length")
        hashes = [row["prompt_sha256"] for row in rows]
        if prompts is None:
            prompts = hashes
        require(hashes == prompts, "The 72B arms were given different inputs")
        effective = [sum(rank["effective_kv_bytes"] for rank in row["memory_by_rank"]) for row in rows]
        require(effective == arm["effective_kv_bytes"] and all(len(row["memory_by_rank"]) == 4 for row in rows),
                "The 72B per-rank KV sums differ")
    first, second = (arms[label]["measurements"] for label in report["compared_output_paths"])
    comparisons = report["output_token_differences"]
    for a, b, recorded in zip(first, second, comparisons, strict=True):
        positions = [i for i, (left, right) in enumerate(zip(a["output_token_ids"], b["output_token_ids"], strict=True), 1)
                     if left != right]
        require(recorded["different_positions"] == positions and recorded["differing_output_tokens"] == len(positions),
                "72B token differences do not reproduce")
    require(report["matching_token_sequences"] == sum(not row["different_positions"] for row in comparisons),
            "The 72B output sequence agreement count differs")
    return arms


def verify_72b_quality(report):
    stage = report["stage"]
    require(report.get("grading") == ARCHIVE_GRADING[stage], f"Unexpected 72B archived grader: {stage}")
    groups = defaultdict(list)
    pairs = report["paired_results"]
    require(len(pairs) == report["paired_examples"] == (1000 if stage == "ruler" else SIZES[stage])
            and len({row["id"] for row in pairs}) == len(pairs), f"Incomplete 72B quality coverage: {stage}")
    for row in pairs:
        name = "/".join(row["id"].split("/", 2)[:2]) if stage == "ruler" else stage
        groups[name].append((row["native"]["score"], row["candidate"]["score"]))
    if stage == "ruler":
        require(set(groups) == {"32768/niah_multikey_1", "32768/vt"} and all(len(rows) == 500 for rows in groups.values()),
                "Incomplete 72B RULER task coverage")
    scores = {}
    for name, rows in groups.items():
        native, fused = map(mean, zip(*rows))
        recorded = report["groups"][name]
        require(recorded["n"] == len(rows) and isclose(native, recorded["native_score"])
                and isclose(fused, recorded["candidate_score"]) and isclose(100 * (native - fused), recorded["loss_pp"], abs_tol=1e-10),
                f"72B scores differ: {name}")
        scores[name] = {"native": native, "fused": fused, "n": len(rows)}
    native = mean(row["native"] for row in scores.values())
    fused = mean(row["fused"] for row in scores.values())
    passed = native - fused <= 0.03 + 1e-12
    require(report["passes"] == passed, f"72B verdict differs: {stage}")
    return {"passed": passed, "loss_pp": 100 * (native - fused), "scores": scores}


def released_72b_summaries(root):
    # Trial runs may share a stage name with the measured run.
    inputs = load(RELEASE_RECORD)["inputs"]
    paths = {}
    for stage in ("recheck", "capacity", "e2e", "snapkv", "gsm8k", "math500", "ruler"):
        pattern = rf"{P6}/q25-72b-{stage}-c[1-8]{{4}}/summary\.json"
        names = [name for name in inputs if re.fullmatch(pattern, name)]
        require(len(names) == 1, f"Expected one released 72B report for {stage}")
        name, = names
        path = root / name
        require(path.is_file(), f"Missing 72B report for {stage}")
        require(digest(path) == inputs[name], f"Changed 72B report for {stage}")
        paths[stage] = path
    return paths


def verify_72b_addendum(root, release, weights_signature):
    results = {}
    for stage, path in released_72b_summaries(root).items():
        report = check_72b_case(path, stage, release, weights_signature)
        result = {"summary": path.relative_to(root).as_posix(), "archive_sha256": report["archive_sha256"],
                  "archive_path": report["archive_path"], "archive_bytes": report["archive_bytes"],
                  "bundle_sha256": report["bundle_sha256"], "requests": report["requests"]}
        if stage == "recheck":
            arms = verify_72b_workload(report, ("reference", "fused"), 255, 32, 4)
            target = report["target_recheck"]
            for mode, arm in arms.items():
                repeated = arm["measurements"][1:]
                proof = target["arms"][mode]
                require(all(row["passkey"] == 31957 and row["prompt_sha256"] == target["prompt_sha256"] for row in repeated)
                        and sum(row["correct"] for row in repeated) == proof["target_hits"]
                        and sum(row["output_token_ids"] == repeated[0]["output_token_ids"] for row in repeated)
                        == proof["matches_first_target"], "The repeated 72B sample differs")
            result["target_differences"] = report["output_token_differences"][1:]
        elif stage == "capacity":
            arms = verify_72b_workload(report, ("bf16-32k", "fused-32k", "fused-small-32k"), 32640, 128, 2)
            result.update(passed=report["requests"] == 9 and all(arm["hits"] == 2 for arm in arms.values())
                          and report["matching_token_sequences"] == 2,
                          effective_kv_bytes={name: arm["effective_kv_bytes"] for name, arm in arms.items()},
                          matching_fused_sequences=report["matching_token_sequences"])
        elif stage == "e2e":
            labels = [f"round{number}-{mode}" for number in (1, 2) for mode in ("bf16", "fused")]
            arms = verify_72b_workload(report, labels, 32640, 128, 5)
            medians = {name: median(row["e2e_s"] for row in arm["measurements"]) for name, arm in arms.items()}
            ratios = [medians[f"round{number}-fused"] / medians[f"round{number}-bf16"] for number in (1, 2)]
            latency = report["latency"]
            require(latency["exclusive_node_checked"] and [row["round"] for row in latency["rounds"]] == [1, 2],
                    "72B timing protocol differs")
            for ratio, row in zip(ratios, latency["rounds"], strict=True):
                number = row["round"]
                require(isclose(ratio, row["fused_over_bf16"])
                        and all(isclose(medians[f"round{number}-{mode}"], row[f"{mode}_median_s"])
                                for mode in ("bf16", "fused")), "72B timing values differ")
            result.update(ratios=ratios, median_seconds=medians)
        elif stage == "snapkv":
            require(report["four_devices_verified"] and report["software"]["kvpress"] == "0.2.0"
                    and report["reference_archive_sha256"] == results["capacity"]["archive_sha256"],
                    "72B SnapKV pairing differs from the measured 32K capacity run")
            rows = report["results"]
            ratios = [1 - row["v2_fused"]["effective_kv_bytes"] / row["snapkv_final_effective_bytes"] for row in rows]
            require(len(rows) == 2 and all(isclose(ratio, row["effective_kv_reduction_vs_snapkv"])
                    for ratio, row in zip(ratios, rows, strict=True)), "72B SnapKV effective KV savings differ")
            result.update(reductions=ratios, passed=all(ratio >= 0.20 for ratio in ratios))
        else:
            result.update(verify_72b_quality(report))
        results[stage] = result
    return results


def verify_smoke(root, numeric, release):
    model = root / P6
    weights = load(model / "weights-ready.json")
    smoke_path = model / "q25-72b-smoke-c1234/summary.json"
    smoke = load(smoke_path)
    require(weights["shards"] == weights["local_shards"] + weights["project_shards"] == 37
            and digest(model / "weights.sha256") == weights["weights_manifest_sha256"], "72B weight manifest changed")
    partial = numeric["q25-72b-smoke-c1234"]
    require(smoke["four_ranks_verified"] and len(smoke["devices"]) == 4 and smoke["requests"] == 12
            and smoke["archive_sha256"] == partial["archive_sha256"], "Invalid 72B proof")
    for mode, arm in smoke["arms"].items():
        sample = partial["measurements"][f"{mode}.json"]
        require(sample["warmups"] == 1 and len(sample["requests"]) == 2 and all(r[:2] == [255, 32] for r in sample["requests"])
                and sum(r[2] for r in sample["requests"]) == arm["hits"] == 2, f"72B short case does not reproduce: {mode}")
    differences = smoke["output_token_differences"]
    require(len(differences) == 2 and sum(row["differing_output_tokens"] == 0 for row in differences)
            == smoke["matching_token_sequences"], "72B token agreement count differs")
    additional = verify_72b_addendum(root, release, weights["weights_manifest_sha256"])
    acceptance = {cell: additional[stage]["passed"] for cell, stage in P6_CELLS.items()}
    return {"verified_weights": 37, "requests": 12, "smoke_summary": smoke_path.relative_to(root).as_posix(),
            "matching_token_sequences": smoke["matching_token_sequences"], "output_token_differences": differences,
            "capacity_summary_present": "capacity" in additional,
            "additional_results": additional, "acceptance": acceptance}


def verify(root):
    numeric = load(root / STAGE / "numeric-archives.json")
    scores = load(root / STAGE / "ruler-item-scores.json")
    release = verify_release(root)
    math, math_archives = verify_math(root)
    ruler = verify_ruler(root, scores)
    e2e = verify_e2e(root, numeric)
    space = verify_snapkv(root)
    matrix = {}
    for model in sorted(MODEL_NAMES):
        cells = {task: math[model][task]["passed"] for task in SIZES}
        cells.update({"ruler_32k": ruler[model]["passed"], "input_32k": e2e[model]["input_32k_passed"],
                      "kvpress_space": space[model]["passed"]})
        matrix[model] = cells
    return {"scope": "historical_archive", "grading": ARCHIVE_GRADING,
            "release_check": "recompute_delivery.py --check",
            "release": release, "math": math, "math_raw_archives": math_archives,
            "ruler": ruler, "formal_latency": e2e, "snapkv": space,
            "matrix": matrix, "formal_cells_passed": sum(sum(c.values()) for c in matrix.values()),
            "formal_cells_total": sum(len(c) for c in matrix.values()),
            "core_cells_passed": sum(sum(matrix[m].values()) for m in CORE_MODELS),
            "core_cells_total": sum(len(matrix[m]) for m in CORE_MODELS),
            "retained_server_evidence": verify_remote(root, numeric), "qwen25_72b": verify_smoke(root, numeric, release)}


def snapshot(root, inventory):
    excluded = {"__pycache__", ".pytest_cache", ".git", "site-packages", "build", "dist"}
    target = inventory.resolve()
    records = []
    archive_count = size = 0
    for base, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in excluded and not d.endswith(".egg-info"))
        for name in sorted(names):
            path = Path(base) / name
            if path == target or path.name == "stage-verification.json" or path.is_symlink():
                continue
            if path.suffix in (".pyc", ".part", ".partial") or name in ("ready", "closed"):
                continue
            records.append(f"{digest(path)}  {path.relative_to(root).as_posix()}\n")
            archive_count += name.endswith((".tar.gz", ".tgz"))
            size += path.stat().st_size
    inventory.write_bytes("".join(records).encode())
    return {"files": len(records), "archive_files": archive_count, "bytes": size, "sha256": digest(inventory)}


def verify_inventory(root, inventory):
    seen = set()
    checked_dirs = set()
    report = inventory.parent / "stage-verification.json"
    lock = load(report).get("inventory") if report.is_file() else None
    if lock is not None:
        require(digest(inventory) == lock["sha256"], "The local evidence inventory has changed")
    for row in inventory.read_text(encoding="utf-8").splitlines():
        expected, name = row.split("  ", 1)
        relative = Path(name)
        item = root / name
        require(not relative.is_absolute() and not relative.drive and ".." not in relative.parts
                and name not in seen and item.is_file() and not item.is_symlink(),
                f"Missing or invalid inventory entry: {name}")
        if item.parent not in checked_dirs:
            require(item.parent.resolve().is_relative_to(root), f"Inventory directory is outside the evidence root: {name}")
            checked_dirs.add(item.parent)
        require(digest(item) == expected, f"File changed since the inventory was written: {name}")
        seen.add(name)
    require(seen and (lock is None or len(seen) == lock["files"]), "Incomplete local evidence inventory")
    return len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--write-report", type=Path)
    inventory = parser.add_mutually_exclusive_group()
    inventory.add_argument("--write-inventory", type=Path)
    inventory.add_argument("--check-inventory", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        parser.error(f"Experiment archive not found at {root}. Supply --root for the full archive, "
                     "or run recompute_delivery.py --check for the numeric evidence shipped with the repository.")
    try:
        report = verify(root)
        acceptance = report["qwen25_72b"]["acceptance"]
        require(isinstance(acceptance, dict) and acceptance.keys() == P6_CELLS.keys()
                and all(isinstance(value, bool) for value in acceptance.values()),
                "Incomplete or invalid 72B acceptance results")
        primary, core = report["formal_cells_passed"], report["core_cells_passed"]
        require(report["formal_cells_total"] == 25 and report["core_cells_total"] == 15
                and type(primary) is int and type(core) is int
                and 0 <= core <= 15 and 0 <= primary - core <= 10,
                "Incomplete or invalid primary or core results")
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"Evidence verification failed: {error}\n")
    if args.write_inventory:
        report["inventory"] = snapshot(root, args.write_inventory)
    if args.check_inventory:
        report["inventory_files_verified"] = verify_inventory(root, args.check_inventory)
    data = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    if args.write_report:
        args.write_report.write_bytes(data)
    print(data.decode(), end="")
    failed = [name for name, passed in acceptance.items() if not passed]
    failures = []
    if primary < 20 or core != 15:
        failures.append(f"Historical acceptance failed: primary {primary}/25 (need 20), core {core}/15 (need 15)")
    if failed:
        failures.append(f"72B acceptance failed: {', '.join(failed)}")
    if failures:
        parser.exit(1, "\n".join(failures) + "\n")


if __name__ == "__main__":
    main()
