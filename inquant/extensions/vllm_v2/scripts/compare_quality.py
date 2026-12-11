"""Score paired V2 quality shards and keep complete and diagnostic coverage explicit."""
import argparse
from collections import defaultdict
from importlib.metadata import version
import json
from pathlib import Path
import random
from statistics import mean
import subprocess
import sys

from inquant.benchmarks import ruler_score
from inquant.evaluation import gsm_number, last_boxed

from prepare_quality import digest, validate_prepared
from run_quality import record_matches
from run_validation import write_result


def load_arm(paths, prepared_sha, cases, modes):
    header = workers = None
    records = {}
    for path in paths:
        shard = json.loads(path.read_bytes())
        cfg = shard["header"].copy()
        start, stop = cfg.pop("slice")
        placement = [(row["device"], row["worker"], row["pool_pages"], row["pool_reserved_bytes"])
                     for row in shard["cache_by_rank"]]
        if (cfg["mode"] not in modes or cfg["prepared_sha256"] != prepared_sha
                or not 0 <= start < stop <= len(cases) or len(placement) != cfg["tensor_parallel_size"]
                or not all(row[0] and row[1].startswith("vllm_hcu.") for row in placement)
                or (header is not None and (cfg != header or placement != workers))):
            raise ValueError(f"Unexpected or incompatible shard: {path}")
        selected = shard["records"]
        if [row["slot"] for row in selected] != list(range(start, stop)):
            raise ValueError(f"Incomplete shard: {path}")
        for record in selected:
            index = record["slot"]
            if index in records or not record_matches(record, cases[index], index):
                raise ValueError(f"Unmatched or duplicate case at slot {index}")
            records[index] = record
        header, workers = cfg, placement
    return header, workers, records


def math500_scores(rows):
    from math_verify import LatexExtractionConfig, parse, verify

    if version("math-verify") != "0.8.0":
        raise ValueError("Use the frozen Math Verify 0.8.0 scorer")
    config = [LatexExtractionConfig()]
    result = []
    for row in rows:
        box = last_boxed(row["prediction"])
        target = parse("$" + row["answer"] + "$", extraction_config=config, parsing_timeout=None)
        if not target:
            raise ValueError(f"Unparseable official MATH-500 reference: {row['id']}")
        actual = parse("$" + box + "$", extraction_config=config, parsing_timeout=None) if box else []
        result.append({"score": float(bool(actual and verify(target, actual, timeout_seconds=None))),
                       "parse_failure": not actual})
    return result


def math500_batch(rows):
    try:
        result = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--math-worker"],
                                input=json.dumps(rows, ensure_ascii=False), capture_output=True, encoding="utf-8",
                                check=True, timeout=90)
    except subprocess.TimeoutExpired:
        if len(rows) == 1:
            return [{"score": 0.0, "parse_failure": True, "grader_timeout": True}]
        midpoint = len(rows) // 2
        return math500_batch(rows[:midpoint]) + math500_batch(rows[midpoint:])
    except subprocess.CalledProcessError as error:
        raise RuntimeError(error.stderr) from error
    return json.loads(result.stdout)


def score_records(dataset, cases, records):
    if dataset == "math500":
        rows = [{"id": case["id"], "answer": case["answer"], "prediction": record["prediction"]}
                for case, record in zip(cases, records, strict=True)]
        return [grade for i in range(0, len(rows), 20) for grade in math500_batch(rows[i:i + 20])]
    if dataset == "ruler_v1":
        return [{"score": ruler_score(row["prediction"], case["answer"], case["task"])}
                for case, row in zip(cases, records, strict=True)]
    grades = []
    for case, row in zip(cases, records, strict=True):
        gold, guess = gsm_number(case["answer"], gold=True), gsm_number(row["prediction"])
        if gold is None:
            raise ValueError(f"Unparseable official GSM8K reference: {case['id']}")
        grades.append({"score": float(guess is not None and guess == gold), "parse_failure": guess is None})
    return grades


def paired_summary(rows, repeats):
    baseline = mean(row["native"]["score"] for row in rows)
    candidate = mean(row["candidate"]["score"] for row in rows)
    loss = [row["native"]["score"] - row["candidate"]["score"] for row in rows]
    size = len(loss)
    interval = {}
    if repeats:
        rng = random.Random(741)
        resampled = sorted(sum(rng.choices(loss, k=size)) * (100 / size) for _ in range(repeats))
        interval["paired_loss_95_ci_pp"] = [resampled[int((repeats - 1) * q)] for q in (0.025, 0.975)]
    delta = mean(loss)
    return {"n": size, "native_score": baseline, "candidate_score": candidate, "loss_pp": 100 * delta,
            "relative_loss": delta / baseline if baseline else None, **interval,
            "native_wins": sum(value > 0 for value in loss), "ties": sum(value == 0 for value in loss),
            "candidate_wins": sum(value < 0 for value in loss), "within_draft_3pp": delta <= 0.03 + 1e-12}


def diagnostic(grade, row):
    return {**grade, "finish_reason": row["finish_reason"], "output_tokens": row["output_tokens"],
            "reached_token_cap": row["output_tokens"] == row["max_new_tokens"],
            "compressed_read_steps": row["compressed_read_steps"],
            "sealed_pages_by_rank": row.get("sealed_pages_by_rank")}


def compare(payload, baseline_paths, candidate_paths, allow_partial, repeats):
    data = json.loads(payload)
    validate_prepared(data)
    cases = data["samples"]
    signature = digest(payload)
    a, a_workers, native = load_arm(baseline_paths, signature, cases, {"bf16"})
    b, b_workers, candidate = load_arm(candidate_paths, signature, cases, {"uniform", "fused"})
    if ({key: value for key, value in a.items() if key not in ("mode", "value_group_size")}
            != {key: value for key, value in b.items() if key not in ("mode", "value_group_size")}
            or [row[:2] for row in a_workers] != [row[:2] for row in b_workers]
            or a["dataset"] != data["dataset"] or a["model"] != data["model"]):
        raise ValueError("The BF16 and compressed arms have different comparison protocols")
    if not native or native.keys() != candidate.keys() or (not allow_partial and len(native) != len(cases)):
        raise ValueError("Require matching complete cases or explicitly enable diagnostic partial coverage")
    indexes = sorted(native)
    dataset = data["dataset"]
    selected = [cases[i] for i in indexes]
    a_grades = score_records(dataset, selected, [native[i] for i in indexes])
    b_grades = score_records(dataset, selected, [candidate[i] for i in indexes])
    groups = defaultdict(list)
    comparisons = []
    for index, ga, gb in zip(indexes, a_grades, b_grades, strict=True):
        case = cases[index]
        result = {"id": case["id"], "prompt_sha256": case["prompt_sha256"], "input_tokens": len(case["input_ids"]),
                  "native": diagnostic(ga, native[index]), "candidate": diagnostic(gb, candidate[index])}
        group = f"{case['context_budget']}/{case['task']}" if dataset == "ruler_v1" else dataset
        groups[group].append(result)
        comparisons.append(result)
    scores = {name: paired_summary(rows, repeats) for name, rows in sorted(groups.items())}
    if dataset == "ruler_v1":
        for length in sorted({name.split("/", 1)[0] for name in groups}):
            tasks = [metric for name, metric in scores.items() if name.startswith(length + "/")]
            scores[f"{length}/task_macro"] = {"tasks": len(tasks), "native_score": mean(s["native_score"] for s in tasks),
                                            "candidate_score": mean(s["candidate_score"] for s in tasks),
                                            "loss_pp": mean(s["loss_pp"] for s in tasks)}
    timeouts = sum(g.get("grader_timeout", False) for g in a_grades + b_grades)
    return {"dataset": dataset, "grading": "ruler_v1" if dataset == "ruler_v1" else "gsm_exact" if dataset == "gsm8k" else "math_verify==0.8.0",
            "model": data["model"], "candidate_mode": b["mode"], "prepared_sha256": signature,
            "complete_prepared_coverage": len(native) == len(cases), "paired_examples": len(native),
            "whole_math_test_split": data["full_math_test_split"] and len(native) == len(cases),
            "grade_timeouts": timeouts, "bootstrap_repeats": repeats, "groups": scores,
            "native_protocol": a, "candidate_protocol": b, "paired_results": comparisons}


def main():
    if sys.argv[1:] == ["--math-worker"]:
        sys.stdin.reconfigure(encoding="utf-8")
        sys.stdout.reconfigure(encoding="utf-8")
        print(json.dumps(math500_scores(json.load(sys.stdin))))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--native", required=True, nargs="+", type=Path)
    parser.add_argument("--candidate", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--bootstrap-repeats", type=int, default=10000, help="Use 0 for fixed-set scores")
    args = parser.parse_args()
    if args.bootstrap_repeats < 0:
        parser.error("Bootstrap repeats must be nonnegative")
    report = compare(args.prepared.read_bytes(), args.native, args.candidate, args.allow_partial, args.bootstrap_repeats)
    write_result(args.output, report)


if __name__ == "__main__":
    main()
