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
from types import SimpleNamespace

from inquant import benchmarks, evaluation

from prepare_quality import digest, published_ruler, quality_tokenizer, validate_prepared
from run_quality import TURBOQUANT_MODES, checked_prediction, placement, quality_settings, record_matches, verified_prefix
from run_validation import write_result


# Package versions alone do not identify the scoring code in an editable install.
GSM8K_GRADER = "gsm8k-boxed-v4"
EVALUATION_SHA256 = "2e6996c57f5a9fbe8b147712353b9d13d4e31ad2a5a7a68f3e47fc11c5210cd9"
GRADING_MODULES = {
    "gsm8k": (evaluation, EVALUATION_SHA256),
    "math500": (evaluation, EVALUATION_SHA256),
    "ruler_v1": (benchmarks, "03a6de5546b7e25f604eac534ee8e89026f70b34854053b6c3eeaf5bca5aef73"),
}


def verify_grader(dataset):
    module, expected = GRADING_MODULES[dataset]
    actual = digest(Path(module.__file__).read_bytes().replace(b"\r\n", b"\n"))
    if actual != expected or (dataset == "gsm8k" and evaluation.GSM8K_GRADER != GSM8K_GRADER):
        raise ValueError(f"{dataset}: unexpected grader in {module.__name__}. "
                         "Reinstall inquant-qwen from the same checkout as compare_quality.py")
    return actual


def checked_shard(shard, prepared_sha, cases, modes, *, allow_unbound=False):
    cfg = shard["header"].copy()
    start, stop = cfg.pop("slice")
    batches = shard.get("execution_batches")
    if not batches:
        raise ValueError("Missing verified execution batches")
    last = batches[-1]
    cfg["rank_shape"] = last["rank_shape"]
    cfg["rank_probes"] = last["ranks"]
    if (cfg["mode"] not in modes or cfg["prepared_sha256"] != prepared_sha
            or not 0 <= start < stop <= len(cases) or cfg["tensor_parallel_size"] < 1
            or cfg["platform"] != "dcu" or cfg["block_size"] != 64 or cfg["value_group_size"] not in (32, 64)
            or cfg["kv_cache_memory_bytes"] <= 0 or not cfg["placement"] or not cfg["versions"]
            or any(len(cfg[k]) != 64 or set(cfg[k]) - set("0123456789abcdef")
                   for k in ("source_sha256", "weights_manifest_sha256"))
            or len(cfg["rank_shape"]) != 3 or any(type(n) is not int or n < 1 for n in cfg["rank_shape"])
            or shard["cache_by_rank"] != last["cache_by_rank"] or shard["ranks"] != last["ranks"]):
        raise ValueError("Unexpected configuration or Worker report")
    selected = shard["records"]
    if [row["slot"] for row in selected] != list(range(start, stop)):
        raise ValueError("Incomplete shard")
    for row in selected:
        slot = row["slot"]
        if not record_matches(row, cases[slot], slot):
            raise ValueError(f"Unmatched or incomplete case at slot {slot}")
    records = {row["slot"]: row for row in selected}
    # Only a wholly unbound archive may be rescored without request evidence.
    # This flag is part of the comparison protocol, so it must match across
    # all shards and both arms.
    unbound = allow_unbound and not any("request_id" in row or "response_prompt_sha256" in row for row in selected)
    if cfg["mode"] in TURBOQUANT_MODES and unbound:
        raise ValueError("TurboQuant quality runs require response identities")
    cfg["request_identity_verified"] = not unbound
    args = SimpleNamespace(**cfg, start=start, stop=stop)
    quality_settings(args)
    end = verified_prefix(args, shard["header"], cfg["rank_shape"], batches, records,
                          require_identity=not unbound)
    if end != stop:
        raise ValueError("Unverified records in shard")
    return cfg, placement(shard["cache_by_rank"]), records


def load_arm(paths, prepared_sha, cases, modes, *, allow_unbound=False):
    header = workers = None
    records = {}
    for path in paths:
        try:
            cfg, layout, rows = checked_shard(json.loads(path.read_bytes()), prepared_sha, cases, modes,
                                              allow_unbound=allow_unbound)
        except (KeyError, IndexError, RuntimeError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid quality shard {path}: {error}") from error
        if header is not None and (cfg != header or layout != workers):
            raise ValueError(f"Incompatible shard: {path}")
        if records.keys() & rows.keys():
            raise ValueError(f"Overlapping shard: {path}")
        records.update(rows)
        header, workers = cfg, layout
    if not records:
        raise ValueError("At least one verified shard is required")
    return header, workers, records


def math500_scores(rows):
    verify_grader("math500")
    from math_verify import LatexExtractionConfig, parse, verify

    if version("math-verify") != "0.8.0":
        raise ValueError("Use the frozen Math Verify 0.8.0 scorer")
    config = [LatexExtractionConfig()]
    result = []
    for row in rows:
        box = evaluation.last_boxed(row["prediction"])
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
    verify_grader(dataset)
    if dataset == "math500":
        rows = [{"id": case["id"], "answer": case["answer"], "prediction": record["prediction"]}
                for case, record in zip(cases, records, strict=True)]
        return [grade for i in range(0, len(rows), 20) for grade in math500_batch(rows[i:i + 20])]
    if dataset == "ruler_v1":
        return [{"score": benchmarks.ruler_score(row["prediction"], case["answer"], case["task"])}
                for case, row in zip(cases, records, strict=True)]
    grades = []
    for case, row in zip(cases, records, strict=True):
        gold = evaluation.gsm_number(case["answer"], gold=True)
        guess = evaluation.gsm_number(row["prediction"], finish_reason=row.get("finish_reason"))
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


def compare(payload, baseline_paths, candidate_paths, allow_partial, repeats, *, model=None, allow_unbound=False):
    data = json.loads(payload)
    full_math = validate_prepared(data)
    full_set = published_ruler(data["source"]) if data["dataset"] == "ruler_v1" else full_math
    cases = data["samples"]
    signature = digest(payload)
    a, a_workers, native = load_arm(baseline_paths, signature, cases, {"bf16"}, allow_unbound=allow_unbound)
    b, b_workers, candidate = load_arm(candidate_paths, signature, cases, {"uniform", "fused", *TURBOQUANT_MODES},
                                       allow_unbound=allow_unbound)
    if ({key: value for key, value in a.items() if key not in ("mode", "value_group_size")}
            != {key: value for key, value in b.items() if key not in ("mode", "value_group_size")}
            or [row[:2] for row in a_workers] != [row[:2] for row in b_workers]
            or a["dataset"] != data["dataset"] or a["model"] != data["model"]
            or a["max_model_len"] != data["max_model_len"]):
        raise ValueError("The BF16 and compressed arms have different comparison protocols")
    if not native or native.keys() != candidate.keys() or (not allow_partial and len(native) != len(cases)):
        raise ValueError("Require matching complete cases or explicitly enable diagnostic partial coverage")
    indexes = sorted(native)
    dataset = data["dataset"]
    selected = [cases[i] for i in indexes]
    decoding = quality_tokenizer(data, model)
    for rows in (native, candidate):
        for row in rows.values():
            row["prediction"] = checked_prediction(row, *decoding)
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
    grading = {"ruler_v1": "ruler_v1", "gsm8k": GSM8K_GRADER, "math500": "math_verify==0.8.0"}
    bound = a["request_identity_verified"]
    return {"dataset": dataset, "grading": grading[dataset], "grading_module_sha256": verify_grader(dataset),
            "model": data["model"], "candidate_mode": b["mode"], "prepared_sha256": signature,
            "complete_prepared_coverage": len(native) == len(cases), "paired_examples": len(native),
            "execution_verified": bound, "request_identity_verified": bound,
            "diagnostic_partial": not bound or len(native) != len(cases) or not full_set,
            "cases_without_history_reads": (None if b["mode"] in TURBOQUANT_MODES else
                                            sum(row["compressed_read_steps"] == 0 for row in candidate.values())),
            "whole_math_test_split": full_math and len(native) == len(cases),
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
    parser.add_argument("--model", type=Path, help="Local tokenizer directory if the prepared checkpoint moved")
    parser.add_argument("--native", required=True, nargs="+", type=Path)
    parser.add_argument("--candidate", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-partial", action="store_true",
                        help="Compare a diagnostic subset. Every supplied shard still requires verified batches.")
    parser.add_argument("--allow-unbound", action="store_true",
                        help="Rescore archives lacking request IDs and response prompt hashes for diagnostics only.")
    parser.add_argument("--bootstrap-repeats", type=int, default=10000, help="Use 0 for fixed-set scores")
    args = parser.parse_args()
    if args.bootstrap_repeats < 0:
        parser.error("Bootstrap repeats must be nonnegative")
    report = compare(args.prepared.read_bytes(), args.native, args.candidate, args.allow_partial,
                     args.bootstrap_repeats, model=args.model, allow_unbound=args.allow_unbound)
    write_result(args.output, report)


if __name__ == "__main__":
    main()
