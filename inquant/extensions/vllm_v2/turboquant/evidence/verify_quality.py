"""Recompute four-way accuracy from the published item scores with Python alone."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from verify import MODELS, T3, T4, require


HERE = Path(__file__).resolve().parent
QUALITY_SHA256 = "61808f93381ba40b9328faf045b10cdda49fa7e51a9e8be9dfbccaaa5889ce42"
BASE_SHA256 = "8a3b54fb8e86db303ccab7d28274f9342edb5d7642211854fd77276b31fb0c83"
# Item count, valid digits and denominator for one item.
SCORING = {
    "gsm8k": (1319, "01", 1),
    "math500": (500, "01", 1),
    "niah_multikey_1": (500, "05", 5),
    "vt": (500, "012345", 5),
}
TASKS = tuple(SCORING)
METHODS = ("BF16", "InQuant_DCU", "TQ4", "TQ3")


def baseline_scores(model, index):
    """Read paired RULER fractions and binary math marks in their archived order."""
    mode = ("bf16", "fused")[index]
    result = {task: model["math"][task][mode] for task in TASKS[:2]}
    for task in TASKS[2:]:
        rows = model["ruler"][task]
        require(all(len(row) == 2 and row[index] in (0, .2, .4, .6, .8, 1) for row in rows),
                f"{mode}: invalid {task} score pair")
        result[task] = "".join(str(int(row[index] * 5)) for row in rows)
    return result


def percentages(scores):
    # Each character is one item. RULER stores fifths, with a single target for NIAH.
    require(set(scores) == set(TASKS), "Expected four tasks")
    values = []
    for task, (size, allowed, scale) in SCORING.items():
        text = scores[task]
        require(isinstance(text, str) and len(text) == size and set(text) <= set(allowed),
                f"Invalid {task} marks, expected {size} digits from {allowed}")
        values.append(100 * sum(map(int, text)) / (scale * size))
    values.append((values[2] + values[3]) / 2)
    return [f"{x:.2f}%" for x in values]


def compute():
    data = (HERE / "quality.json").read_bytes().replace(b"\r\n", b"\n")
    require(sha256(data).hexdigest() == QUALITY_SHA256, "quality.json: unexpected SHA-256")
    tq = json.loads(data)
    baseline_data = (HERE.parents[1] / "evidence/measurements.json").read_bytes().replace(b"\r\n", b"\n")
    require(sha256(baseline_data).hexdigest() == BASE_SHA256, "measurements.json: unexpected SHA-256")
    base = json.loads(baseline_data)
    for group in (base, tq):
        require(group["schema"] == 1 and set(group["models"]) == set(MODELS), "Expected six models")
    results = {}
    for name in MODELS:
        baseline = base["models"][name]
        quantized = tq["models"][name]
        require(set(quantized) == {T4, T3}, f"{name}: expected TQ4 and TQ3")
        groups = (baseline_scores(baseline, 0), baseline_scores(baseline, 1), quantized[T4], quantized[T3])
        results[name] = {key: percentages(marks) for key, marks in zip(METHODS, groups, strict=True)}
    return results


def table(path, prefix, key_size):
    """Read a single Markdown table identified by its first few column headings."""
    rows = {}
    found = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            if found:
                break
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if not found:
            found = cells[:len(prefix)] == prefix
        elif not cells[0].startswith("---"):
            key = tuple(cells[:key_size])
            require(key not in rows, f"Duplicate row {key} in {path}")
            rows[key] = cells[key_size:]
    require(rows, f"Missing quality table in {path}")
    return rows


def check_tables(results):
    models = json.loads((HERE.parents[1] / "evidence/measurements.json").read_bytes())["models"]
    header = ["模型", "方法", "GSM8K", "MATH-500", "32K NIAH", "32K VT", "32K RULER"]
    detail = table(HERE / "README.md", header, 2)
    overview = table(HERE.parents[4] / "README.md", ["模型", "GSM8K", "MATH-500", "32K RULER"], 1)
    paired = table(HERE.parents[1] / "DCU_DELIVERY_SUMMARY.md", ["模型", "GSM8K 答对题数", "MATH-500 答对题数"], 1)
    require(len(detail) == 24 and len(overview) == len(paired) == 6, "Unexpected quality table size")
    for model, methods in results.items():
        short = model.removesuffix("-Instruct")
        for index, task in enumerate(("gsm8k", "math500")):
            counts = [int(part.replace(",", "")) for part in paired[(short,)][index].split("/")]
            expected_counts = [models[model]["math"][task][arm].count("1") for arm in ("bf16", "fused")]
            require(counts == expected_counts, f"Correct count mismatch: {short}, {task}")
        for method, expected in methods.items():
            require(detail.get((short, method)) == expected, f"Detail mismatch: {short}, {method}")
        for col, metric in enumerate((0, 1, 4)):
            expected = [methods[key][metric] for key in METHODS[:3]]
            actual = [cell.strip() for cell in overview[(short,)][col].split("/")]
            require(actual == expected, f"Main table mismatch: {short}, column {col + 1}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check-tables", action="store_true", help="Also check published accuracy tables and correct counts")
    args = cli.parse_args()
    results = compute()
    if args.check_tables:
        check_tables(results)
    print("model,method,GSM8K,MATH-500,NIAH,VT,RULER")
    for model, methods in results.items():
        for method, values in methods.items():
            print(model, method, *values, sep=",")
    print("OK: 6 models, 4 methods, 2,819 scores per model and method.")
    if args.check_tables:
        print("Accuracy tables and paired correct counts match.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
        raise SystemExit(f"Verification failed: {error}") from error
