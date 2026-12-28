"""Recompute four-way accuracy and optionally verify the published comparison tables."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from verify import BF, IQ, MODELS, ROUNDS, T3, T4, change, measurements, require, round_changes, verify_selection


HERE = Path(__file__).resolve().parent
EXT = HERE.parents[1]
OVERVIEW = HERE.parents[4] / "README.md"
SUMMARY = EXT / "DCU_DELIVERY_SUMMARY.md"
DETAIL = HERE / "README.md"
EVIDENCE = EXT / "evidence/EVIDENCE.md"
QUALITY_SHA256 = "edda35526d4ad6587943853223f784d2047d47ca76e3c1310e2424efc662a4e9"
BASE_SHA256 = "1d38c0bcdf0902624b44679683bceaa9971dfd3a2647b785052baba1453b3752"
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
    baseline_data = (EXT / "evidence/measurements.json").read_bytes().replace(b"\r\n", b"\n")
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
    return results, base


def check_table(path, header, expected):
    """Match one complete table, including method order, row count and units."""
    lines = path.read_text(encoding="utf-8").splitlines()
    cells = [[cell.strip() for cell in line[1:].rstrip().removesuffix("|").split("|")]
             if line.startswith("|") else [] for line in lines]
    label = f"{path} ({header[1]})"
    require(cells.count(header) == 1, f"{label}: missing or duplicate table")
    start = cells.index(header) + 1
    stop = start + 1 + len(expected)
    require(stop <= len(cells) and (stop == len(cells) or not cells[stop]), f"{label}: unexpected table size")
    require(len(cells[start]) == len(header) and all("---" in c for c in cells[start]),
            f"{label}: invalid table separator")
    for number, row in enumerate(expected, start + 1):
        actual = cells[number]
        require(len(actual) == len(row), f"{label}: missing or incomplete row for {row[0]}")
        for field, got, want in zip(header, actual, row, strict=True):
            require(got == want, f"{path}:{number + 1} {row[0]}, {field}: expected {want}, got {got}")


def signed(value):
    return f"{value:+.2f}%".replace("-", "−")


def check_paired(results, base):
    paired, fixed, parity, followup = [], [], [], []
    modes = ("bf16", "fused")
    for model, methods in results.items():
        short = model.removesuffix("-Instruct")
        data = base["models"][model]
        counts = [" / ".join(f"{data['math'][task][arm].count('1'):,}" for arm in modes)
                  for task in TASKS[:2]]
        ruler = " / ".join(methods[key][4] for key in METHODS[:2])
        arms = data["e2e"]["arms"]
        hits = [sum(r[2] for i in (1, 2) for r in arms[f"round{i}-{arm}"]["requests"]) for arm in modes]
        paired.append([short, *counts, ruler, " / ".join(map(str, hits))])
        deltas = []
        for i in (1, 2):
            bf, iq = (median(r[3] for r in arms[f"round{i}-{arm}"]["requests"]) for arm in modes)
            deltas.append(signed(change(iq, bf)))
        fixed.append([short, *deltas])

        diagnostic = base["parity_diagnostics"][model]
        bf, iq = (diagnostic["median_seconds"][key] for key in ("bf16", "candidate"))
        parity.append([short, f"`{diagnostic['trial']}`", f"{bf:.3f}", f"{iq:.3f}", signed(change(iq, bf))])
        if "followup" in diagnostic:
            run = diagnostic["followup"]
            bf, small, large = (median(r[3] for r in run["arms"][key]) for key in ("bf16", "fused128", "fused512"))
            followup.append([short, str(run["tensor_parallel_size"]), f"{bf:.3f}", f"{small:.3f}", f"{large:.3f}",
                             signed(change(large, bf)), signed(change(large, small))])
    check_table(SUMMARY, ["模型", "GSM8K 答对题数", "MATH-500 答对题数", "32K RULER", "32K 口令命中次数（各 10 次）"], paired)
    check_table(EVIDENCE, ["模型", "第一轮耗时变化", "第二轮耗时变化"], fixed)
    check_table(EVIDENCE, ["模型", "参数标识", "BF16", "InQuant_DCU", "相对 BF16 的耗时变化"], parity)
    check_table(EVIDENCE, ["模型", "TP", "BF16", "128 页", "512 页", "512 页相对 BF16", "512 页相对 128 页"], followup)


def check_tables(results, base):
    check_paired(results, base)
    seconds, active = measurements(verify_selection())
    overview, quality, memory, timing = [], [], [], []
    averages = {key: [] for key in (BF, T4, T3)}
    for model, methods in results.items():
        short = model.removesuffix("-Instruct")
        quality.extend([short, method, *values] for method, values in methods.items())
        scores = [" / ".join(methods[key][metric] for key in METHODS[:3]) for metric in (0, 1, 4)]

        iq = active[model, IQ]
        requests = base["models"][model]["snapkv"]["requests"]
        snap = requests[0][2]
        require(len(requests) == 2 and all(r[2:] == [snap, iq] for r in requests), f"{short}: inconsistent KV bytes")
        controls = (active[model, BF], snap, active[model, T4], active[model, T3])
        savings = [f"{100 * (1 - iq / size):.2f}%" for size in controls]
        memory.append([short, f"{iq / 2**20:,.2f}",
                       *(f"{size / 2**20:,.2f}（{pct}）" for size, pct in zip(controls, savings, strict=True))])

        changes = round_changes(seconds, model)
        for key, values in changes.items():
            averages[key].append(mean(values))
        tq4, tq3 = (signed(averages[key][-1]) for key in (T4, T3))
        timing.append([short, *map(signed, changes[T4]), tq4, tq3])
        overview.append([short, *scores, " / ".join(savings[:3]), tq4])

    means = {key: mean(values) for key, values in averages.items()}
    timing.append(["**六款模型等权平均**", *([""] * len(ROUNDS)), *(f"**{signed(means[key])}**" for key in (T4, T3))])
    check_table(OVERVIEW, ["模型", "GSM8K", "MATH-500", "32K RULER", "32K KV 节省",
                           "端到端耗时变化（对 TurboQuant 4-bit NC）"], overview)
    check_table(DETAIL, ["模型", "方法", "GSM8K", "MATH-500", "32K NIAH", "32K VT", "32K RULER"], quality)
    check_table(DETAIL, ["模型", "InQuant_DCU", "BF16", "SnapKV", "TQ4", "TQ3"], memory)
    check_table(DETAIL, ["模型", *(f"对 TQ4（{r}）" for r in ROUNDS), "对 TQ4 平均", "对 TQ3 平均"], timing)
    for path, methods in ((OVERVIEW, (T4, BF)), (DETAIL, (T4, T3, BF))):
        text = path.read_text(encoding="utf-8")
        for method in methods:
            require(f"**{-means[method]:.2f}%**" in text, f"{path}: incorrect mean time reduction vs {method}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check-tables", action="store_true", help="Check published accuracy, passkey, KV and time tables")
    args = cli.parse_args()
    results, base = compute()
    if args.check_tables:
        check_tables(results, base)
    print("model,method,GSM8K,MATH-500,NIAH,VT,RULER")
    for model, methods in results.items():
        for method, values in methods.items():
            print(model, method, *values, sep=",")
    print("OK: 6 models, 4 methods, 2,819 scores per model and method.")
    if args.check_tables:
        print("Published accuracy, passkey, KV and time tables match.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
        raise SystemExit(f"Verification failed: {error}") from error
