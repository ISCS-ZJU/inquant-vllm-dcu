"""Verify the 32K InQuant_DCU and TurboQuant timing comparison offline."""

import argparse
import csv
from hashlib import sha256
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
SHA256 = {
    "measurements.csv": "cfbc84625343f44bf0679d469794e37565f91766076054eb2c4fcf64a19ade5f",
    "models.csv": "f6066ab0931cd4e43fdb2b5502b86b6754e71852fa868f61d79e198204253c4f",
    "screening.csv": "8b4fcb5c10e81689f6a7f358e8a6308e59a67b098c799eae23fb2d862d16f565",
}
PRIMARY_SHA256 = "bed3e314351b6ccd99b6fd7bbdf939b89a6b7bb407e4ae4eb32ab96177f249f8"
BF, IQ, T4, T3 = METHODS = ("bf16", "inquant", "turboquant_4bit_nc", "turboquant_3bit_nc")
ROUNDS = ("h1", "h2", "o1", "o2")
MODELS = (
    "Qwen2.5-7B-Instruct", "Qwen2.5-32B-Instruct", "Qwen2.5-72B-Instruct",
    "Qwen3-8B", "Qwen3-14B", "Qwen3-32B",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(filename):
    raw = (HERE / filename).read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == SHA256[filename], f"{filename}: unexpected SHA-256")
    return list(csv.reader(raw.decode("utf-8").splitlines()))


def change(candidate, baseline):
    return 100 * (candidate / baseline - 1)


def verify_selection():
    config = {}
    for name, *params in read_csv("models.csv")[1:]:
        tp, pool, group, tile, pages, splits4, splits3 = map(int, params)
        require(name not in config and tp in (1, 2, 4) and pool in (3, 5)
                and group in (32, 64), name)
        config[name] = (tp, pool, {BF: (), IQ: (tile, pages), T4: (splits4,), T3: (splits3,)})
    require(set(config) == set(MODELS), "Expected six models")
    candidates = {BF: {()}, IQ: {(32, 512), (16, 512), (64, 512), (32, 256)},
                  T4: {(16,), (32,), (64,), (128,)}, T3: {(16,), (32,), (64,), (128,)}}
    trials = {k: {} for k in product(config, METHODS)}
    for name, method, tile, pages, splits, seconds in read_csv("screening.csv")[1:]:
        options = trials[name, method]
        knobs = tuple(int(v) for v in (tile, pages, splits) if v)
        cost = float(seconds)
        require(knobs not in options and isfinite(cost) and cost > 0, (name, method, knobs))
        options[knobs] = cost
    for (name, method), options in trials.items():
        require(set(options) == candidates[method] and
                min(options, key=options.get) == config[name][2][method], (name, method))
    return config


def measurements(config):
    """Return verified per-round medians and active KV bytes across all ranks."""
    rows = read_csv("measurements.csv")
    primary = [",".join(rows[0][:-2])]
    seconds, memory = {}, {}
    for row in rows[1:]:
        name, tp, trial, method, *raw, active, peak = row
        key = name, trial, method
        require(key not in seconds and int(tp) == config[name][0], key)
        values = list(map(float, raw))
        require(len(values) == 5 and all(isfinite(v) and v > 0 for v in values), key)
        seconds[key] = median(values)
        pair = int(active), int(peak)
        require(0 < pair[0] <= config[name][1] * 2**30 < pair[1], key)
        require(memory.setdefault((name, method), pair) == pair, key)
        if method in (IQ, T4):
            primary.append(",".join(row[:-2]))
    require(set(seconds) == set(product(config, ROUNDS, METHODS)), "Incomplete four-way timings")
    # Cross-check the exact model, TP, round, method and five time fields for the primary pair.
    paired = ("\n".join(primary) + "\n").encode("utf-8")
    require(sha256(paired).hexdigest() == PRIMARY_SHA256, "Primary timing pair mismatch")
    active_bytes = {(name, method): pair[0] * config[name][0] for (name, method), pair in memory.items()}
    return seconds, active_bytes


def round_changes(seconds, name):
    return {method: [change(seconds[name, r, IQ], seconds[name, r, method]) for r in ROUNDS]
            for method in (BF, T4, T3)}


def measure(config, details):
    seconds, _ = measurements(config)
    print("End-to-end time change (%), negative is faster")
    print("model,TQ4_h1,TQ4_h2,TQ4_o1,TQ4_o2,TQ4_mean,TQ3_mean")
    averages = []
    bf16_means = []
    for name in MODELS:
        changes = round_changes(seconds, name)
        pair = mean(changes[T4]), mean(changes[T3])
        averages.append(pair)
        bf16_means.append(mean(changes[BF]))
        print(name, *(f"{v:+.2f}" for v in (*changes[T4], *pair)), sep=",")
    print("Equal-weight mean", "", "", "", "", *(f"{mean(v):+.2f}" for v in zip(*averages)), sep=",")

    if details:
        print("\nFour-round comparison against the paired BF16 requests (%)")
        for name, value in zip(MODELS, bf16_means, strict=True):
            print(f"{name},{value:+.2f}")
        print(f"Equal-weight mean vs BF16,{mean(bf16_means):+.2f}")
        print("\nMedian times (s) and time changes (%)")
        print("model,round,InQuant_DCU_s,TQ4_s,TQ3_s,vs_TQ4_pct,vs_TQ3_pct,BF16_s,vs_BF16_pct")
        for name, trial in product(MODELS, ROUNDS):
            iq, tq4, tq3, bf16 = (seconds[name, trial, method] for method in (IQ, T4, T3, BF))
            print(name, trial, f"{iq:.6f}", f"{tq4:.6f}", f"{tq3:.6f}",
                  f"{change(iq, tq4):+.2f}", f"{change(iq, tq3):+.2f}",
                  f"{bf16:.6f}", f"{change(iq, bf16):+.2f}", sep=",")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="Show per-round medians and time changes")
    args = parser.parse_args()
    measure(verify_selection(), args.details)
    print("\nOK: 3 checksums, 6 models, 78 screening medians, 480 timed requests (240 in primary pair).")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, csv.Error) as error:
        raise SystemExit(f"Verification failed: {error}") from error
