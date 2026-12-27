"""Capture failed DCU checks without losing the rest of the report."""

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
from traceback import format_exc


ATOL = 0.018
RTOL = 0.025


@contextmanager
def record_check(rows, error_kinds, *, required=True, **details):
    row = {"required": required, **details}
    try:
        yield row
    except Exception as error:
        kind = next((name for cls, name in error_kinds if isinstance(error, cls)), "unexpected_error")
        row.update(passed=False, error_kind=kind, error=f"{type(error).__name__}: {error}",
                   traceback=format_exc())
    else:
        row["passed"] = True
    rows.append(row)


def checks_passed(rows):
    return all(row["passed"] or (not row["required"] and row.get("error_kind") != "unexpected_error")
               for row in rows)


def operator_arguments(argv=None):
    """Parse the same operator selection in the GPU process and the CPU audit."""
    parser = argparse.ArgumentParser(description="Verify K4/V2 donor selection, writes and fused GPU decode.")
    parser.add_argument("--block-sizes", type=int, choices=(64, 128, 256), nargs="+", default=[64, 128, 256])
    parser.add_argument("--tiles", type=int, choices=(16, 32, 64), nargs="+", default=[16, 32, 64])
    parser.add_argument("--value-group-size", type=int, choices=(32, 64), default=64)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-cancellation", action="store_true",
                        help="Also gate two uncompressed cancellation cases against FP32 at block size 64")
    args = parser.parse_args(argv)
    if any(len(values) != len(set(values)) for values in (args.block_sizes, args.tiles)):
        parser.error("Block sizes and tiles must each be unique")
    return args


def operator_cases(args):
    """Enumerate required inputs independently of the rows returned by the runner."""
    yield dict(check="gpu_runtime")
    for block in args.block_sizes:
        for name in ("torch_reference", "triton_donor_bytes", "direct_write_reuses_scattered_pages",
                     "fused_append_first_token"):
            yield dict(check=name, block=block)
        yield dict(check="fused_decode_reserved_sink_slots", block=block, sink_slots=8)
        for live in (0, 16):
            yield dict(check="fused_decode_masked_tile", block=block, sink_tokens=live, tile=16)
        for tile in args.tiles:
            yield dict(check="fused_decode", block=block, tile=tile, input_precision="ieee")
    if 64 in args.block_sizes:
        yield dict(check="torch_reference_long", block=64)
        for pages, tail in ((510, 64), (511, 1)):
            for tile in args.tiles:
                inputs = dict(block=64, tile=tile, sealed_pages=pages, tail_tokens=tail)
                yield dict(check="fused_decode_long", **inputs, partitions=pages + 1,
                           context_tokens=pages * 64 + tail, input_precision="ieee")
                yield dict(check="fused_append_long", **inputs)
    if args.check_cancellation:
        for tokens in (2, 17):
            for tile in args.tiles:
                yield dict(check="bf16_cancellation", block=64, tokens=tokens, tile=tile)


def operator_coverage(rows, args):
    """Match by test inputs, allowing the GPU to report results in any order."""
    fields = ("check", "block", "tile", "input_precision", "sink_slots", "sink_tokens",
              "sealed_pages", "tail_tokens", "partitions", "context_tokens", "tokens")
    pending = list(operator_cases(args))
    seen = []
    issues = []
    for row in rows:
        case = {key: row[key] for key in fields if key in row}
        if any(type(value) is not (str if key in ("check", "input_precision") else int)
               for key, value in case.items()) or case not in pending:
            issues.append({"issue": "duplicate" if case in seen else "unexpected", **case})
            continue
        if row["required"] is not True:
            issues.append({"issue": "required_check_marked_optional", **case})
        pending.remove(case)
        seen.append(case)
    issues.extend({"issue": "missing", **case} for case in pending)
    return issues


def _finite(value):
    return type(value) in (float, int) and -math.inf < value < math.inf


def _decode_metrics(row):
    maximum, rmse = row.get("max_abs_error"), row.get("rmse")
    # The probes compare one 28-head query of dimension 128. Allow for the
    # float32 reduction when bounding the RMS by the largest component.
    if (not _finite(maximum) or not _finite(rmse) or min(maximum, rmse) < 0
            or rmse > maximum * 1.000001 or maximum > math.sqrt(28 * 128) * rmse * 1.000001):
        return False
    if row["check"] != "bf16_cancellation":
        return True
    # Each head in a cancellation case has the same input, with the FP32
    # result zero in every component except the first.
    if not all(_finite(row.get(key)) for key in ("fp32", "oracle_fp32", "oracle_max_abs_error", "fused",
                                                 "native", "native_max_abs_error", "vs_native_max_abs")):
        return False
    reference = row["fp32"]
    return (abs(row["oracle_fp32"] - reference) <= row["oracle_max_abs_error"] <= 1e-5
            and abs(row["fused"] - reference) <= maximum <= ATOL + RTOL * abs(reference)
            and abs(row["native"] - reference) <= row["native_max_abs_error"]
            and abs(row["fused"] - row["native"]) <= row["vs_native_max_abs"])


def operator_evidence(report):
    """Check that a successful report matches the DCU target and its own measurements."""
    target = json.loads((Path(__file__).resolve().parents[1] / "runtime-lock.json").read_bytes())["hcu_live_tested"]
    runtime = report.get("runtime")
    issues = []
    if (not isinstance(runtime, dict) or runtime.get("cuda", "") is not None
            or runtime.get("device") != target["gpu"] or runtime.get("hip") != target["hip"]
            or str(runtime.get("gcn_arch")).split(":")[0] != target["architecture"]
            or type(runtime.get("total_memory_bytes")) is not int or runtime["total_memory_bytes"] <= 0
            or any(str(runtime.get(k)).split("+")[0] != target[k].split("+")[0] for k in ("torch", "triton"))):
        issues.append({"issue": "unexpected_dcu_runtime"})
    if report.get("atol") != ATOL or report.get("rtol") != RTOL:
        issues.append({"issue": "unexpected_tolerance"})
    if report.get("coverage_errors"):
        issues.append({"issue": "reported_coverage_errors"})
    for index, row in enumerate(report["checks"], 1):
        if row["passed"] and any(field in row for field in ("error_kind", "error", "traceback")):
            issues.append({"issue": "conflicting_verdict", "row": index, "check": row["check"]})
        if row["check"].startswith("fused_") or row["check"] == "bf16_cancellation":
            if not _decode_metrics(row):
                issues.append({"issue": "inconsistent_metrics", "row": index, "check": row["check"]})
    return issues
