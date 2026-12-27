"""Run staged DCU runtime and operator checks in the current Python environment."""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

from compare_validation import PasskeyVerifier, load_result
from dcu_check_result import checks_passed, operator_arguments, operator_coverage, operator_evidence
from run_validation import INQUANT_DCU, arguments, benchmark_identity, shutdown_issues


@dataclass(frozen=True)
class Step:
    name: str
    command: tuple[str, ...]
    stdout: str | None = None


def plan(phase, model, run_dir, *, uniform_diagnostic=False):
    scripts = Path(__file__).resolve().parent

    def python(script, *flags):
        return (sys.executable, str(scripts / script), *flags)

    def generation(mode, name, prompt_lengths, repetitions, cache_bytes):
        extra = ()
        if mode in ("reference", INQUANT_DCU):
            extra = ("--donor", "triton", "--donor-policy", "min_error", "--borrow-pairs", "adaptive",
                     "--adaptive-k-writer", "triton", "--value-backend", "triton", "--seal-batch-pages", "128")
        elif mode == "uniform":
            extra = ("--seal-batch-pages", "128")
            if uniform_diagnostic:
                extra += ("--diagnostic-only",)
        return Step(name, python(
            "run_validation.py", "--platform", "dcu", "--model", str(model), "--mode", mode,
            "--prompt-lengths", *prompt_lengths, "--decode-tokens", "32", "--keys", "87264", "31957",
            "--block-size", "64", "--repetitions", str(repetitions),
            "--kv-cache-memory-bytes", str(cache_bytes), *extra, "--output", str(run_dir / f"{name}.json"),
        ))

    # 先验收原生 BF16 和参考借槽路径，再运行算子。正式对照共用同一组输入、输出长度和 KV 预算。
    modes = ("bf16", "reference", INQUANT_DCU)
    phases = {
        "preflight": [
            Step("hcu-doctor", (sys.executable, "-m", "vllm_hcu.doctor", "--json"), "hcu-doctor.json"),
            Step("allocator", python("check_allocator.py", "--platform", "dcu",
                                     "--output", str(run_dir / "allocator.json"))),
        ],
        "smoke": [generation(mode, f"smoke-{mode}", ("255",), 1, 536870912)
                  for mode in ("bf16", "reference")],
        "operators": [Step("operators", python("check_operators.py",
                                               "--output", str(run_dir / "operators.json")))],
        "benchmark": [
            *(generation(mode, mode, ("255", "4095", "32703"), 2, 3221225472) for mode in modes),
            Step("comparison", python("compare_validation.py",
                                     *(str(run_dir / f"{mode}.json") for mode in modes)), "comparison.md"),
            generation("uniform", "uniform", ("255", "4095", "32703"), 2, 3221225472),
        ],
    }
    selected = [step for group in phases.values() for step in group] if phase == "all" else phases[phase]
    return [Step("pip-freeze", (sys.executable, "-m", "pip", "freeze"), "pip-freeze.txt"), *selected]


def operator_status(path, argv=()):
    # Use the command we launched. A truncated report cannot redefine its own coverage.
    try:
        args = operator_arguments(argv or ["--output", str(path)])
    except SystemExit as error:
        raise ValueError("Invalid operator command") from error
    if args.output != path:
        raise ValueError("Operator report path differs from the requested output")
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or not isinstance(report.get("checks"), list) or not report["checks"]:
        raise ValueError("Expected a nonempty checks list in the operator report")
    failures = []
    for index, row in enumerate(report["checks"], 1):
        if (not isinstance(row, dict) or not isinstance(row.get("check"), str) or not row["check"]
                or type(row.get("required")) is not bool or type(row.get("passed")) is not bool
                or not isinstance(row.get("error_kind", "unclassified"), str)):
            raise ValueError(f"Invalid check {index} in the operator report")
        if not row["passed"]:
            failures.append({"check": row["check"], "required": row["required"],
                             "error_kind": row.get("error_kind", "unclassified")})
    if report.get("passed") is not True or not checks_passed(report["checks"]):
        return False, failures
    issues = operator_coverage(report["checks"], args)
    group = report.get("value_group_size")
    if type(group) is not int or group != args.value_group_size:
        issues.append({"issue": "value_group_size", "expected": args.value_group_size, "actual": group})
    if issues:
        failures.append({"check": "operator_coverage", "required": True,
                         "error_kind": "invalid_coverage", "issues": issues})
    evidence = operator_evidence(report)
    if evidence:
        failures.append({"check": "operator_evidence", "required": True,
                         "error_kind": "invalid_evidence", "issues": evidence})
    return not failures, failures


def verify_smoke(step, run_dir, env):
    path = run_dir / f"{step.name}.json"
    result = load_result(path, allow_legacy=False)
    try:
        args = arguments(step.command[2:])
    except SystemExit as error:
        raise ValueError("Invalid smoke command") from error
    expected = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    expected["audit_pages"] = env.get("INQUANT_V2_AUDIT_PAGES") == "1"
    if args.output != path or step.name != f"smoke-{args.mode}" or result["config"] != expected:
        raise ValueError("Smoke result differs from the requested mode, inputs or output path")
    verifier = PasskeyVerifier(args.model)
    if (result["tokenizer_identity"] != verifier.identity
            or result["build_sha256"] != benchmark_identity(args.model, verifier.identity)):
        raise ValueError("Smoke result differs from the current tokenizer or build")
    verifier.check(result, allow_page_audit=True)


def execute(steps, run_dir, env):
    def append_status(**entry):
        with (run_dir / "steps.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), **entry}) + "\n")

    for step in steps:
        log = run_dir / f"{step.name}.log"
        print(f"{step.name}: {log}", flush=True)
        append_status(step=step.name, status="running")
        with log.open("wb") as stderr:
            try:
                if step.stdout:
                    with (run_dir / step.stdout).open("wb") as stdout:
                        result = subprocess.run(step.command, env=env, stdout=stdout, stderr=stderr)
                else:
                    result = subprocess.run(step.command, env=env, stdout=stderr, stderr=subprocess.STDOUT)
                code = result.returncode
            except OSError as error:
                stderr.write(f"{type(error).__name__}: {error}\n".encode("utf-8"))
                code = 127
        details = {}
        if step.name == "operators":
            try:
                passed, details["failures"] = operator_status(run_dir / "operators.json", step.command[2:])
                if not passed:
                    details["operator_report_error"] = "Operator report failed"
            except (OSError, ValueError) as error:
                details["operator_report_error"] = f"{type(error).__name__}: {error}"
        elif step.name.startswith("smoke-") and not code:
            try:
                verify_smoke(step, run_dir, env)
            except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError, ImportError) as error:
                details["smoke_report_error"] = f"{type(error).__name__}: {error}"
        elif step.name == "uniform" and "--diagnostic-only" in step.command and not code:
            try:
                diagnostic = json.loads((run_dir / "uniform.json").read_text(encoding="utf-8"))
                rows = diagnostic["requests"]
                if (not isinstance(diagnostic["config"], dict)
                        or diagnostic["config"].get("diagnostic_only") is not True
                        or diagnostic["config"].get("mode") != "uniform"
                        or not isinstance(rows, list) or not rows or any(type(r["correct"]) is not bool for r in rows)):
                    raise ValueError("Invalid diagnostic requests")
                details["diagnostic_only"] = True
                details["passkey_correct"] = sum(r["correct"] for r in rows)
                details["passkey_total"] = len(rows)
                print(f"Uniform diagnostic only. Passkeys {details['passkey_correct']}/{len(rows)}")
            except (OSError, ValueError, KeyError, TypeError) as error:
                details["diagnostic_report_error"] = f"{type(error).__name__}: {error}"
        if len(step.command) > 1 and Path(step.command[1]).name == "run_validation.py":
            details["shutdown_issues"] = shutdown_issues(log)
        append_status(step=step.name, status="finished", return_code=code, **details)
        if code:
            print(f"{step.name} exited with {code}. See {log}", file=sys.stderr)
            return code
        if details.get("shutdown_issues"):
            print(f"Engine shutdown failed for {step.name}. See {log}", file=sys.stderr)
            return 1
        if any(name.endswith("_report_error") for name in details):
            print(f"Could not verify the {step.name} report. See {run_dir / 'steps.jsonl'}", file=sys.stderr)
            return 1
    print(f"Results: {run_dir}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all", "preflight", "smoke", "operators", "benchmark"),
                        default="all")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/dcu"))
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    parser.add_argument("--uniform-diagnostic", action="store_true",
                        help="Record uniform passkey misses separately without failing the benchmark")
    args = parser.parse_args()
    model = args.model.resolve() if args.model else None
    if args.phase in ("all", "smoke", "benchmark") and (model is None or not (model / "config.json").is_file()):
        parser.error("This phase requires --model pointing to the local Qwen checkpoint directory")

    env = os.environ.copy()
    hip = env.get("HIP_VISIBLE_DEVICES")
    cuda = env.get("CUDA_VISIBLE_DEVICES")
    if hip is not None and cuda is not None and hip != cuda:
        parser.error("HIP_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES must match when both are set")
    if hip is not None:
        env["CUDA_VISIBLE_DEVICES"] = hip
    elif cuda is not None:
        env["HIP_VISIBLE_DEVICES"] = cuda
    elif "ROCR_VISIBLE_DEVICES" not in env:
        env["CUDA_VISIBLE_DEVICES"] = "0"
    env.setdefault("VLLM_PLUGINS", "hcu,hcu_model,hcu_ops,inquant_v2")
    env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    env["VLLM_LOGGING_LEVEL"] = "INFO"
    # 新建运行目录，避免失败后复跑覆盖上一轮的原始结果。
    output = args.output.resolve()
    if args.dry_run:
        run_dir = output / f"{args.phase}-run"
    else:
        output.mkdir(parents=True, exist_ok=True)
        run_dir = Path(mkdtemp(prefix=f"{args.phase}-", dir=output))
    steps = plan(args.phase, model, run_dir, uniform_diagnostic=args.uniform_diagnostic)
    report = {
        "phase": args.phase, "cwd": str(Path.cwd()),
        "environment": {name: env.get(name) for name in (
            "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
            "ROCM_PATH", "DTK_VERSION", "VLLM_PLUGINS", "VLLM_USE_V2_MODEL_RUNNER",
        )},
        "steps": [{"name": step.name, "command": step.command, "stdout": step.stdout} for step in steps],
    }
    record = json.dumps(report, indent=2) + "\n"
    if args.dry_run:
        print(record, end="")
        return 0
    (run_dir / "plan.json").write_text(record, encoding="utf-8")
    return execute(steps, run_dir, env)


if __name__ == "__main__":
    raise SystemExit(main())
