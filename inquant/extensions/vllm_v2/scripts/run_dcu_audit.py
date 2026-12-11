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

from run_validation import INQUANT_DCU


@dataclass(frozen=True)
class Step:
    name: str
    command: tuple[str, ...]
    stdout: str | None = None


def plan(phase, model, run_dir):
    scripts = Path(__file__).resolve().parent

    def python(script, *flags):
        return (sys.executable, str(scripts / script), *flags)

    def generation(mode, name, prompt_lengths, repetitions, cache_bytes):
        return Step(name, python(
            "run_validation.py", "--platform", "dcu", "--model", str(model), "--mode", mode,
            "--prompt-lengths", *prompt_lengths, "--decode-tokens", "32", "--keys", "87264", "31957",
            "--block-size", "64", "--repetitions", str(repetitions),
            "--kv-cache-memory-bytes", str(cache_bytes), "--output", str(run_dir / f"{name}.json"),
        ))

    # 先验收原生 BF16 和参考借槽路径，再运行算子。正式对照共用同一组输入、输出长度和 KV 预算。
    modes = ("bf16", "reference", INQUANT_DCU, "uniform")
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
        ],
    }
    selected = [step for group in phases.values() for step in group] if phase == "all" else phases[phase]
    return [Step("pip-freeze", (sys.executable, "-m", "pip", "freeze"), "pip-freeze.txt"), *selected]


def operator_failures(path):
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
    return failures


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
                details["failures"] = operator_failures(run_dir / "operators.json")
            except (OSError, ValueError) as error:
                details["operator_report_error"] = f"{type(error).__name__}: {error}"
        append_status(step=step.name, status="finished", return_code=code, **details)
        if code:
            print(f"{step.name} exited with {code}. See {log}", file=sys.stderr)
            return code
        if "operator_report_error" in details:
            print(f"Could not verify the operator report. See {run_dir / 'steps.jsonl'}", file=sys.stderr)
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
    args = parser.parse_args()
    model = args.model.resolve() if args.model else None
    if args.phase in ("all", "smoke", "benchmark") and (model is None or not (model / "config.json").is_file()):
        parser.error("This phase requires --model pointing to the local Qwen checkpoint directory")

    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env.setdefault("VLLM_PLUGINS", "hcu,hcu_model,hcu_ops,inquant_v2")
    env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    # 新建运行目录，避免失败后复跑覆盖上一轮的原始结果。
    output = args.output.resolve()
    if args.dry_run:
        run_dir = output / f"{args.phase}-run"
    else:
        output.mkdir(parents=True, exist_ok=True)
        run_dir = Path(mkdtemp(prefix=f"{args.phase}-", dir=output))
    steps = plan(args.phase, model, run_dir)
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
