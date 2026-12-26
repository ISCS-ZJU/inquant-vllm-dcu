"""Audit an operator selection independently of GPU availability."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_dcu_audit
    return run_dcu_audit


def test_default_audit_requires_every_input_once(audit, tmp_path):
    from dcu_check_result import operator_arguments, operator_cases

    path = tmp_path / "operators.json"
    step = next(s for s in audit.plan("operators", None, tmp_path) if s.name == "operators")
    args = operator_arguments(step.command[2:])
    rows = [dict(case, passed=True, required=True) for case in operator_cases(args)]
    assert len(rows) == 44

    def validate(checks, group=64):
        path.write_text(json.dumps(dict(checks=checks, value_group_size=group, passed=True)), encoding="utf-8")
        return audit.operator_status(path)

    assert validate(rows[::-1]) == (True, [])
    assert not validate(rows[:1])[0]
    assert not validate([dict(rows[0], check="unknown")])[0]
    assert not validate(rows, group=32)[0]
    for i, row in enumerate(rows):
        assert not validate(rows[:i] + rows[i + 1:])[0]
        assert not validate([*rows, row])[0]
    long = next(r for r in rows if r["check"] == "fused_decode_long")
    for field, value in (("block", 128), ("tile", 64), ("input_precision", "tf32"), ("sealed_pages", 511),
                         ("tail_tokens", 1), ("context_tokens", 32705), ("partitions", 512),
                         ("check", "unlisted"), ("required", False)):
        changed = [dict(r, **{field: value}) if r is long else r for r in rows]
        assert not validate(changed)[0]
    masked = next(r for r in rows if r.get("sink_tokens") == 0)
    assert not validate([dict(r, sink_tokens=False) if r is masked else r for r in rows])[0]


def test_command_controls_coverage_and_cancellation_gate(audit, tmp_path, monkeypatch):
    path = tmp_path / "operators.json"
    command = ("python", "check_operators.py", "--output", str(path), "--tiles", "32",
               "--block-sizes", "128", "--value-group-size", "32")
    rows = [
        dict(check="gpu_runtime"),
        dict(check="triton_donor_bytes", block=128),
        dict(check="direct_write_reuses_scattered_pages", block=128),
        dict(check="fused_decode", block=128, tile=32, input_precision="ieee"),
        dict(check="fused_append_first_token", block=128),
        dict(check="fused_decode_reserved_sink_slots", block=128, sink_slots=8),
        dict(check="fused_decode_masked_tile", block=128, tile=16, sink_tokens=0),
        dict(check="fused_decode_masked_tile", block=128, tile=16, sink_tokens=16),
        dict(check="torch_reference", block=128),
    ]
    monkeypatch.setattr(audit.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))

    def execute(*extra):
        report = [dict({"required": True, "passed": True}, **row) for row in rows]
        path.write_text(json.dumps(dict(checks=report, value_group_size=32, passed=True)), encoding="utf-8")
        return audit.execute([audit.Step("operators", (*command, *extra))], tmp_path, {})

    assert execute() == 0
    assert not audit.operator_status(path)[0]  # Cannot infer a smaller selection from the report.
    assert execute("--check-cancellation") == 1
    missing = json.loads((tmp_path / "steps.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    issues = missing["failures"][0]["issues"]
    assert [(e["issue"], e["check"], e["tokens"]) for e in issues] == [
        ("missing", "bf16_cancellation", 2), ("missing", "bf16_cancellation", 17)]
    rows.extend(dict(check="bf16_cancellation", block=64, tokens=t, tile=32) for t in (2, 17))
    assert execute("--check-cancellation") == 0
    rows[-1].update(passed=False, required=False, error_kind="comparison_failure")
    assert execute("--check-cancellation") == 1
    rows[-1]["required"] = True
    assert execute("--check-cancellation") == 1


@pytest.mark.parametrize("hip,cuda,rocr,expected", [
    ("8", None, None, ("8", "8", None)),
    (None, "6,7", None, ("6,7", "6,7", None)),
    ("0", "0", None, ("0", "0", None)),
    (None, None, "4", (None, None, "4")),
    (None, None, None, (None, "0", None)),
    ("", None, None, ("", "", None)),
    ("8", "0", None, None),
])
def test_audit_preserves_device_selection(audit, monkeypatch, capsys, hip, cuda, rocr, expected):
    names = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
    for name, value in zip(names, (hip, cuda, rocr)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "argv", ["run_dcu_audit.py", "--phase", "operators", "--dry-run"])
    if expected is None:
        with pytest.raises(SystemExit) as error:
            audit.main()
        assert error.value.code == 2
        assert "must match" in capsys.readouterr().err
    else:
        assert audit.main() == 0
        env = json.loads(capsys.readouterr().out)["environment"]
        assert tuple(env[n] for n in names) == expected
