"""CPU checks for the 72B evidence gate and per-run settings."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


STAGES = ("recheck", "capacity", "e2e", "snapkv", "gsm8k", "math500", "ruler")
PASSED = dict.fromkeys(("gsm8k", "math500", "ruler_32k", "input_32k", "kvpress_space"), True)


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture
def summaries(tmp_path, monkeypatch):
    import verify_dcu_evidence as evidence

    paths = {}
    for stage in STAGES:
        path = tmp_path / evidence.P6 / f"q25-72b-{stage}-c1234" / "summary.json"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"{}")
        paths[stage] = path
    inputs = {p.relative_to(tmp_path).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths.values()}
    record = tmp_path / "release.json"
    record.write_text(json.dumps({"inputs": inputs}), encoding="utf-8")
    monkeypatch.setattr(evidence, "RELEASE_RECORD", record)
    return paths


@pytest.mark.parametrize("missing", STAGES)
def test_each_72b_stage_is_required(tmp_path, summaries, missing):
    from verify_dcu_evidence import verify_72b_addendum

    summaries[missing].unlink()
    with pytest.raises(ValueError, match=f"Missing 72B report for {missing}"):
        verify_72b_addendum(tmp_path, {}, "")


def test_trial_cannot_replace_or_mask_a_released_72b_report(tmp_path, summaries):
    from verify_dcu_evidence import P6, released_72b_summaries

    trial = tmp_path / P6 / "q25-72b-recheck-c5678"
    trial.mkdir()
    (trial / "summary.json").write_bytes(b"{}")
    assert released_72b_summaries(tmp_path) == summaries
    summaries["recheck"].write_bytes(b'{"changed":true}')
    with pytest.raises(ValueError, match="Changed 72B report for recheck"):
        released_72b_summaries(tmp_path)


def test_minimal_capacity_receipt_is_insufficient(tmp_path):
    from verify_dcu_evidence import check_72b_case

    summary = tmp_path / "summary.json"
    summary.write_text('{"requests": 9}', encoding="utf-8")
    with pytest.raises(ValueError, match="Missing 72B archive path for capacity"):
        check_72b_case(summary, "capacity", {}, "")


@pytest.mark.parametrize("cells", [None, {}, {"gsm8k": True}, {**PASSED, "input_32k": None},
                                   {**PASSED, "math500": 1}])
def test_invalid_acceptance_exits_before_writing_report(tmp_path, monkeypatch, capsys, cells):
    import verify_dcu_evidence as evidence

    report = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["verify", "--root", str(tmp_path), "--write-report", str(report)])
    monkeypatch.setattr(evidence, "verify", lambda root: {"qwen25_72b": {"acceptance": cells}})
    with pytest.raises(SystemExit) as error:
        evidence.main()
    assert error.value.code == 1
    assert "Incomplete or invalid 72B acceptance" in capsys.readouterr().err
    assert not report.exists()


@pytest.mark.parametrize("passed", [True, False])
def test_complete_72b_report_preserves_verdict_and_sets_exit_status(tmp_path, monkeypatch, capsys, passed):
    import verify_dcu_evidence as evidence

    data = {"formal_cells_passed": 25, "formal_cells_total": 25, "core_cells_passed": 15,
            "core_cells_total": 15, "qwen25_72b": {"acceptance": {**PASSED, "ruler_32k": passed}}}
    monkeypatch.setattr(sys, "argv", ["verify", "--root", str(tmp_path)])
    monkeypatch.setattr(evidence, "verify", lambda root: data)
    if passed:
        evidence.main()
    else:
        with pytest.raises(SystemExit) as error:
            evidence.main()
        assert error.value.code == 1
    output = capsys.readouterr()
    assert json.loads(output.out) == data
    assert ("72B acceptance failed: ruler_32k" in output.err) == (not passed)


@pytest.mark.parametrize("primary,core,ok", [(25, 15, True), (20, 15, True), (19, 15, False), (24, 14, False)])
def test_archived_primary_and_core_gates(tmp_path, monkeypatch, capsys, primary, core, ok):
    import verify_dcu_evidence as evidence

    report = {"formal_cells_passed": primary, "formal_cells_total": 25, "core_cells_passed": core,
              "core_cells_total": 15, "qwen25_72b": {"acceptance": PASSED}}
    monkeypatch.setattr(sys, "argv", ["verify", "--root", str(tmp_path)])
    monkeypatch.setattr(evidence, "verify", lambda root: report)
    if ok:
        evidence.main()
    else:
        with pytest.raises(SystemExit) as error:
            evidence.main()
        assert error.value.code == 1
    output = capsys.readouterr()
    assert json.loads(output.out) == report
    assert ("Historical acceptance failed" in output.err) == (not ok)


def test_seal_batch_pages_does_not_leak_between_runs(monkeypatch):
    from run_validation import configure_runtime

    key = "INQUANT_V2_SEAL_BATCH_PAGES"
    monkeypatch.setattr(os, "environ", {key: "128"})
    args = SimpleNamespace(mode="fused", donor="torch", direct_write=False, tile=32, seal_batch_pages=None)
    configure_runtime(args)
    assert key not in os.environ
    args.seal_batch_pages = 512
    configure_runtime(args)
    assert os.environ[key] == "512"
    args.seal_batch_pages = None
    configure_runtime(args)
    assert key not in os.environ
