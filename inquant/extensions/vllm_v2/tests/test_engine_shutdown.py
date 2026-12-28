"""Offline engine teardown for the pinned vLLM v1 MPClient."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def validation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_validation

    class Engine:
        @classmethod
        def from_engine_args(cls, args):
            engine = cls()
            engine.calls = args
            return engine

        def shutdown(self, timeout=None):
            self.calls.append(timeout)
            if self.fail:
                raise TypeError("backend failure")
            print("[shutdown] MPClient: complete", file=sys.stderr)

        fail = False

        def __del__(self):
            self.shutdown()

    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm", SimpleNamespace(AsyncLLM=Engine))
    return run_validation


@pytest.mark.parametrize("limit,expected", [(None, 60.0), (0.0, 0.0), (2.5, 2.5)])
def test_only_one_shutdown_after_success(validation, capsys, limit, expected, tmp_path):
    calls = []
    engine = validation.create_async_engine(calls)
    engine.shutdown(timeout=limit)
    engine.fail = True
    engine.__del__()
    assert calls == [expected]
    log = tmp_path / "run.log"
    log.write_text(capsys.readouterr().err, encoding="utf-8")
    assert validation.shutdown_issues(log) == []


def test_failure_propagates_and_allows_retry(validation):
    engine = validation.create_async_engine([])
    engine.fail = True
    with pytest.raises(TypeError, match="backend failure"):
        engine.shutdown()
    engine.fail = False
    engine.shutdown()
    assert engine.calls == [60.0, 60.0]


def test_unwritable_log_does_not_prevent_shutdown(validation, monkeypatch):
    class BrokenLog:
        def write(self, data):
            raise BrokenPipeError("closed")

    engine = validation.create_async_engine([])
    with monkeypatch.context() as patch:
        patch.setattr(validation, "sys", SimpleNamespace(stderr=BrokenLog()))
        with pytest.raises(BrokenPipeError, match="closed"):
            engine.shutdown()
    engine.__del__()
    assert engine.calls == [60.0]


OK = "INQUANT_SHUTDOWN_BEGIN timeout=60.0\n[shutdown] MPClient: complete\nINQUANT_SHUTDOWN_END\n"


@pytest.mark.parametrize("log,problem", [
    (OK, None),
    (OK * 2, "incomplete_or_repeated_shutdown"),
    ("", "incomplete_or_repeated_shutdown"),
    (OK.replace("[shutdown] MPClient: complete", ""), "incomplete_or_repeated_shutdown"),
    (OK + "Exception ignored in: <function AsyncLLM.__del__ at 0x123>\n", "async_llm_finalizer"),
    ("[shutdown] Process manager: force killing remaining process EngineCore pid 10\n" + OK, "forced_worker_exit"),
    (OK + "[shutdown] Executor: workers still running after SIGTERM; sending SIGKILL count=2\n",
     "forced_worker_exit"),
])
def test_audit_reads_log_after_child_exits(validation, tmp_path, monkeypatch, log, problem):
    import run_dcu_audit as audit

    def simulate(cmd, *, stdout, **kwargs):
        stdout.write(log.encode())
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(audit.subprocess, "run", simulate)
    monkeypatch.setattr(audit, "verify_generation", lambda *args: {})
    step = audit.Step("bf16", ("python", "run_validation.py"))
    assert audit.execute([step], tmp_path, {}) == int(problem is not None)
    status = json.loads((tmp_path / "steps.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert status["return_code"] == 0
    assert status["shutdown_issues"] == ([problem] if problem else [])
