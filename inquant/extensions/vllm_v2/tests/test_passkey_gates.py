"""Regression tests for request-level evidence and combined DCU audit exit status."""
import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def delta(tokens, *, trial="255-0", prompt=(1, 2, 3), index=0, finished=False, reason=None):
    output = SimpleNamespace(index=index, token_ids=tokens, finish_reason=reason)
    return SimpleNamespace(request_id=trial, prompt_token_ids=prompt, finished=finished, outputs=[output])


def stream(frames, *, record=True):
    from run_validation import collect_stream

    async def generate(inputs, params, trial):
        for frame in frames:
            yield frame

    return asyncio.run(collect_stream(SimpleNamespace(generate=generate), [1, 2, 3],
                                      SimpleNamespace(max_tokens=4), "255-0", record_stream=record))


@pytest.mark.parametrize("record", [True, False])
def test_only_nonempty_deltas_count_as_deliveries(monkeypatch, record):
    clock = iter([5., 6., 9.])
    monkeypatch.setattr("run_validation.perf_counter", lambda: next(clock))
    result = stream([delta([]), delta([1, 2]), delta([]), delta([9, 3], prompt=[1, 2, 3]),
                     delta([], finished=True, reason="length")], record=record)
    assert result["output_token_ids"] == [1, 2, 9, 3]
    assert result["finish_reason"] == "length"
    assert result["ttft_s"] == result["mean_decode_s"] == 1.
    assert result["e2e_s"] == 4.
    if record:
        assert result["stream_updates"] == [dict(elapsed_s=1., token_count=2),
                                             dict(elapsed_s=4., token_count=2)]
    else:
        assert "stream_updates" not in result


@pytest.mark.parametrize("bad_delta", [
    dict(trial="warmup"), dict(index=1), dict(index=False),
    dict(prompt=None), dict(prompt=[1, 2]), dict(prompt=[1, 3, 2]),
    dict(reason="length"), dict(finished=True), dict(finished=True, reason="length"),
])
@pytest.mark.parametrize("tokens", [[], [2]])
def test_check_even_empty_and_intermediate_deltas(tokens, bad_delta):
    tail = [9, 3] if tokens else [2, 9, 3]
    with pytest.raises(RuntimeError):
        stream([delta([1]), delta(tokens, **bad_delta), delta(tail, finished=True, reason="length")])


@pytest.mark.parametrize("size", [0, 2])
def test_stream_requires_a_single_sequence(size):
    frame = delta([1, 2, 9, 3], finished=True, reason="length")
    frame.outputs *= size
    with pytest.raises(RuntimeError, match="one output sequence"):
        stream([frame])


@pytest.mark.parametrize("tail", [
    [], [delta([])], [delta([], reason="length")], [delta([], finished=True)],
    [delta([], finished=True, reason="stop")],
    [delta([], finished=True, reason="length"), delta([])],
    [delta([], finished=True, reason="length"), delta([], finished=True, reason="length")],
])
def test_stream_requires_exactly_one_terminal_length_frame(tail):
    with pytest.raises(RuntimeError):
        stream([delta([1, 2, 9, 3]), *tail])


@pytest.mark.parametrize("changed", ["submission", "echo", "replaced_echo"])
def test_stream_rechecks_shared_lists_against_independent_input(changed):
    from run_validation import collect_stream

    ids = [1, 2, 3]

    async def generate(inputs, params, trial):
        echo = inputs["prompt_token_ids"].copy()
        yield delta([1, 2], prompt=echo)
        target = inputs["prompt_token_ids"] if changed == "submission" else echo
        target[1] = 4
        if changed == "replaced_echo":
            yield delta([], prompt=echo)
            echo = inputs["prompt_token_ids"].copy()
        yield delta([9, 3], prompt=echo, finished=True, reason="length")

    with pytest.raises(RuntimeError, match="Prompt changed"):
        asyncio.run(collect_stream(SimpleNamespace(generate=generate), ids,
                                   SimpleNamespace(max_tokens=4), "255-0", record_stream=False))
    assert ids == [1, 2, 3]


class Tokenizer:
    eos_token_id = 9
    all_special_tokens = ["<|endoftext|>"]

    def get_vocab(self):
        return {str(i): i for i in (1, 2, 3, 4, 5, 7, 8, 9)}

    def convert_tokens_to_ids(self, name):
        return 8

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return "".join({1: "1", 2: "2", 3: "3", 4: "\n", 5: " and 3"}[i] for i in ids)


@pytest.mark.parametrize("ids,want", [
    ([1, 2, 9, 3], True), ([4, 1, 2, 4, 8, 3], True), ([1, 2], True),
    ([9, 1, 2], False), ([1, 2, 5, 9], False), ([1, 2, 3, 7], False), ([1, 7, 2], False),
])
def test_only_the_exact_pre_eos_answer_counts(ids, want):
    from run_validation import passkey_result, passkey_stops

    stops = passkey_stops(Tokenizer(), {"eos_token_id": [7, 9]})
    assert stops == [7, 8, 9]
    assert passkey_result(Tokenizer(), ids, stops, 12)["correct"] is want


@pytest.mark.parametrize("ids", [[1, 6, 2, 9], [1, 2, 9, 6], [1, 2, 999999], [True, 2, 9]])
def test_reject_unmapped_tokens_including_holes_and_post_eos(ids):
    from run_validation import passkey_result

    with pytest.raises(ValueError, match="Unmapped token"):
        passkey_result(Tokenizer(), ids, [9], 12)


@pytest.mark.parametrize("unknown", [6, 999999])
def test_comparison_rejects_unmapped_token_after_eos(unknown):
    from compare_validation import check_protocol

    data = report()
    data["requests"][0].update(output_token_ids=[1, 2, 9, unknown])
    with pytest.raises(ValueError, match="Unmapped token"):
        check_protocol(data, tokenizer=Tokenizer())


def report():
    from run_validation import PASSKEY_PROTOCOL

    def row(trial):
        return dict(trial=trial, prompt_tokens=255, prompt_sha256="d" * 64, passkey=12,
                    correct=True, answer_before_eos="12", answer_token_ids=[1, 2],
                    output_tokens=4, output_token_ids=[1, 2, 9, 3], finish_reason="length",
                    text="12\n3", ttft_s=1., mean_decode_s=1.)
    return dict(config=dict(mode="reference", keys=[12], prompt_lengths=[255], repetitions=1,
                            decode_tokens=4, diagnostic_only=False),
                requests=[row("255-0")], warmup_requests=[row("warmup")], build_sha256="a" * 64,
                passkey_protocol=PASSKEY_PROTOCOL, passkey_stop_token_ids=[9])


@pytest.mark.parametrize("which", ["requests", "warmup_requests", "profile_request"])
def test_failed_request_is_persisted_before_nonzero_exit(which, tmp_path):
    from run_validation import finish_validation
    from compare_validation import check_protocol

    data = report()
    if which == "profile_request":
        data["config"]["profile_trace"] = "trace.json.gz"
        data["profile_request"] = dict(data["requests"][0], trial="profile-255", correct=False)
    else:
        data[which][0]["correct"] = False
    path = tmp_path / "result.json"
    with pytest.raises(SystemExit, match="Failed passkey"):
        finish_validation(path, data)
    assert json.loads(path.read_bytes()) == data
    with pytest.raises(ValueError, match="Failed passkey"):
        check_protocol(data)


@pytest.mark.parametrize("defect", [
    {"answer_before_eos": "1"}, {"passkey": 13}, {"answer_token_ids": [1]}, {"finish_reason": "error"},
    {"output_token_ids": [3, 2, 9, 3]}, {"text": "99999"},
    {"output_token_ids": [9, 1, 2, 3]}, {"output_token_ids": None}, {"output_token_ids": [1, 2]},
])
def test_true_flag_cannot_override_invalid_evidence(defect):
    from compare_validation import check_protocol

    data = report()
    check_protocol(data)
    data["requests"][0].update(defect)
    with pytest.raises(ValueError):
        check_protocol(data)


@pytest.mark.parametrize("group", ["requests", "warmup_requests"])
def test_comparison_redecodes_the_exact_prefix(group):
    from compare_validation import check_protocol

    data = report()
    # A digit after EOS is allowed. The same digit before EOS invalidates the answer.
    check_protocol(data, tokenizer=Tokenizer())
    data[group][0].update(output_token_ids=[1, 2, 3, 9], answer_token_ids=[1, 2, 3], text="123")
    with pytest.raises(ValueError, match="Decoded answer"):
        check_protocol(data, tokenizer=Tokenizer())


@pytest.mark.parametrize("defect,expected", [
    ("missing", "result.log"), ("truncated", "incomplete_or_repeated_shutdown"),
    ("forced", "forced_worker_exit"), ("finalizer", "async_llm_finalizer"),
    ("mismatch", "missing_or_mismatched_result"), ("duplicate", "missing_or_mismatched_result"),
    ("early", "result_before_shutdown"), ("protocol", "passkey protocol"),
])
def test_comparison_checks_the_matching_child_log_before_printing(
        tmp_path, monkeypatch, capsys, defect, expected):
    from compare_validation import load_result, main
    from run_validation import finish_validation

    data = report()
    if defect == "protocol":
        del data["passkey_protocol"]
    path = tmp_path / "result.json"
    finish_validation(path, data)
    marker = capsys.readouterr().err
    log = path.with_suffix(".log")
    ok = "INQUANT_SHUTDOWN_BEGIN timeout=60.0\n[shutdown] MPClient: complete\nINQUANT_SHUTDOWN_END\n"
    if defect != "missing":
        log.write_text(ok + marker, encoding="utf-8")
        if defect != "protocol":
            assert load_result(path) == data
    if defect == "mismatch":
        path.write_bytes(path.read_bytes() + b"\n")
    elif defect not in ("missing", "protocol"):
        log.write_text({
            "truncated": ok.split("INQUANT_SHUTDOWN_END")[0],
            "forced": ok + marker + "[shutdown] Process manager: force killing remaining process\n",
            "finalizer": ok + marker + "Exception ignored in: <function AsyncLLM.__del__>\n",
            "duplicate": ok + marker * 2,
            "early": marker + ok,
        }[defect], encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["compare_validation.py", str(path)])
    with pytest.raises(SystemExit) as exc:
        main()
    captured = capsys.readouterr()
    assert exc.value.code == 2 and not captured.out and expected in captured.err


def test_uniform_misses_are_only_permitted_in_explicit_diagnostics(tmp_path, monkeypatch, capsys):
    from run_validation import arguments, finish_validation
    from compare_validation import check_protocol

    (tmp_path / "config.json").write_text("{}")
    path = tmp_path / "output.json"
    args = ["run_validation.py", "--model", str(tmp_path), "--output", str(path), "--diagnostic-only", "--mode"]
    monkeypatch.setattr(sys, "argv", [*args, "InQuant_DCU"])
    with pytest.raises(SystemExit):
        arguments()
    monkeypatch.setattr(sys, "argv", [*args, "uniform"])
    assert arguments().diagnostic_only
    data = report()
    data["config"].update(mode="uniform", diagnostic_only=True)
    data["requests"][0].update(correct=False, answer_before_eos="1")
    finish_validation(path, data)
    assert "Diagnostic only" in capsys.readouterr().err
    with pytest.raises(ValueError, match="Failed passkey"):
        check_protocol(json.loads(path.read_bytes()))
    data["config"]["mode"] = "fused"
    with pytest.raises(SystemExit, match="Failed passkey"):
        finish_validation(path, data)
    data = report()
    data["config"].update(mode="uniform", diagnostic_only=True)
    with pytest.raises(ValueError, match="Diagnostic-only"):
        check_protocol(data)


def test_audit_keeps_diagnostics_separate_and_checks_adaptive_path(tmp_path, monkeypatch):
    from run_dcu_audit import plan
    from run_validation import arguments

    (tmp_path / "config.json").write_text("{}")
    for diagnostic in (True, False):
        steps = {step.name: step.command for step in plan("all", tmp_path, tmp_path,
                                                        uniform_diagnostic=diagnostic)}
        for cmd in steps.values():
            if cmd[1].endswith("run_validation.py"):
                monkeypatch.setattr(sys, "argv", list(cmd[1:]))
                assert arguments().model == tmp_path
        assert ("--diagnostic-only" in steps["uniform"]) is diagnostic
        assert str(tmp_path / "uniform.json") not in steps["comparison"]
        for name in ("smoke-reference", "reference", "InQuant_DCU"):
            cmd = steps[name]
            assert cmd[cmd.index("--borrow-pairs") + 1] == "adaptive"
            assert cmd[cmd.index("--value-backend") + 1] == "triton"
            assert "--diagnostic-only" not in cmd


@pytest.mark.parametrize("flag,required,kind", [(True, True, "comparison_failure"),
                                                  (True, False, "unexpected_error"),
                                                  (False, False, "compile_failure")])
def test_failed_operator_cannot_hide_behind_zero_exit(tmp_path, monkeypatch, flag, required, kind):
    import run_dcu_audit as audit

    data = dict(passed=flag, checks=[dict(check="decode", required=required, passed=False, error_kind=kind)])
    (tmp_path / "operators.json").write_text(json.dumps(data))
    monkeypatch.setattr(audit.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    assert audit.execute([audit.Step("operators", ("unused",))], tmp_path, {}) == 1
    last = json.loads((tmp_path / "steps.jsonl").read_text().splitlines()[-1])
    assert last["return_code"] == 0 and "Operator report failed" in last["operator_report_error"]
    assert last["failures"] == [dict(check="decode", required=required, error_kind=kind)]


@pytest.mark.parametrize("marked", [True, False])
def test_audit_diagnostic_is_recorded_and_must_be_explicit(tmp_path, monkeypatch, marked):
    import run_dcu_audit as audit

    data = dict(config=dict(mode="uniform", diagnostic_only=marked), requests=[dict(correct=False)])
    (tmp_path / "uniform.json").write_text(json.dumps(data))
    monkeypatch.setattr(audit.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    step = audit.Step("uniform", ("unused", "--diagnostic-only"))
    assert audit.execute([step], tmp_path, {}) == (0 if marked else 1)
    last = json.loads((tmp_path / "steps.jsonl").read_text().splitlines()[-1])
    if marked:
        assert last["diagnostic_only"] and last["passkey_correct"] == 0 and last["passkey_total"] == 1
    else:
        assert "diagnostic_report_error" in last
