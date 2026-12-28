"""Guard V2 benchmark pairing, byte accounting, and shard recovery."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.mark.parametrize("mode", ["InQuant_DCU", "fused"])
def test_inquant_dcu_command_preserves_report_mode(tmp_path, monkeypatch, mode):
    from run_validation import arguments, method_label

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_validation.py", "--model", str(tmp_path), "--mode", mode,
                                      "--output", str(tmp_path / "results.json"), "--borrow-pairs", "adaptive"])

    parsed = arguments()
    assert parsed.mode == "fused"
    assert method_label(parsed.mode) == "InQuant_DCU"


def test_timing_row_supports_legacy_results_and_rejects_changed_wall_time():
    from compare_validation import request_e2e_s

    row = {"trial": "32703-0", "ttft_s": 2.5, "mean_decode_s": 0.05, "output_tokens": 32}
    assert request_e2e_s(row) == pytest.approx(4.05)
    assert request_e2e_s({**row, "e2e_s": 4.05}) == pytest.approx(4.05)
    with pytest.raises(ValueError, match="Inconsistent"):
        request_e2e_s({**row, "e2e_s": 4.5})


@pytest.mark.parametrize("explicit_e2e", [False, True])
@pytest.mark.parametrize("first,decode", [
    (-0.1, 1.1 / 31), (0, 1 / 31), (2, -1 / 31), (1, -1e-12),
    (float("nan"), 0), (1, float("inf")), (True, 0), (1, False),
])
def test_invalid_timing_components_are_rejected_without_a_trace(first, decode, explicit_e2e):
    from compare_validation import request_e2e_s

    row = dict(trial="255-0", ttft_s=first, mean_decode_s=decode, output_tokens=32)
    if explicit_e2e:
        row["e2e_s"] = 1.0
    with pytest.raises(ValueError, match="timing"):
        request_e2e_s(row)


def test_merged_delivery_permits_zero_decode_but_not_a_late_first_token():
    from compare_validation import request_e2e_s

    row = dict(trial="255-0", ttft_s=1.0, mean_decode_s=0.0, output_tokens=32)
    assert request_e2e_s(row) == request_e2e_s(dict(row, e2e_s=1.0)) == 1.0
    for elapsed in (0.9999999, float("inf"), float("nan"), True):
        with pytest.raises(ValueError, match="timing"):
            request_e2e_s(dict(row, e2e_s=elapsed))


def test_timing_pair_requires_same_frozen_context():
    from compare_validation import paired_requests

    row = {"trial": "4095-0", "prompt_tokens": 4095, "prompt_sha256": "input", "output_tokens": 128}
    baseline = {"config": {"model": "locked", "decode_tokens": 128}, "requests": [row], "versions": {},
                "cache": {"device": "test device"}, "max_model_len": 32768}
    assert list(paired_requests(baseline, baseline)) == [(row, row)]
    with pytest.raises(ValueError, match="max_model_len"):
        list(paired_requests(baseline, {**baseline, "max_model_len": 4223}))
    with pytest.raises(ValueError, match="duplicate"):
        list(paired_requests(baseline, {**baseline, "requests": [row, row]}))


def test_delivery_reports_latency_without_counting_it_as_an_acceptance_cell():
    from recompute_delivery import EVIDENCE, recompute

    evidence = json.loads(EVIDENCE.read_bytes())
    before = recompute(evidence)
    rounds = evidence["models"]["Qwen2.5-7B-Instruct"]["e2e"]["arms"]
    for row in rounds["round1-fused"]["requests"]:
        row[3] *= 2
    after = recompute(evidence)

    assert after["totals"] == before["totals"] == {
        "primary": {"passed": 25, "total": 25},
        "core": {"passed": 15, "total": 15},
        "72b": {"passed": 5, "total": 5},
    }
    assert after["acceptance"] == {"primary_passed": True, "72b_all_cells_passed": True}
    model = after["models"]["Qwen2.5-7B-Instruct"]
    assert set(model["cells"]) == {"gsm8k", "math500", "ruler_32k", "input_32k", "kvpress_space"}
    round1 = model["latency"]["rounds"][0]
    previous_round = before["models"]["Qwen2.5-7B-Instruct"]["latency"]["rounds"][0]
    assert round1["fused_over_bf16"] == pytest.approx(2 * previous_round["fused_over_bf16"])
    assert "passed" not in round1


@pytest.mark.parametrize("lost_fifths", [149, 150, 151])
def test_ruler_loss_is_inclusive_at_three_points(lost_fifths):
    from recompute_delivery import ruler_result

    whole, fraction = divmod(lost_fifths, 5)
    vt = [[1, 0]] * whole + [[1, (5 - fraction) / 5]] + [[1, 1]] * (499 - whole)
    report = ruler_result({"niah_multikey_1": [[1, 1]] * 500, "vt": vt})
    assert report["loss_pp"] == lost_fifths / 50
    assert report["passed"] == (lost_fifths <= 150)


@pytest.mark.parametrize("saved", [19, 20, 21])
def test_snapkv_savings_must_reach_twenty_percent_on_both_requests(saved):
    from recompute_delivery import space_result

    rows = [[32640, 128, 100, 80], [32640, 128, 100, 100 - saved]]
    report = space_result({"requests": rows})
    assert report["reductions"] == [0.2, saved / 100]
    assert report["passed"] == (saved >= 20)


@pytest.mark.parametrize("model", ["Qwen3-14B", "Qwen2.5-72B-Instruct"])
@pytest.mark.parametrize("index", [2, 3])
def test_snapkv_rejects_single_rank_bytes_for_either_method(model, index):
    from recompute_delivery import EVIDENCE, recompute

    evidence = json.loads(EVIDENCE.read_bytes())
    row = evidence["models"][model]["snapkv"]["requests"][1]
    row[index] //= 2 if model == "Qwen3-14B" else 4
    with pytest.raises(ValueError, match="SnapKV"):
        recompute(evidence)


@pytest.mark.parametrize("arm,minimum", [("bf16-32k", 512), ("fused-32k", 513), ("fused-small-32k", 513)])
def test_72b_capacity_checks_each_rank_and_both_requests(arm, minimum):
    from recompute_delivery import ADDENDUM, EVIDENCE, capacity_result

    capacity = json.loads(EVIDENCE.read_bytes())["models"][ADDENDUM]["capacity"]
    row = capacity["arms"][arm]
    width = row["page_bytes_by_rank"][-1]
    extent = minimum * 80 * width
    pools = row["pool_reserved_bytes_by_rank"]
    for size in (extent, (extent + 4095) // 4096 * 4096):
        pools[-1] = size
        assert capacity_result(capacity)["passed"]
    for size in (extent - 80 * width, extent + 1):
        pools[-1] = size
        with pytest.raises(ValueError, match="capacity"):
            capacity_result(capacity)
    pools[-1] = extent
    row["page_bytes_by_rank"][-1] //= 2
    with pytest.raises(ValueError, match="accounting"):
        capacity_result(capacity)
    row["page_bytes_by_rank"][-1] = width
    row["effective_kv_bytes"][1] //= 4
    with pytest.raises(ValueError, match="accounting"):
        capacity_result(capacity)


def test_core_coverage_is_required_even_when_the_primary_total_is_above_minimum():
    from recompute_delivery import EVIDENCE, recompute

    evidence = json.loads(EVIDENCE.read_bytes())
    scores = evidence["models"]["Qwen2.5-7B-Instruct"]["math"]["gsm8k"]
    scores["fused"] = "0" * len(scores["fused"])

    result = recompute(evidence)
    assert result["totals"]["primary"] == {"passed": 24, "total": 25}
    assert result["totals"]["core"] == {"passed": 14, "total": 15}
    assert result["acceptance"] == {"primary_passed": False, "72b_all_cells_passed": True}


@pytest.mark.parametrize(
    ("error", "kind", "passes"),
    [(ValueError("invalid input"), "invalid_input", True),
     (RuntimeError("GPU runtime failure"), "runtime_failure", True),
     (NameError("missing name"), "unexpected_error", False)],
)
def test_dcu_check_preserves_error_type_traceback_and_optional_status(error, kind, passes):
    from dcu_check_result import checks_passed, record_check

    rows = []
    errors = ((ValueError, "invalid_input"), (RuntimeError, "runtime_failure"))
    with record_check(rows, errors, required=False, check="optional"):
        raise error
    assert rows[0]["error_kind"] == kind
    assert not rows[0]["passed"]
    assert type(error).__name__ in rows[0]["traceback"] and str(error) in rows[0]["traceback"]
    assert checks_passed(rows) is passes


@pytest.mark.parametrize(
    ("report", "child_code"),
    [(None, 7), (b"[]", 0), (b"{}", 0), (b'{"checks": [{}]}', 0),
     (b'{"checks": [{"check":"decode","required":true}]}', 0), (b"\xff", 0)],
)
def test_dcu_audit_records_exit_even_with_missing_or_invalid_report(tmp_path, monkeypatch, report, child_code):
    from run_dcu_audit import Step, execute
    import run_dcu_audit

    if report is not None:
        (tmp_path / "operators.json").write_bytes(report)
    monkeypatch.setattr(run_dcu_audit.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=child_code))

    assert execute([Step("operators", ("unused",))], tmp_path, {}) == (child_code or 1)
    lines = (tmp_path / "steps.jsonl").read_text(encoding="utf-8").splitlines()
    started, finished = [json.loads(line) for line in lines]
    assert started["status"] == "running"
    assert finished["status"] == "finished" and finished["return_code"] == child_code
    assert finished["operator_report_error"]


def test_snapkv_counts_floor_window_and_appended_tokens():
    from compare_kvpress import snapkv_tokens

    assert snapkv_tokens(32703, 32, 0.5, 64) == (16351, 16382)
    assert snapkv_tokens(32640, 128, 0.5, 64) == (16320, 16447)
    assert snapkv_tokens(128, 32, 0.5, 64) == (128, 159)


def test_model_input_inventory_supports_a_fast_tokenizer_without_duplicate_assets(tmp_path):
    from prepare_quality import MODEL_INPUT_FILES, model_input_hashes

    for name in MODEL_INPUT_FILES:
        (tmp_path / name).write_bytes(name.encode())
    assert tuple(model_input_hashes(tmp_path)) == MODEL_INPUT_FILES
    (tmp_path / "vocab.json").write_bytes(b"different auxiliary data")
    assert "vocab.json" in model_input_hashes(tmp_path)


def test_request_usage_checks_page_after_read_order_and_worker_counters():
    from run_quality import checked_usage

    before = [{"prefill_calls": 1, "decode_calls": 5}]
    after = [{"prefill_calls": 2, "decode_calls": 7, "active_tokens": 65, "sealed_pages": 1}]
    assert checked_usage(before, after, 63, 3, 64) == 1
    with pytest.raises(RuntimeError, match="counters"):
        checked_usage(before, [{**after[0], "sealed_pages": 0}], 63, 3, 64)


def test_shard_preserves_committed_rows_and_rejects_a_new_protocol(tmp_path):
    from run_quality import committed_slots, open_shard

    path = tmp_path / "quality.sqlite"
    header = {"source_sha256": "old"}
    sample = {"id": "1", "prompt_sha256": "p", "input_ids": [1], "max_new_tokens": 8}
    row = {"id": "1", "prompt_sha256": "p", "input_tokens": 1, "slot": 0,
           "max_new_tokens": 8, "output_token_ids": [9], "output_tokens": 1, "finish_reason": "stop"}
    db = open_shard(path, header)
    with db:
        db.execute("INSERT INTO records VALUES (?, ?, ?)", (0, row["id"], json.dumps(row)))
    with pytest.raises(RuntimeError, match="interrupted"), db:
        db.execute("DELETE FROM records")
        raise RuntimeError("interrupted")
    db.close()
    db = open_shard(path, header)
    try:
        assert committed_slots(db, [sample], 0, 1) == {0: row}
    finally:
        db.close()
    with pytest.raises(ValueError, match="different"):
        open_shard(path, {"source_sha256": "new"})


def test_shard_commit_waits_for_transient_read_transaction(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing
    import sqlite3
    from threading import Event
    from time import sleep

    from run_quality import open_shard

    path = tmp_path / "quality.sqlite"
    reading, committing = Event(), Event()

    def read_snapshot():
        with closing(sqlite3.connect(path)) as reader:
            reader.execute("BEGIN")
            assert reader.execute("SELECT COUNT(*) FROM records").fetchone() == (0,)
            reading.set()
            assert committing.wait(2)
            sleep(0.1)

    with closing(open_shard(path, {"source_sha256": "test"})) as writer, ThreadPoolExecutor(max_workers=1) as pool:
        snapshot = pool.submit(read_snapshot)
        assert reading.wait(2)
        writer.set_trace_callback(lambda sql: committing.set() if sql == "COMMIT" else None)
        with writer:
            writer.execute("BEGIN IMMEDIATE")
            writer.execute("INSERT INTO records VALUES (?, ?, ?)", (0, "first", "{}"))
        snapshot.result(timeout=2)
        assert writer.execute("SELECT COUNT(*) FROM records").fetchone() == (1,)
