"""Exercise quality checkpoints with SQLite and synthetic HCU Worker reports."""
import asyncio
from contextlib import closing
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from inquant.evaluation import GSM8K_GRADER, fingerprint


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def cases(*lengths):
    rows = []
    for i, length in enumerate(lengths):
        ids = [i + 1] * length
        rows.append(dict(id=str(i), input_ids=ids, prompt_sha256=fingerprint(ids), answer="3", max_new_tokens=8))
    return dict(model="fixture", dataset="gsm8k", max_model_len=128, full_math_test_split=False, samples=rows)


def prediction(sample, slot, mode, tp=1):
    tokens = len(sample["input_ids"])
    row = dict(id=sample["id"], prompt_sha256=sample["prompt_sha256"], slot=slot, input_tokens=tokens,
               max_new_tokens=8, output_token_ids=[1, 2], output_tokens=2, finish_reason="stop",
               prediction=r"\boxed{3}", compressed_read_steps=0)
    if mode != "bf16":
        row.update(compressed_read_steps=int(tokens >= 64), sealed_pages_by_rank=[(tokens + 1) // 64] * tp)
    return row


def cache(mode, requests, sealed, decode):
    layer = dict(name="layer0", page_bytes=32768, backend="FLASH_ATTN", dtype="torch.bfloat16")
    if mode != "bf16":
        layer.update(page_bytes=7488, backend="CUSTOM", dtype="torch.uint8", shape=[10, 1, 1, 7488],
                     prefill_calls=requests, decode_calls=decode, donor_policy="min_error", borrow_pairs="adaptive",
                     value_backend="triton", adaptive_k_writer="triton", seal_batch_pages=128)
        if sealed:
            layer.update(adaptive_k={"pages_by_eight_heads": [sealed, 0], "page_heads": sealed,
                                     "borrow_pair_counts": {"8": 0, "16": sealed},
                                     "mean_mse": {"8": 1.0, "16": 0.0, "selected": 0.0}})
    return dict(worker="vllm_hcu.Mock", runner="test", model_runner_v2=True, pool_pages=10,
                pool_reserved_bytes=layer["page_bytes"] * 10, block_size=64, device="DCU",
                decode_workspace_bytes=512 if decode and mode == "fused" else 0, layers=[layer])


@pytest.fixture
def checkpoint(monkeypatch, tmp_path):
    import run_quality as rq

    data = cases(65, 65, 65)
    args = SimpleNamespace(model="fixture", mode="fused", tensor_parallel_size=1, start=0, stop=3)
    rq.quality_settings(args)
    log = SimpleNamespace(generated=[], workers=0, fail=None)

    class Engine:
        def __init__(self):
            log.workers += 1
            self.calls = 0

        async def collective_rpc(self, name):
            if name == "inquant_v2_request_stats":
                return [{}]
            assert name == "inquant_v2_report"
            if self.calls and log.fail == "crash":
                raise RuntimeError("interrupted after the last insertion")
            report = cache("fused", self.calls, self.calls, self.calls)
            if self.calls and log.fail == "workspace":
                report["decode_workspace_bytes"] = 0
            return [report]

        def shutdown(self):
            pass

    async def generate(engine, args, case, slot, previous):
        log.generated.append(slot)
        if slot == log.fail:
            raise RuntimeError("interrupted during generation")
        engine.calls += 1
        return prediction(case, slot, args.mode), previous

    monkeypatch.setattr(rq, "create_engine", lambda *a, **kw: Engine())
    monkeypatch.setattr(rq, "generate", generate)
    monkeypatch.setattr(rq, "tensor_parallel_shape", lambda *a: (1, 128, 1))

    def run(failure=None):
        log.fail = failure
        existing = rq.committed_slots(db, data["samples"], 0, 3)
        return asyncio.run(rq.run(args, data, db, existing, "verified_receipt"))

    with closing(rq.open_shard(tmp_path / "test.db", {"mode": "fused"})) as db:
        yield run, db, log, data


@pytest.mark.parametrize("failure", ["crash", "workspace"])
def test_failed_final_check_cannot_certify_old_responses(checkpoint, failure):
    run, db, log, _ = checkpoint
    with pytest.raises(RuntimeError, match="workspace|interrupted"):
        run(failure)
    assert db.execute("SELECT count(*) FROM records").fetchone() == (0,)
    assert db.execute("SELECT value FROM metadata WHERE key = 'verified_receipt'").fetchone() is None
    run()
    assert log.generated == [0, 1, 2, 0, 1, 2]


def test_only_verified_batches_survive_resume(checkpoint, monkeypatch):
    import run_quality as rq

    run, db, log, _ = checkpoint
    monkeypatch.setattr(rq, "BATCH_SIZE", 2)
    with pytest.raises(RuntimeError, match="interrupted"):
        run(2)
    assert db.execute("SELECT count(*) FROM records").fetchone() == (2,)
    result = run()
    assert log.generated == [0, 1, 2, 2]
    assert [batch["slice"] for batch in result["execution_batches"]] == [[0, 2], [2, 3]]
    assert run() == result and log.workers == 2
    row = json.loads(db.execute("SELECT row FROM records WHERE slot = 0").fetchone()[0])
    row["prediction"] = "different answer"
    with db:
        db.execute("UPDATE records SET row = ? WHERE slot = 0", (json.dumps(row),))
    with pytest.raises(ValueError, match="receipt"):
        run()


def test_legacy_receipt_without_ranges_cannot_skip_rows(checkpoint):
    run, db, log, data = checkpoint
    with db:
        for i, sample in enumerate(data["samples"]):
            row = prediction(sample, i, "fused")
            db.execute("INSERT INTO records VALUES (?, ?, ?)", (i, row["id"], json.dumps(row)))
        db.execute("INSERT INTO metadata VALUES ('verified_receipt', ?)", ('{"cache_by_rank":[]}',))
    run()
    assert log.generated == [0, 1, 2]


def arm(payload, mode, *, stop=1):
    from run_quality import digest

    data = json.loads(payload)
    header = dict(mode=mode, model=data["model"], dataset=data["dataset"], max_model_len=128, platform="dcu",
                  value_group_size=64, block_size=64, tensor_parallel_size=2, placement="DCU pair",
                  source_sha256="a" * 64, weights_manifest_sha256="b" * 64, versions={"vllm": "test"},
                  prepared_sha256=digest(payload), kv_cache_memory_bytes=2**20, slice=[0, stop])
    records = [prediction(case, i, mode, 2) for i, case in enumerate(data["samples"][:stop])]
    sealed = sum((row["input_tokens"] + 1) // 64 for row in records)
    workers = [cache(mode, stop, sealed, stop) for _ in range(2)]
    ranks = [dict(rank=i, device_index=i, world_size=2, reduced=3, device="DCU", backend="nccl") for i in range(2)]
    batch = dict(id="test", slice=[0, stop], rank_shape=[1, 128, 1], ranks=ranks, cache_by_rank=workers,
                 start_counters=[] if mode == "bf16" else [{"layer0": [0, 0, 0]} for _ in ranks])
    return dict(header=header, records=records, execution_batches=[batch], ranks=ranks, cache_by_rank=workers)


def exported(shard):
    from run_quality import batch_digest

    # Recompute the hash after mutation so each negative test exercises the
    # structural or execution check as well as file integrity.
    for batch in shard["execution_batches"]:
        batch["sha256"] = batch_digest(shard["header"], batch, shard["records"])
    return SimpleNamespace(read_bytes=lambda: json.dumps(shard).encode())


@pytest.mark.parametrize("length", [4, 63, 65])
def test_quality_pair_reports_requests_without_compressed_history(length):
    from compare_quality import compare

    payload = json.dumps(cases(length)).encode()
    report = compare(payload, [exported(arm(payload, "bf16"))], [exported(arm(payload, "fused"))], False, 0)
    assert report["grading"] == GSM8K_GRADER
    assert report["execution_verified"] and report["complete_prepared_coverage"]
    assert report["cases_without_history_reads"] == int(length < 64)


@pytest.mark.parametrize("length", [4, 65])
def test_prefill_only_completion_needs_no_decode_workspace(length):
    from compare_quality import compare

    payload = json.dumps(cases(length)).encode()
    candidate = arm(payload, "fused")
    candidate["records"][0].update(output_token_ids=[1], output_tokens=1, compressed_read_steps=0)
    for worker in candidate["cache_by_rank"]:
        worker["decode_workspace_bytes"] = 0
        worker["layers"][0]["decode_calls"] = 0
    report = compare(payload, [exported(arm(payload, "bf16"))], [exported(candidate)], False, 0)
    assert report["cases_without_history_reads"] == 1


def test_partial_comparison_requires_verified_subsets():
    from compare_quality import compare

    payload = json.dumps(cases(65, 65)).encode()
    native, candidate = [exported(arm(payload, "bf16"))], [exported(arm(payload, "fused"))]
    with pytest.raises(ValueError, match="complete cases"):
        compare(payload, native, candidate, False, 0)
    assert compare(payload, native, candidate, True, 0)["diagnostic_partial"]


@pytest.mark.parametrize("problem", [
    "abort", "premature_length", "reads", "pages", "receipt", "rank", "worker", "layers", "backend",
    "workspace", "prefill", "decode", "decisions", "counter_start", "range",
])
def test_invalid_execution_rejected_even_with_partial_coverage(problem):
    from compare_quality import compare

    payload = json.dumps(cases(65)).encode()
    candidate = arm(payload, "fused")
    row = candidate["records"][0]
    worker = candidate["cache_by_rank"][0]
    layer = worker["layers"][0]
    batch = candidate["execution_batches"][0]
    if problem == "abort":
        row["finish_reason"] = "abort"
    elif problem == "premature_length":
        row["finish_reason"] = "length"
    elif problem == "reads":
        row["compressed_read_steps"] = 0
    elif problem == "pages":
        row["sealed_pages_by_rank"] = [1, 0]
    elif problem == "receipt":
        candidate["execution_batches"] = []
    elif problem == "rank":
        candidate["ranks"][1]["rank"] = 0
    elif problem == "worker":
        candidate["cache_by_rank"].pop()
    elif problem == "layers":
        worker["layers"] = []
    elif problem == "backend":
        layer["backend"] = "FLASH_ATTN"
    elif problem == "workspace":
        worker["decode_workspace_bytes"] = 0
    elif problem == "prefill":
        layer["prefill_calls"] += 1
    elif problem == "decode":
        layer["decode_calls"] += 1
    elif problem == "decisions":
        layer["adaptive_k"] = None
    elif problem == "counter_start":
        batch["start_counters"] = []
    elif problem == "range":
        batch["slice"] = [0, 0]
    with pytest.raises(ValueError):
        compare(payload, [exported(arm(payload, "bf16"))], [exported(candidate)], True, 0)


def test_gsm8k_length_cap_is_a_scored_parse_failure():
    from compare_quality import score_records

    result, = score_records("gsm8k", [{"id": "1", "answer": "3"}],
                            [{"prediction": r"\boxed{3}", "finish_reason": "length"}])
    assert result == {"score": 0.0, "parse_failure": True}
