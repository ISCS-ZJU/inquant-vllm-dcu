"""Exercise quality checkpoints with SQLite and synthetic HCU Worker reports."""
import asyncio
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from inquant.evaluation import GSM8K_GRADER, fingerprint


QUESTIONS = [dict(id=str(i), question=f"Example {i}", answer="3") for i in range(3)]


def decoding():
    vocab = {1: r"\boxed{3}", 2: "", 17: "2", 18: "3", 151643: "", 151645: ""}

    def decode(ids, *, skip_special_tokens):
        assert skip_special_tokens
        return "".join(vocab.get(i, "") for i in ids)

    tokenizer = SimpleNamespace(decode=decode, eos_token_id=151645, all_special_tokens=["<|endoftext|>"],
                                convert_tokens_to_ids=lambda name: 151643)
    return tokenizer, frozenset(vocab)


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import compare_quality
    import prepare_quality

    monkeypatch.setitem(prepare_quality.EXPECTED_SIZES, "gsm8k", len(QUESTIONS))
    monkeypatch.setitem(prepare_quality.MATH_INVENTORY, "gsm8k", fingerprint(list(map(fingerprint, QUESTIONS))))
    monkeypatch.setattr(prepare_quality, "MATH_OUTPUT_LIMIT", 8)
    monkeypatch.setattr(compare_quality, "quality_tokenizer", lambda data, model: decoding())


def cases(*lengths):
    from prepare_quality import math_source

    rows = []
    for i, length in enumerate(lengths):
        ids = [i + 1] * length
        rows.append(dict(**QUESTIONS[i], input_ids=ids, prompt_sha256=fingerprint(ids), max_new_tokens=8))
    source = math_source("gsm8k")
    source["unselected_sha256"] = list(map(fingerprint, QUESTIONS[len(rows):]))
    return dict(model="fixture", dataset="gsm8k", max_model_len=128, source=source,
                full_math_test_split=len(rows) == len(QUESTIONS), samples=rows)


def prediction(sample, slot, mode, tp=1):
    tokens = len(sample["input_ids"])
    row = dict(id=sample["id"], prompt_sha256=sample["prompt_sha256"], slot=slot, input_tokens=tokens,
               request_id=f"quality-{slot}", response_prompt_sha256=sample["prompt_sha256"],
               max_new_tokens=8, output_token_ids=[1, 151645], output_tokens=2, finish_reason="stop",
               prediction=r"\boxed{3}", compressed_read_steps=0)
    if mode != "bf16":
        row.update(compressed_read_steps=int(tokens >= 64), sealed_pages_by_rank=[(tokens + 1) // 64] * tp)
    return row


def cache(mode, lengths, decode):
    layer = dict(name="layer0", page_bytes=32768, backend="FLASH_ATTN", dtype="torch.bfloat16")
    if mode == "bf16":
        layer.update(shape=[10, 2, 64, 1, 128], strides=[16384, 8192, 128, 128, 1], storage_offset_bytes=0)
    else:
        sealed = sum(n // 64 for n in lengths)
        active = lengths[-1] if lengths else 0
        layer.update(page_bytes=7488, backend="CUSTOM", decode_mode=mode, dtype="torch.uint8", shape=[10, 1, 1, 7488],
                     strides=[7488, 7488, 7488, 1], storage_offset_bytes=0,
                     tile=32, donor_backend="triton", direct_write=False,
                     active_tokens=active, sealed_pages=active // 64, peak_tokens=max(lengths, default=0),
                     prefill_calls=len(lengths), decode_calls=decode, donor_policy="min_error", borrow_pairs="adaptive",
                     value_backend="triton", adaptive_k_writer="triton", seal_batch_pages=128)
        if sealed:
            layer.update(adaptive_k={"pages_by_eight_heads": [sealed, 0], "page_heads": sealed,
                                     "borrow_pair_counts": {"8": 0, "16": sealed},
                                     "mean_mse": {"8": 1.0, "16": 0.0, "selected": 0.0}})
    return dict(worker="vllm_hcu.Mock", runner="test", model_runner_v2=True, pool_pages=10,
                pool_reserved_bytes=layer["page_bytes"] * 10, block_size=64, device="DCU",
                pool_storages=[dict(layers=[layer["name"]], size_bytes=layer["page_bytes"] * 10)],
                pool_descriptors=[dict(layers=[layer["name"]], size_bytes=layer["page_bytes"] * 10)],
                decode_workspace_bytes=512 if decode and mode == "fused" else 0, layers=[layer])


def corrupt_cache(report, defect):
    layer = report["layers"][-1]
    if defect == "stale":
        layer.update(active_tokens=66, sealed_pages=1)
    elif defect == "active":
        layer["active_tokens"] -= 1
    elif defect == "sealed":
        layer["sealed_pages"] += 1
    elif defect == "peak":
        layer["peak_tokens"] = 65
    elif defect == "capacity":
        # The last request fits one usable page, the longest one needs two.
        report["pool_pages"] = 2
        for i, view in enumerate(report["layers"]):
            view["shape"][0] = 2
            view["storage_offset_bytes"] = 2 * i * view["page_bytes"]
        report["pool_reserved_bytes"] = 2 * sum(view["page_bytes"] for view in report["layers"])
        for field in ("pool_storages", "pool_descriptors"):
            report[field][0]["size_bytes"] = report["pool_reserved_bytes"]
    elif defect == "shape":
        layer["shape"][0] -= 1


@pytest.fixture
def checkpoint(monkeypatch, tmp_path, request):
    import run_quality as rq

    data = cases(65, 65, 4)
    mode = getattr(request, "param", "fused")
    args = SimpleNamespace(model="fixture", mode=mode, tensor_parallel_size=1, start=0, stop=3,
                           kv_cache_memory_bytes=2**20, stop_token_ids=[151643, 151645])
    rq.quality_settings(args)
    log = SimpleNamespace(generated=[], workers=0, fail=None)

    class Engine:
        def __init__(self):
            log.workers += 1
            self.lengths = []

        async def collective_rpc(self, name):
            if name == "inquant_v2_request_stats":
                active = self.lengths[-1] if self.lengths else 0
                return [dict(active_tokens=active, sealed_pages=active // 64,
                             prefill_calls=len(self.lengths), decode_calls=len(self.lengths))]
            assert name == "inquant_v2_report"
            if self.lengths and log.fail == "crash":
                raise RuntimeError("interrupted after the last insertion")
            report = cache(mode, self.lengths, len(self.lengths))
            second = deepcopy(report["layers"][0])
            second["name"] = "layer1"
            second["storage_offset_bytes"] = report["pool_reserved_bytes"]
            report["layers"].append(second)
            report["pool_reserved_bytes"] *= 2
            for field in ("pool_storages", "pool_descriptors"):
                report[field][0].update(layers=["layer0", "layer1"], size_bytes=report["pool_reserved_bytes"])
            if self.lengths or log.fail == "capacity":
                corrupt_cache(report, log.fail)
            if self.lengths and log.fail == "workspace":
                report["decode_workspace_bytes"] = 0
            return [report]

        async def generate(self, inputs, params, trial):
            slot = int(trial.removeprefix("quality-"))
            log.generated.append(slot)
            if slot == log.fail:
                raise RuntimeError("interrupted during generation")
            prompt = inputs["prompt_token_ids"]
            self.lengths.append(len(prompt) + 1)
            output = SimpleNamespace(token_ids=[1, 151645], finish_reason="stop",
                                     text="4" if log.fail == "text" else r"\boxed{3}")
            reply = SimpleNamespace(request_id=trial, prompt_token_ids=list(prompt), finished=True, outputs=[output])
            if slot == 1:
                other = data["samples"][0]["input_ids"]
                if log.fail in ("id", "swap"):
                    reply.request_id = "quality-0"
                if log.fail in ("prompt", "swap", "mutate"):
                    reply.prompt_token_ids = list(other)
                if log.fail in ("mutate", "input"):
                    prompt[:] = other
                if log.fail in ("request_id", "prompt_token_ids"):
                    delattr(reply, log.fail)
                if log.fail == "duplicate":
                    yield reply
            yield reply

        def shutdown(self):
            pass

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params",
                        SimpleNamespace(RequestOutputKind=SimpleNamespace(FINAL_ONLY=1)))
    monkeypatch.setattr(rq, "create_engine", lambda *a, **kw: Engine())
    monkeypatch.setattr(rq, "tensor_parallel_shape", lambda *a: (1, 128, 2))

    def run(failure=None):
        log.fail = failure
        existing = rq.committed_slots(db, data["samples"], 0, 3)
        return asyncio.run(rq.run(args, data, db, existing, "verified_receipt", decoding()))

    with closing(rq.open_shard(tmp_path / "test.db", {"mode": mode})) as db:
        yield run, db, log, data


@pytest.mark.parametrize("checkpoint", ["bf16", "fused"], indirect=True)
@pytest.mark.parametrize("fault", ["id", "prompt", "swap", "input", "mutate", "request_id", "prompt_token_ids",
                                   "duplicate"])
def test_wrong_response_rolls_back_the_batch(checkpoint, fault):
    run, db, log, data = checkpoint
    original = deepcopy(data)
    with pytest.raises(RuntimeError, match="response"):
        run(fault)
    assert data == original and log.generated == [0, 1]
    assert db.execute("SELECT count(*) FROM records").fetchone() == (0,)
    assert db.execute("SELECT value FROM metadata WHERE key='verified_receipt'").fetchone() is None
    assert run() == run()
    assert log.generated == [0, 1, 0, 1, 2]
    for slot, raw in db.execute("SELECT slot, row FROM records"):
        row = json.loads(raw)
        assert row["request_id"] == f"quality-{slot}"
        assert row["response_prompt_sha256"] == fingerprint(original["samples"][slot]["input_ids"])


def test_changed_frozen_input_is_rejected_before_submission(checkpoint):
    run, db, log, data = checkpoint
    data["samples"][0]["input_ids"][0] += 1
    with pytest.raises(ValueError, match="Frozen prompt"):
        run()
    assert not log.generated


def remove_binding(row):
    del row["request_id"], row["response_prompt_sha256"]


@pytest.mark.parametrize("fault", ["id", "unknown", "prompt", "request_id", "response_prompt_sha256", "missing"])
def test_response_binding_is_checked_again_on_resume_and_pairing(checkpoint, fault):
    from compare_quality import compare
    from run_quality import batch_digest

    run, db, log, data = checkpoint
    payload = json.dumps(data).encode()
    native, candidate = (arm(payload, mode, stop=3) for mode in ("bf16", "fused"))
    receipt = run()
    batch, = receipt["execution_batches"]
    rows = [json.loads(r[0]) for r in db.execute("SELECT row FROM records ORDER BY slot")]
    for records in (rows, candidate["records"]):
        if fault == "id":
            records[1]["request_id"] = records[0]["request_id"]
        elif fault == "unknown":
            records[1]["request_id"] = "quality-1-unrelated"
        elif fault == "prompt":
            records[1]["response_prompt_sha256"] = records[0]["response_prompt_sha256"]
        elif fault == "missing":
            remove_binding(records[1])
        else:
            del records[1][fault]
    batch["sha256"] = batch_digest({"mode": "fused"}, batch, rows)
    with db:
        db.execute("UPDATE records SET row=? WHERE slot=1", (json.dumps(rows[1]),))
        db.execute("UPDATE metadata SET value=? WHERE key='verified_receipt'", (json.dumps(receipt),))
    with pytest.raises(ValueError, match="identity"):
        run()
    assert log.workers == 1
    with pytest.raises(ValueError, match="identity"):
        compare(payload, [exported(native)], [exported(candidate)], True, 0, allow_unbound=True)


@pytest.mark.parametrize("failure", ["crash", "workspace"])
def test_failed_final_check_cannot_certify_old_responses(checkpoint, failure):
    run, db, log, _ = checkpoint
    with pytest.raises(RuntimeError, match="workspace|interrupted"):
        run(failure)
    assert db.execute("SELECT count(*) FROM records").fetchone() == (0,)
    assert db.execute("SELECT value FROM metadata WHERE key = 'verified_receipt'").fetchone() is None
    run()
    assert log.generated == [0, 1, 2, 0, 1, 2]


@pytest.mark.parametrize("field", ["tokens", "sealed_pages", "prefill_calls", "decode_calls", "missing"])
def test_each_request_checks_all_compressed_layers(field):
    from inquant_vllm_v2.report import MemoryReporter

    state = SimpleNamespace(tokens=66, sealed_pages=1, prefill_calls=1, decode_calls=1)
    last = deepcopy(state)
    context = {name: SimpleNamespace(impl=SimpleNamespace(state=s)) for name, s in (("a", state), ("b", last))}
    worker = MemoryReporter()
    groups = [SimpleNamespace(layer_names=[name]) for name in context]
    worker.model_runner = SimpleNamespace(kv_cache_config=SimpleNamespace(kv_cache_groups=groups))
    worker.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=context))
    assert worker.inquant_v2_request_stats()["active_tokens"] == 66
    if field == "missing":
        del last.sealed_pages
    else:
        setattr(last, field, getattr(last, field) - 1)
    with pytest.raises(RuntimeError, match="state at b"):
        worker.inquant_v2_request_stats()


@pytest.mark.parametrize("defect", ["stale", "active", "sealed", "peak", "capacity", "shape"])
def test_bad_cache_state_cannot_be_saved_or_resumed(checkpoint, defect):
    from run_quality import batch_digest

    run, db, log, _ = checkpoint
    with pytest.raises(ValueError, match="cache state|KV pages|allocation geometry"):
        run(defect)
    assert db.execute("SELECT count(*) FROM records").fetchone() == (0,)
    assert db.execute("SELECT value FROM metadata WHERE key='verified_receipt'").fetchone() is None
    receipt = run()
    batch, = receipt["execution_batches"]
    corrupt_cache(batch["cache_by_rank"][0], defect)
    rows = [json.loads(r[0]) for r in db.execute("SELECT row FROM records ORDER BY slot")]
    batch["sha256"] = batch_digest({"mode": "fused"}, batch, rows)
    with db:
        db.execute("UPDATE metadata SET value=? WHERE key='verified_receipt'", (json.dumps(receipt),))
    with pytest.raises(ValueError, match="cache state|KV pages|allocation geometry"):
        run()
    assert log.workers == 2


def test_inconsistent_generation_cannot_be_committed_or_resumed(checkpoint):
    from run_quality import batch_digest

    run, db, _, _ = checkpoint
    with pytest.raises(ValueError, match="Prediction"):
        run("text")
    assert db.execute("SELECT count(*) FROM records").fetchone() == (0,)
    receipt = run()
    rows = [json.loads(r[0]) for r in db.execute("SELECT row FROM records ORDER BY slot")]
    rows[0]["prediction"] = "4"
    batch, = receipt["execution_batches"]
    batch["sha256"] = batch_digest({"mode": "fused"}, batch, rows)
    with db:
        db.execute("UPDATE records SET row=? WHERE slot=0", (json.dumps(rows[0]),))
        db.execute("UPDATE metadata SET value=? WHERE key='verified_receipt'", (json.dumps(receipt),))
    with pytest.raises(ValueError, match="Prediction"):
        run()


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
    lengths = [row["input_tokens"] + row["output_tokens"] - 1 for row in records]
    workers = [cache(mode, lengths, stop) for _ in range(2)]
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


def test_unbound_archive_requires_explicit_diagnostic_rescoring():
    from compare_quality import compare

    payload = json.dumps(cases(65, 65, 4)).encode()
    a, b = (arm(payload, mode, stop=3) for mode in ("bf16", "fused"))
    bound = compare(payload, [exported(a)], [exported(b)], False, 0)
    assert bound["request_identity_verified"] and not bound["diagnostic_partial"]
    for row in a["records"]:
        remove_binding(row)
    with pytest.raises(ValueError, match="protocols"):
        compare(payload, [exported(a)], [exported(b)], False, 0, allow_unbound=True)
    for row in b["records"]:
        remove_binding(row)
    for shard in (a, b):
        for worker in shard["cache_by_rank"]:
            del worker["pool_storages"]
    with pytest.raises(ValueError, match="identity"):
        compare(payload, [exported(a)], [exported(b)], True, 0)
    archive = compare(payload, [exported(a)], [exported(b)], False, 0, allow_unbound=True)
    assert archive["groups"] == bound["groups"]
    assert archive["diagnostic_partial"] and not archive["execution_verified"]
    assert not archive["request_identity_verified"]
    # Diagnostic rescoring still requires a valid layout on every rank.
    b["cache_by_rank"][-1]["layers"][0]["strides"][0] //= 2
    with pytest.raises(ValueError, match="overlap"):
        compare(payload, [exported(a)], [exported(b)], False, 0, allow_unbound=True)


@pytest.mark.parametrize("length", [4, 63, 65])
def test_quality_pair_reports_requests_without_compressed_history(length):
    from compare_quality import EVALUATION_SHA256, compare

    payload = json.dumps(cases(length)).encode()
    report = compare(payload, [exported(arm(payload, "bf16"))], [exported(arm(payload, "fused"))], False, 0)
    assert report["grading"] == GSM8K_GRADER
    assert report["grading_module_sha256"] == EVALUATION_SHA256
    assert report["execution_verified"] and report["complete_prepared_coverage"]
    assert report["diagnostic_partial"] and not report["whole_math_test_split"]
    assert report["cases_without_history_reads"] == int(length < 64)


@pytest.mark.parametrize("defect", ["stale", "active", "sealed", "peak", "capacity", "shape"])
def test_rehashed_quality_shard_must_fit_and_match_each_rank(defect):
    from compare_quality import compare

    payload = json.dumps(cases(65, 65, 4)).encode()
    control, candidate = (arm(payload, mode, stop=3) for mode in ("bf16", "fused"))
    # The previous batch can have a larger peak than this one.
    candidate["cache_by_rank"][1]["layers"][0]["peak_tokens"] = 128
    assert compare(payload, [exported(control)], [exported(candidate)], False, 0)["execution_verified"]
    corrupt_cache(candidate["cache_by_rank"][1], defect)
    with pytest.raises(ValueError, match="cache state|KV pages|allocation geometry"):
        compare(payload, [exported(control)], [exported(candidate)], False, 0)


@pytest.mark.parametrize("mode", ["bf16", "fused"])
@pytest.mark.parametrize("defect", ["text", "unmapped"])
def test_rehashed_shards_require_mapped_tokens_and_matching_text(mode, defect):
    from compare_quality import compare

    payload = json.dumps(cases(65)).encode()
    arms = {name: arm(payload, name) for name in ("bf16", "fused")}
    for item in arms.values():
        item["records"][0].update(output_token_ids=[18, 151645], prediction="3")
    row = arms[mode]["records"][0]
    if defect == "text":
        row["prediction"] = "4"
    else:
        row["output_token_ids"] = [18, 151665]
    with pytest.raises(ValueError, match="Prediction|Unmapped"):
        compare(payload, [exported(arms["bf16"])], [exported(arms["fused"])], False, 0)


@pytest.mark.parametrize("defect", ["flag", "source", "order", "id", "answer", "question", "suffix"])
def test_frozen_math_requires_the_official_inventory(defect):
    from prepare_quality import validate_prepared

    data = cases(65, 65)
    assert not validate_prepared(data)
    if defect == "flag":
        data["full_math_test_split"] = True
    elif defect == "source":
        data["source"]["raw_sha256"] = "0" * 64
    elif defect == "order":
        data["samples"].reverse()
    elif defect == "suffix":
        data["source"]["unselected_sha256"][0] = "0" * 64
    else:
        data["samples"][1][defect] = "changed"
    with pytest.raises(ValueError):
        validate_prepared(data)


def test_whole_math_requires_all_verified_cases():
    from compare_quality import compare

    payload = json.dumps(cases(65, 65, 65)).encode()
    for n in (1, 3):
        a, b = (exported(arm(payload, mode, stop=n)) for mode in ("bf16", "fused"))
        scores = compare(payload, [a], [b], True, 0)
        assert scores["whole_math_test_split"] == (n == 3)
        assert scores["diagnostic_partial"] == (n == 1)


@pytest.mark.parametrize("change", [None, "vocab", "template", "order", "ids", "eos", "config", "map", "hash"])
def test_ruler_transformers_special_token_compatibility(tmp_path, change):
    from prepare_quality import matches_ruler_tokenizer, tokenizer_fingerprint

    extra = ["start", "end", "vision"]
    config = {"additional_special_tokens": extra}
    vocab = {"end": 4, "pad": 7, "start": 3, "vision": 6, "word": 2}
    special = {"eos_token": "end", "pad_token": "pad"}
    tokenizer = SimpleNamespace(get_vocab=lambda: vocab, chat_template="template",
                                special_tokens_map={**special, **config},
                                all_special_tokens=["end", "pad", "start", "vision"],
                                all_special_ids=[4, 7, 3, 6])
    expected = tokenizer_fingerprint(tokenizer)
    assert matches_ruler_tokenizer(tokenizer, tmp_path, expected)
    tokenizer.special_tokens_map = special
    if change == "vocab":
        vocab["word"] = 12
    elif change == "template":
        tokenizer.chat_template = "other"
    elif change == "order":
        tokenizer.all_special_tokens.reverse()
    elif change == "ids":
        tokenizer.all_special_ids[-1] = 5
    elif change == "eos":
        special["eos_token"] = "start"
    elif change == "config":
        config["additional_special_tokens"] = ["start", "vision"]
    elif change == "map":
        special["additional_special_tokens"] = ["wrong"]
    elif change == "hash":
        expected = "0" * 64
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    assert matches_ruler_tokenizer(tokenizer, tmp_path, expected) is (change is None)


def ruler_cases(count=1):
    from prepare_quality import RULER_REVISION, ruler_inventory

    tasks = ["niah_multikey_1", "vt"]
    source = dict(revision=RULER_REVISION, tasks=tasks, context_budgets=[32768], samples_per_task=count,
                  seed=743, n_samples=count * len(tasks), jsonl_sha256="1" * 64,
                  dataset_fingerprint="2" * 64, tokenizer_fingerprint="3" * 64)
    samples = []
    for task in tasks:
        for i in range(count):
            ids = [i + 1] * 4
            samples.append(dict(id=f"32768/{task}/{i}", task=task, context_budget=32768, answer=["3"],
                                max_new_tokens=8, input_ids=ids, prompt_sha256=fingerprint(ids)))
    source["inventory_sha256"] = fingerprint([source, ruler_inventory(samples)])
    return dict(model="fixture", model_type="qwen2", dataset="ruler_v1", max_model_len=128,
                full_math_test_split=False, samples=samples, source=source)


def test_ruler_pilot_cannot_be_reported_as_a_full_evaluation():
    from compare_quality import compare

    data = ruler_cases()
    payload = json.dumps(data).encode()
    arms = [exported(arm(payload, mode, stop=2)) for mode in ("bf16", "fused")]
    report = compare(payload, arms[:1], arms[1:], False, 0)
    assert report["complete_prepared_coverage"] and report["diagnostic_partial"]
    assert report["groups"]["32768/task_macro"]["tasks"] == 2
    data["samples"].pop()
    with pytest.raises(ValueError, match="matrix"):
        compare(json.dumps(data).encode(), [], [], True, 0)


@pytest.mark.parametrize("defect", ["missing", "id", "task", "length", "count", "order", "target", "budget", "input"])
def test_published_ruler_rejects_a_recomputed_receipt(monkeypatch, defect):
    from prepare_quality import RULER_INVENTORY, ruler_inventory, validate_prepared

    data = ruler_cases(500)
    rows, source = data["samples"], data["source"]
    monkeypatch.setitem(RULER_INVENTORY, "qwen2", ruler_inventory(rows))
    validate_prepared(data)
    if defect == "missing":
        del rows[1:]
    elif defect == "id":
        rows[0]["id"] += "/2"
    elif defect == "task":
        rows[0]["task"] = "vt"
    elif defect == "length":
        source["context_budgets"] = [8192]
    elif defect == "count":
        source["samples_per_task"] = 1
    elif defect == "order":
        rows[:2] = reversed(rows[:2])
    elif defect == "target":
        rows[0]["answer"] = ["4"]
    elif defect == "budget":
        rows[0]["max_new_tokens"] -= 1
    elif defect == "input":
        rows[0]["input_ids"][1] += 1
        rows[0]["prompt_sha256"] = fingerprint(rows[0]["input_ids"])
    del source["inventory_sha256"]
    source["inventory_sha256"] = fingerprint([source, ruler_inventory(rows)])
    with pytest.raises(ValueError, match="RULER"):
        validate_prepared(data)


def test_ruler_pilot_requires_its_own_manifest_and_ordered_inventory():
    from prepare_quality import RULER_MANIFESTS, ruler_inventory, validate_prepared

    data = ruler_cases()
    source = data["source"]
    data["samples"][0]["answer"] = ["4"]
    with pytest.raises(ValueError, match="inventory"):
        validate_prepared(data)
    del source["inventory_sha256"]
    source["jsonl_sha256"] = next(iter(RULER_MANIFESTS))
    source["inventory_sha256"] = fingerprint([source, ruler_inventory(data["samples"])])
    with pytest.raises(ValueError, match="manifest"):
        validate_prepared(data)


@pytest.mark.parametrize("eos", [151643, 151645])
def test_quality_generation_cannot_hide_eos_or_relabel_truncation(eos):
    from run_quality import checked_prediction

    tokenizer, vocab = decoding()
    row = dict(slot=0, max_new_tokens=3, finish_reason="stop", output_token_ids=[17, 18, eos], prediction="23")
    assert checked_prediction(row, tokenizer, vocab) == "23"
    for ids in ([17, eos, 18], [17, eos, eos], [17, 18], [2, 17, 18]):
        with pytest.raises(ValueError, match="EOS"):
            checked_prediction(dict(row, output_token_ids=ids), tokenizer, vocab)
    with pytest.raises(ValueError, match="EOS"):
        checked_prediction(dict(row, finish_reason="length"), tokenizer, vocab)
    assert checked_prediction(dict(row, finish_reason="length", output_token_ids=[2, 17, 18]), tokenizer, vocab) == "23"


@pytest.mark.parametrize("suffix", ["\ufffd", " \ufffd"])
def test_only_incomplete_last_character_at_the_token_cap_is_tolerated(suffix):
    from run_quality import checked_prediction

    tokenizer, vocab = decoding()
    tokenizer.decode = lambda ids, **kwargs: "3" + suffix
    row = dict(slot=0, output_token_ids=[18, 1], prediction="3", finish_reason="length", max_new_tokens=2)
    assert checked_prediction(row, tokenizer, vocab) == "3" + suffix
    for override in (dict(finish_reason="stop"), dict(max_new_tokens=3), dict(prediction="4")):
        with pytest.raises(ValueError, match="Prediction"):
            checked_prediction({**row, **override}, tokenizer, vocab)


@pytest.mark.parametrize("length", [4, 65])
def test_prefill_only_completion_needs_no_decode_workspace(length):
    from compare_quality import compare

    payload = json.dumps(cases(length)).encode()
    candidate = arm(payload, "fused")
    candidate["records"][0].update(output_token_ids=[151645], prediction="", output_tokens=1, compressed_read_steps=0)
    for worker in candidate["cache_by_rank"]:
        worker["decode_workspace_bytes"] = 0
        worker["layers"][0].update(decode_calls=0, active_tokens=length, peak_tokens=length)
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


@pytest.mark.parametrize("dataset", ["gsm8k", "math500", "ruler_v1"])
def test_grading_checks_the_loaded_module_before_scoring(dataset, tmp_path, monkeypatch):
    from compare_quality import GRADING_MODULES, score_records, verify_grader

    module, expected = GRADING_MODULES[dataset]
    local = tmp_path / "grader.py"
    local.write_bytes(Path(module.__file__).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    monkeypatch.setattr(module, "__file__", str(local))
    assert verify_grader(dataset) == expected
    local.write_bytes(local.read_bytes() + b"# different build\n")
    with pytest.raises(ValueError, match="unexpected grader"):
        score_records(dataset, [], [])


def test_grading_rejects_mismatched_gsm8k_protocol(monkeypatch):
    from compare_quality import evaluation, score_records

    monkeypatch.setattr(evaluation, "GSM8K_GRADER", "other")
    with pytest.raises(ValueError, match="unexpected grader"):
        score_records("gsm8k", [], [])


def test_gsm8k_length_cap_is_a_scored_parse_failure():
    from compare_quality import score_records

    result, = score_records("gsm8k", [{"id": "1", "answer": "3"}],
                            [{"prediction": r"\boxed{3}", "finish_reason": "length"}])
    assert result == {"score": 0.0, "parse_failure": True}
