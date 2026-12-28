"""Check request binding and answer reconstruction for TP and LongQA without a device."""
import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def tokenizer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    vocab = {1: "gold", 2: "other", 3: "87264", 4: "31957", 9: ""}
    tokenizer = SimpleNamespace(
        eos_token_id=9, all_special_tokens=[], get_vocab=lambda: {v: k for k, v in vocab.items()},
        decode=lambda ids, skip_special_tokens: "".join(vocab[i] for i in ids),
    )
    factory = SimpleNamespace(from_pretrained=lambda *args, **kw: tokenizer)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=factory))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    kind = SimpleNamespace(FINAL_ONLY="final")
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", SimpleNamespace(RequestOutputKind=kind))
    return tokenizer


class Engine:
    def __init__(self, fault=None):
        self.fault = fault
        self.closed = False

    async def collective_rpc(self, name):
        return []

    def shutdown(self):
        self.closed = True

    async def generate(self, inputs, params, trial):
        assert params.output_kind == "final"
        prompt = inputs["prompt_token_ids"]
        if self.fault == "missing":
            return
        if trial.startswith("tp-"):
            token = 3 if trial.endswith("87264") else 4
            answer = SimpleNamespace(index=0, text="", token_ids=[token] + [9] * 31, finish_reason="length")
        else:
            assert params.stop_token_ids == [9]
            answer = SimpleNamespace(index=0, text="gold", token_ids=[1, 9], finish_reason="stop")
        reply = SimpleNamespace(request_id=trial, prompt_token_ids=tuple(prompt), outputs=[answer], finished=True)
        if self.fault == "wrong_id":
            reply.request_id = "another"
        elif self.fault == "wrong_echo":
            reply.prompt_token_ids = [777]
        elif self.fault == "mutated_submission":
            prompt[0] = 777
        elif self.fault == "wrong_index":
            answer.index = 1
        elif self.fault == "extra":
            reply.outputs.append(answer)
        elif self.fault == "unfinished":
            reply.finished = False
        elif self.fault == "duplicate":
            yield reply
        elif self.fault == "wrong_text":
            answer.token_ids = [2, 9]
        elif self.fault == "no_stop":
            answer.token_ids = [1]
        yield reply


def questions(qa):
    return [dict(id=task, dataset=task, input_ids=[i], prompt_sha256=qa.digest(json.dumps([i]).encode()),
                 document_sha256=task, answers=["gold"]) for i, task in enumerate(qa.TASKS, 1)]


@pytest.mark.parametrize("fault", ["missing", "wrong_id", "wrong_echo", "mutated_submission",
                                   "wrong_index", "extra", "unfinished", "duplicate"])
def test_final_response_belongs_to_one_request(tokenizer, monkeypatch, tmp_path, fault):
    import check_tensor_parallel as tp
    import run_longqa as qa

    samples = questions(qa)
    with pytest.raises(RuntimeError):
        asyncio.run(qa.generate_qa_requests(Engine(fault), samples, tokenizer))
    assert samples == questions(qa)

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    args = SimpleNamespace(model=tmp_path, tensor_parallel_size=2, prompt_lengths=[128], mode="bf16")
    engine = Engine(fault)
    monkeypatch.setattr(tp, "create_engine", lambda *args, **kw: engine)
    monkeypatch.setattr(tp, "make_prompt", lambda *args, **kw: [1] * 128)
    monkeypatch.setattr(tp, "tensor_parallel_shape", lambda *args: (1, 128, 1))
    for name in ("validate_rank_probes", "validate_rank_caches", "start_counters", "validate_execution", "runtime_versions"):
        monkeypatch.setattr(tp, name, lambda *args, **kw: None)
    with pytest.raises(RuntimeError):
        asyncio.run(tp.check(args))
    assert engine.closed
    engine.fault = None
    rows = asyncio.run(tp.check(args))["requests"]
    assert [row["request_id"] for row in rows if row["correct"]] == ["tp-128-87264", "tp-128-31957"]


@pytest.mark.parametrize("fault", ["wrong_text", "no_stop"])
def test_longqa_rejects_unverified_answer(tokenizer, fault):
    import run_longqa as qa

    with pytest.raises(ValueError):
        asyncio.run(qa.generate_qa_requests(Engine(fault), questions(qa), tokenizer))


def test_longqa_summary_checks_all_modes_against_frozen_inputs(tokenizer, tmp_path):
    import run_longqa as qa

    for name in qa.TOKENIZER_FILES:
        (tmp_path / name).write_bytes(b"{}")
    samples = questions(qa)
    protocol = dict(sample_counts={task: 1 for task in qa.TASKS}, max_output=qa.MAX_OUTPUT,
                    tokenizer_sha256={name: qa.digest(b"{}") for name in qa.TOKENIZER_FILES})
    path = tmp_path / "samples.json"
    path.write_text(json.dumps(dict(samples=samples, protocol=protocol)), encoding="utf-8")
    rows = asyncio.run(qa.generate_qa_requests(Engine(), samples, tokenizer))
    assert [row["score"] for row in rows] == [1.0, 1.0]
    for mode in qa.MODES:
        config = dict(mode=mode, model=str(tmp_path), prepared=str(path), kv_cache_memory_bytes=1024)
        report = dict(config=config, versions={}, protocol=protocol, prepared_sha256=qa.digest(path.read_bytes()),
                      requests=rows, cache=dict(pool_reserved_bytes=1024, layers=[]))
        (tmp_path / f"{mode}.json").write_text(json.dumps(report), encoding="utf-8")
    qa.summarize(tmp_path)
    for change in (dict(request_id="other"), dict(response_prompt_sha256="other"), dict(token_ids=[2, 9]),
                   dict(prediction="other", score=0), dict(answers=["other"], score=0), dict(score=0)):
        report["requests"] = [{**rows[0], **change}, rows[1]]
        (tmp_path / f"{mode}.json").write_text(json.dumps(report), encoding="utf-8")
        with pytest.raises(ValueError):
            qa.summarize(tmp_path)
