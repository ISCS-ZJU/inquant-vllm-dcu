"""Generate, pair and resume synthetic TurboQuant quality shards without vLLM or hardware."""
import asyncio
from contextlib import closing, nullcontext
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_quality_execution import cases, decoding, exported, prediction, scripts


@pytest.fixture
def pair(monkeypatch, scripts):
    # Reuse the benchmark's physical layer layouts, not its timing protocol.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "turboquant"))
    from run_32k import DTYPES, MODELS, RUNTIME
    from run_quality import digest
    from test_protocol import cache_report, split_layer_storages

    def make(method="tq4", model="Qwen2.5-7B-Instruct"):
        cfg = MODELS[model]
        if model == "Qwen3-8B":
            # GSM8K uses two ranks and a 3 GiB pool, unlike this model's 32K benchmark.
            cfg = cfg._replace(tp=2, gib=3)
        data = cases(65, 4, 100)
        data.update(model=model, max_model_len=32768 if model == "Qwen2.5-7B-Instruct" else 4096)
        payload = json.dumps(data).encode()
        versions = {key: RUNTIME["environment"][key] for key in ("vllm", "vllm_hcu", "torch", "triton")}
        header = dict(model=model, dataset="gsm8k", max_model_len=data["max_model_len"], platform="dcu",
                      value_group_size=cfg.group, block_size=64, tensor_parallel_size=cfg.tp, placement="test",
                      source_sha256="a" * 64, weights_manifest_sha256=RUNTIME["models"][model]["manifest_sha256"],
                      versions=versions, prepared_sha256=digest(payload), kv_cache_memory_bytes=cfg.gib * 2**30,
                      slice=[0, 3])

        def shard(arm):
            rows = [prediction(sample, i, "bf16") for i, sample in enumerate(data["samples"])]
            ranks = [dict(rank=i, device_index=i, world_size=2, device="BW", reduced=3, backend="nccl")
                     for i in range(2)] if cfg.tp == 2 else []
            workers = []
            for _ in range(cfg.tp):
                worker = cache_report(cfg, arm)
                split_layer_storages(worker, align=False)
                worker["device"] = "BW"
                if arm != "bf16":
                    splits, heads, bits = getattr(cfg, arm), cfg.heads // cfg.tp, int(arm[2])
                    launch = dict(restored=True, bits=bits, value_bits=bits, nc=1, splits=splits, tile=4,
                                  grid=[1, heads, splits], workspace=[1, heads, splits, 129])
                    worker["launch_probe"] = dict(tq=[splits] * (cfg.layers - 4), iq=[], warm_launch=launch)
                workers.append(worker)
            if arm != "bf16":
                for row in rows:
                    row["compressed_read_steps"] = None
            batch = dict(id="test", slice=[0, 3], rank_shape=[cfg.kv_heads // cfg.tp, 128, cfg.layers],
                         ranks=ranks, cache_by_rank=workers, start_counters=[])
            return dict(header=dict(header, mode=DTYPES.get(arm, arm)), records=rows, execution_batches=[batch],
                        ranks=ranks, cache_by_rank=workers)

        return payload, shard("bf16"), shard(method)

    return make


def test_turboquant_overlay_is_limited_to_child(monkeypatch, tmp_path):
    import quality_turboquant as tq

    monkeypatch.delenv("TQ_OVERLAY", raising=False)
    monkeypatch.setenv("INQUANT_TEST", "parent")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "2,3")
    monkeypatch.setenv("PYTHONPATH", "previous")
    source, dcu, run, verify = Mock(), Mock(), Mock(), Mock()
    monkeypatch.setattr(tq, "verify_source", source)
    monkeypatch.setattr(tq, "verify_dcu", dcu)
    monkeypatch.setattr(tq.turboquant, "overlay", lambda: nullcontext(tmp_path))
    monkeypatch.setattr(tq.turboquant, "verify_overlay", verify)
    monkeypatch.setattr(tq.subprocess, "run", run)
    mode = "turboquant_4bit_nc"
    argv = ["--mode", mode, "--model", "weight path"]
    assert tq.launch(mode, argv)
    source.assert_called_once_with(tq.RUNTIME, installed=True)
    dcu.assert_called_once_with(tq.RUNTIME)
    command, = run.call_args.args
    assert Path(command[-len(argv) - 1]).name == "run_quality.py" and command[-len(argv):] == argv
    env = run.call_args.kwargs["env"]
    assert run.call_args.kwargs["check"] and env["HIP_VISIBLE_DEVICES"] == "2,3"
    assert env["TQ_OVERLAY"] == env["PYTHONPATH"].split(os.pathsep)[0] == str(tmp_path)
    assert "INQUANT_TEST" not in env and os.environ["INQUANT_TEST"] == "parent"
    assert "TQ_OVERLAY" not in os.environ and os.environ["PYTHONPATH"] == "previous"

    monkeypatch.setenv("TQ_OVERLAY", env["TQ_OVERLAY"])
    assert not tq.launch(mode, argv)
    verify.assert_not_called()
    run.assert_called_once()


@pytest.mark.parametrize("bad_preflight", [False, True])
def test_turboquant_generation(monkeypatch, pair, bad_preflight):
    import quality_turboquant as tq
    import run_quality as rq

    payload, _, shard = pair("tq3", "Qwen3-8B")
    header, data = shard["header"], json.loads(payload)
    args = SimpleNamespace(**header, start=0, stop=3, stop_token_ids=[151643, 151645])
    rq.quality_settings(args)
    before = deepcopy(shard["cache_by_rank"])
    for report in before:
        report["launch_probe"]["warm_launch"] = None
    if bad_preflight:
        before[-1]["launch_probe"]["tq"][-1] = 64
    generated = []

    async def rpc(name):
        if name == "inquant_tp_rank_probe":
            return shard["ranks"]
        assert name == "inquant_v2_report"
        return shard["cache_by_rank"] if generated else before

    async def generate(inputs, params, request_id):
        sample = data["samples"][len(generated)]
        assert inputs["prompt_token_ids"] == sample["input_ids"]
        assert params.temperature == 0 and params.max_tokens == sample["max_new_tokens"]
        assert not params.ignore_eos and params.stop_token_ids == [151643, 151645] and params.output_kind == "final"
        generated.append(request_id)
        output = SimpleNamespace(token_ids=[1, 151645], finish_reason="stop", text=r"\boxed{3}")
        yield SimpleNamespace(**inputs, request_id=request_id, finished=True, outputs=[output])

    engine = SimpleNamespace(collective_rpc=rpc, generate=generate, shutdown=Mock())
    create = Mock(return_value=engine)

    # Loading HCU before vLLM's engine arguments causes a circular import.
    class ArgUtils:
        imported = False

        @property
        def AsyncEngineArgs(self):
            self.imported = True
            return SimpleNamespace

    arg_utils = ArgUtils()

    def verify_overlay():
        assert arg_utils.imported
        create.assert_not_called()

    verify = Mock(side_effect=verify_overlay)
    monkeypatch.setattr(tq.turboquant, "verify_overlay", verify)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params",
                        SimpleNamespace(RequestOutputKind=SimpleNamespace(FINAL_ONLY="final")))
    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils", arg_utils)
    monkeypatch.setattr(tq, "create_async_engine", create)
    monkeypatch.setattr(rq, "tensor_parallel_shape", lambda *args: (4, 128, 36))
    with closing(rq.open_shard(Path(":memory:"), header)) as db:
        job = rq.run(args, data, db, {}, "receipt", decoding())
        if bad_preflight:
            with pytest.raises(ValueError, match="layer configuration"):
                asyncio.run(job)
            assert not generated
        else:
            asyncio.run(job)
            assert generated == ["quality-0", "quality-1", "quality-2"]
            rows = rq.committed_slots(db, data["samples"], 0, 3)
            assert len(rows) == 3
            assert all(r["compressed_read_steps"] is None and "sealed_pages_by_rank" not in r for r in rows.values())
    verify.assert_called_once_with()
    engine.shutdown.assert_called_once_with()
    options, = create.call_args.args
    assert options.kv_cache_dtype == args.mode and options.tensor_parallel_size == 2
    assert options.kv_cache_memory_bytes == 3 * 2**30 and options.max_model_len == 4096
    assert options.attention_config["tq_max_kv_splits_for_cuda_graph"] == 128


def resume(shard):
    from run_quality import quality_settings, verified_prefix

    header = shard["header"]
    start, stop = header["slice"]
    args = SimpleNamespace(**header, start=start, stop=stop)
    quality_settings(args)
    shape = tuple(shard["execution_batches"][0]["rank_shape"])
    return verified_prefix(args, header, shape, shard["execution_batches"],
                           {row["slot"]: row for row in shard["records"]})


@pytest.mark.parametrize("model", ["Qwen2.5-7B-Instruct", "Qwen2.5-32B-Instruct", "Qwen3-8B"])
@pytest.mark.parametrize("method", ["tq4", "tq3"])
def test_turboquant_quality_pair_and_resume(pair, model, method):
    from compare_quality import compare

    payload, native, candidate = pair(method, model)
    candidate["records"][1].update(output_token_ids=[17, 151645], prediction="2")
    result = compare(payload, [exported(native)], [exported(candidate)], False, 0)
    assert result["candidate_mode"] == f"turboquant_{method[-1]}bit_nc"
    assert result["execution_verified"] and result["request_identity_verified"]
    assert not result["diagnostic_partial"]
    assert result["groups"]["gsm8k"]["native_score"] == 1
    assert result["groups"]["gsm8k"]["candidate_score"] == 2 / 3
    assert result["cases_without_history_reads"] is None
    assert resume(candidate) == 3


@pytest.mark.parametrize("fault", [
    "mode", "bits", "value_bits", "nc", "splits", "layer_splits", "missing_launch", "native_cache", "version",
    "manifest", "boundary", "backend", "overlap", "pool", "tp", "start_counters", "reads", "pages", "request", "prompt",
])
def test_rehashed_turboquant_shards_fail_on_resume_and_scoring(pair, fault):
    from compare_quality import compare

    payload, native, candidate = pair("tq3", "Qwen2.5-32B-Instruct")
    worker = candidate["cache_by_rank"][-1]  # A valid rank zero cannot vouch for rank one.
    probe = worker["launch_probe"]
    if fault == "mode":
        candidate["header"]["mode"] = "turboquant_4bit_nc"
    elif fault in ("bits", "value_bits", "nc"):
        probe["warm_launch"][fault] = 0 if fault == "nc" else 4
    elif fault == "splits":
        # A self-consistent 128-split report is still wrong for this 32B TQ3 arm.
        for report in candidate["cache_by_rank"]:
            launch = report["launch_probe"]
            launch["tq"] = [128] * len(launch["tq"])
            launch["warm_launch"].update(splits=128, grid=[1, 20, 128], workspace=[1, 20, 128, 129])
    elif fault == "layer_splits":
        probe["tq"][-1] = 128
    elif fault == "missing_launch":
        probe["warm_launch"] = None
    elif fault == "native_cache":
        worker.update(native["cache_by_rank"][-1])
    elif fault == "version":
        for shard in (native, candidate):
            shard["header"]["versions"]["vllm_hcu"] = "mismatch"
    elif fault == "manifest":
        for shard in (native, candidate):
            shard["header"]["weights_manifest_sha256"] = "f" * 64
    elif fault == "boundary":
        worker["layers"][-1]["backend"] = "TURBOQUANT"
    elif fault == "backend":
        worker["layers"][2]["backend"] = "FLASH_ATTN"
    elif fault == "overlap":
        worker["layers"][2]["strides"][1] = 0
    elif fault == "pool":
        worker["pool_reserved_bytes"] += 1
    elif fault == "tp":
        candidate["ranks"][-1]["reduced"] = 1
    elif fault == "start_counters":
        candidate["execution_batches"][0]["start_counters"] = [{}, {}]
    elif fault == "reads":
        candidate["records"][0]["compressed_read_steps"] = 0
    elif fault == "pages":
        candidate["records"][0]["sealed_pages_by_rank"] = [1, 1]
    elif fault == "request":
        del candidate["records"][0]["request_id"]
    elif fault == "prompt":
        candidate["records"][0]["response_prompt_sha256"] = "0" * 64

    # Rehash after each mutation so the tests reach the execution checks.
    candidate_file = exported(candidate)
    with pytest.raises((ValueError, RuntimeError)):
        resume(candidate)
    with pytest.raises(ValueError):
        compare(payload, [exported(native)], [candidate_file], False, 0)
