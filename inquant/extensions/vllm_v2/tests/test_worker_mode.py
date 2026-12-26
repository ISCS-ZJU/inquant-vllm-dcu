"""Require agreement between layer dispatch, workspace usage and requested mode."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from inquant.paged_kv.layout import PageLayout
from inquant_vllm_v2.paged_attention import PagedAttention
from inquant_vllm_v2.report import MemoryReporter


@pytest.fixture
def validation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_validation

    class Attention(SimpleNamespace):
        def get_attn_backend(self):
            return SimpleNamespace(get_name=lambda: "CUSTOM")

    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.attention", SimpleNamespace(Attention=Attention))
    monkeypatch.setitem(sys.modules, "vllm.platforms", SimpleNamespace(current_platform=object()))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)

    def report(mode, *, uniform=False, workspace_bytes=512):
        layout = PageLayout(64, 1)
        workspace = SimpleNamespace(nbytes=workspace_bytes) if mode == "fused" else None
        context = {}
        for name in ("layer0", "layer1"):
            state = PagedAttention(layout, 128 ** -0.5, mode=mode, uniform=uniform, workspace=workspace)
            state.prefill_calls = state.decode_calls = 1
            cache = torch.empty((2, 1, 1, layout.page_bytes), dtype=torch.uint8)
            context[name] = Attention(impl=SimpleNamespace(state=state), kv_cache=cache)
        config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=list(context))],
                                 num_blocks=2, kv_cache_tensors=[])
        worker = MemoryReporter()
        worker.model_runner = SimpleNamespace(kv_cache_config=config)
        worker.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=context),
                                              cache_config=SimpleNamespace(block_size=64), use_v2_model_runner=True)
        data = worker.inquant_v2_report()
        data["worker"] = "vllm_hcu.test"
        return data

    return run_validation, report


@pytest.mark.parametrize("requested,actual,uniform", [
    ("reference", "reference", False), ("fused", "fused", False),
    ("uniform", "reference", True), ("uniform-fused", "fused", True),
])
def test_every_rank_and_layer_must_match_the_execution_path(validation, requested, actual, uniform):
    val, report = validation
    args = SimpleNamespace(mode=requested, tensor_parallel_size=2, block_size=64)
    shape = (1, 128, 2)
    data = report(actual, uniform=uniform)
    assert [layer["decode_mode"] for layer in data["layers"]] == [actual] * 2
    assert data["decode_workspace_bytes"] == (512 if actual == "fused" else 0)
    val.validate_rank_caches([data, data], args, shape)

    opposite = "reference" if actual == "fused" else "fused"
    with pytest.raises(RuntimeError, match="workspace"):
        val.validate_rank_caches([data, report(opposite, uniform=uniform)], args, shape)
    with pytest.raises(RuntimeError, match="decode mode"):
        val.validate_rank_caches([data, report(actual, uniform=not uniform)], args, shape)
    altered = deepcopy(data)
    altered["layers"][1]["decode_mode"] = opposite
    with pytest.raises(RuntimeError, match="decode mode"):
        val.validate_rank_caches([data, altered], args, shape)


def test_fused_workspace_can_be_empty_before_decode_only(validation):
    val, report = validation
    args = SimpleNamespace(mode="fused", block_size=64)
    data = report("fused", workspace_bytes=0)
    val.validate(data, args, check_execution=False, kv_heads=1)
    with pytest.raises(RuntimeError, match="workspace"):
        val.validate(data, args, kv_heads=1)
    with pytest.raises(RuntimeError, match="decode mode"):
        val.validate(report("reference"), args, check_execution=False, kv_heads=1)
    for invalid in (None, -1, True, 0.5):
        with pytest.raises(RuntimeError, match="workspace"):
            val.validate_worker_mode(dict(data, decode_workspace_bytes=invalid), "fused")


def test_native_bf16_has_no_inquant_decode_state(validation):
    val, report = validation
    data = report("reference")
    args = SimpleNamespace(mode="bf16", block_size=64)
    with pytest.raises(RuntimeError, match="BF16"):
        val.validate(data, args)
    data["layers"] = [dict(backend="FLASH_ATTN", dtype="torch.bfloat16")]
    val.validate(data, args)
    with pytest.raises(RuntimeError, match="workspace"):
        val.validate(dict(data, decode_workspace_bytes=512), args)


@pytest.mark.parametrize("mode,opposite", [("reference", "fused"), ("fused", "reference")])
def test_old_reports_require_explicit_compatibility_and_matching_workspace(validation, mode, opposite):
    val, report = validation
    data = report(mode)
    del data["layers"][0]["decode_mode"]
    with pytest.raises(RuntimeError, match="decode mode"):
        val.validate_worker_mode(data, mode, allow_legacy=True)
    del data["layers"][1]["decode_mode"]
    with pytest.raises(RuntimeError, match="decode mode"):
        val.validate_worker_mode(data, mode)
    val.validate_worker_mode(data, mode, allow_legacy=True)
    with pytest.raises(RuntimeError, match="workspace"):
        val.validate_worker_mode(data, opposite, allow_legacy=True)
