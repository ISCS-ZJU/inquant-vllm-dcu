"""Require agreement between layer dispatch, workspace usage and requested mode."""
from copy import deepcopy
import json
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


def cache_report(caches, descs=None, *, packed_layout=None):
    attention = sys.modules["vllm.model_executor.layers.attention"].Attention
    backend = "CUSTOM" if packed_layout else "FLASH_ATTN"
    context = {}
    for i, cache in enumerate(caches):
        state = PagedAttention(packed_layout, 128 ** -0.5, mode="reference") if packed_layout else None
        context[f"layer{i}"] = attention(impl=SimpleNamespace(state=state), kv_cache=cache,
                                         get_attn_backend=lambda: SimpleNamespace(get_name=lambda: backend))
    cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=list(context))],
                                   num_blocks=3, kv_cache_tensors=descs or [])
    worker = MemoryReporter()
    worker.model_runner = SimpleNamespace(kv_cache_config=cache_config)
    worker.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=context),
                                         cache_config=SimpleNamespace(block_size=64), use_v2_model_runner=True)
    return dict(worker.inquant_v2_report(), worker="vllm_hcu.test")


@pytest.mark.parametrize("packed", [False, True], ids=["bf16", "packed"])
@pytest.mark.parametrize("layout", ["overlap", "interleaved", "adjacent", "gap"])
def test_distinct_storage_slices_use_actual_page_ranges(validation, packed, layout):
    val, _ = validation
    codec = PageLayout(64, 1) if packed else None
    proto = (torch.empty(3, 1, 1, codec.page_bytes, dtype=torch.uint8) if packed
             else torch.empty(3, 2, 64, 1, 128, dtype=torch.bfloat16))
    page = proto[0].nbytes
    # Both slices have local storage_offset 0. With alternating pages their
    # address ranges intersect, but no element is shared.
    step = 2 if layout == "interleaved" else 1
    span = (2 * step + 1) * page
    shift = {"overlap": page, "interleaved": page, "adjacent": span, "gap": span + 2048}[layout]
    storage = torch.zeros(span + shift, dtype=torch.uint8).untyped_storage()
    strides = (step * proto.stride(0), *proto.stride()[1:])
    caches = [torch.empty(0, dtype=proto.dtype).set_(storage[i:i + span], 0, proto.shape, strides)
              for i in (0, shift)]
    left, right = caches
    assert right.data_ptr() - left.data_ptr() == shift
    right.fill_(11)
    if layout == "overlap":
        assert left[1].flatten()[0].item() == 11
        with pytest.raises(RuntimeError, match="overlap"):
            cache_report(caches, packed_layout=codec)
        return
    assert not torch.count_nonzero(left)
    result = cache_report(caches, packed_layout=codec)
    val.check_pool(result, None)
    assert result["pool_reserved_bytes"] == 2 * proto.nbytes
    assert len(result["pool_storages"]) == (1 if step == 2 else 2)
    assert result["layers"][1].get("storage_base_bytes", 0) == (page if step == 2 else 0)
    payload = json.dumps(result)
    for cache in caches:
        assert str(cache.data_ptr()) not in payload and hex(cache.data_ptr()) not in payload


@pytest.mark.parametrize("fault", ["layer", "page", "inner"])
def test_native_views_must_not_alias_before_warmup(validation, fault):
    pool = torch.zeros((2, 3, 2, 64, 1, 128), dtype=torch.bfloat16)
    left, right = pool.unbind()
    if fault == "layer":
        right = pool.as_strided(right.shape, right.stride(), right.stride(0))
        first, second = left[1], right[0]
    elif fault == "page":
        right = right.as_strided(right.shape, (right.stride(0) // 2, *right.stride()[1:]))
        first, second = right[0, 1], right[1, 0]
    else:
        right = right.as_strided(right.shape, (*right.stride()[:-1], 0))
        first, second = right[0, 0, 0, 0, 0], right[0, 0, 0, 0, 1]
    second.fill_(11)
    assert first.flatten()[0].item() == 11
    with pytest.raises(RuntimeError, match="overlap"):
        cache_report([left, right])


@pytest.mark.parametrize("layout", ["independent", "interleaved", "padded", "contiguous"])
def test_native_storage_is_scoped_to_the_allocation(validation, layout):
    val, _ = validation
    pool = torch.empty((2, 3, 2, 64, 1, 128), dtype=torch.bfloat16)
    if layout == "independent":
        caches = [view.clone() for view in pool]
    elif layout == "interleaved":
        caches = pool.transpose(0, 1).contiguous().transpose(0, 1)
    elif layout == "padded":
        caches = torch.empty((2, pool.stride(0) + 2048), dtype=pool.dtype)[:, :-2048].view_as(pool)
    else:
        caches = pool
    descs = []
    if layout == "padded":
        descs.append(SimpleNamespace(layers=["layer0", "layer1"], size=caches.untyped_storage().nbytes(),
                                     layer_stride=caches.stride(0) * 2, block_stride=caches.stride(1) * 2, offset=0))
    result = cache_report(caches, descs)
    val.check_pool(result, None)
    stores = result["pool_storages"]
    assert len(stores) == (2 if layout == "independent" else 1)
    assert sum(s["size_bytes"] for s in stores) == result["pool_reserved_bytes"]
    args = SimpleNamespace(mode="bf16", tensor_parallel_size=1, block_size=64)
    val.validate_rank_caches([result], args, (1, 128, 2), check_execution=False)
    with pytest.raises(ValueError, match="pool"):
        val.check_pool(dict(result, pool_reserved_bytes=result["pool_reserved_bytes"] + 4096), None)
    stores[0]["layers"].append("layer0")
    with pytest.raises(ValueError, match="storage"):
        val.validate_rank_caches([result], args, (1, 128, 2))


@pytest.mark.parametrize("defect", ["layer", "page", "inner", "offset", "extent", "missing", "stride"])
def test_recheck_bf16_views_from_legacy_descriptor(validation, defect):
    from compare_validation import check_memory

    val, _ = validation
    pool = torch.empty((2, 3, 2, 64, 1, 128), dtype=torch.bfloat16)
    desc = SimpleNamespace(layers=["layer0", "layer1"], size=pool.nbytes, layer_stride=pool.stride(0) * 2,
                           block_stride=pool.stride(1) * 2, offset=0)
    cache = cache_report(pool, [desc])
    del cache["pool_storages"]
    row = dict(trial="check", prompt_tokens=127, output_tokens=2, memory=val.effective_bytes(cache, "bf16", 128))
    data = dict(config=dict(mode="bf16", block_size=64), cache=cache, requests=[row],
                passkey_protocol=val.PASSKEY_PROTOCOL)
    check_memory(data, (1, 128, 2))
    layer = cache["layers"][1]
    if defect == "layer":
        layer["storage_offset_bytes"] = layer["page_bytes"]
    elif defect == "page":
        layer["strides"][0] //= 2
    elif defect == "inner":
        layer["strides"][-1] = 0
    elif defect == "offset":
        layer["storage_offset_bytes"] = -2
    elif defect == "extent":
        layer["storage_offset_bytes"] += 2
    elif defect == "missing":
        cache["pool_descriptors"].clear()
    else:
        cache["pool_descriptors"][0]["block_stride_bytes"] //= 2
    with pytest.raises((RuntimeError, ValueError)):
        check_memory(data, (1, 128, 2))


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


@pytest.mark.parametrize("setting,value", [("tile", 64), ("donor_backend", "triton"), ("direct_write", True)])
def test_report_captures_dispatch_for_every_layer(validation, setting, value):
    val, report = validation
    args = SimpleNamespace(mode="fused", block_size=64, tensor_parallel_size=2,
                           tile=32, donor="torch", direct_write=False)
    ranks = [report("fused"), report("fused")]
    val.validate_rank_caches(ranks, args, (1, 128, 2))
    layer = ranks[1]["layers"][1]
    layer[setting] = value
    with pytest.raises(RuntimeError, match="Worker tile"):
        val.validate_rank_caches(ranks, args, (1, 128, 2))
    del layer[setting]
    with pytest.raises(RuntimeError, match="Worker tile"):
        val.validate_rank_caches(ranks, args, (1, 128, 2))


@pytest.mark.parametrize("defect", ["stale", "short", "extra", "renamed", "duplicate", "negative",
                                    "not_integer", "missing_rank", "missing_snapshot", "wrong_length",
                                    "zero_peak", "low_peak", "high_peak", "missing_peak"])
def test_execution_deltas_include_warmup_profile_and_measured_requests(validation, defect):
    val, report = validation
    args = SimpleNamespace(mode="fused", block_size=64)
    ranks = [report("fused"), report("fused")]
    # Initialization is unrelated to the number of benchmark requests.
    ranks[1]["layers"][0].update(prefill_calls=13, decode_calls=41)
    starts = val.start_counters(ranks, args.mode)
    requests = [dict(prompt_tokens=255, output_tokens=32) for _ in range(4)]
    requests[0]["prompt_tokens"] = 270
    for rank in ranks:
        rank["pool_pages"] = 6
        for layer in rank["layers"]:
            layer["prefill_calls"] += 4
            layer["decode_calls"] += 124
            layer.update(active_tokens=286, sealed_pages=4, peak_tokens=301)
    val.validate_execution(starts, ranks, requests, args, 1)
    layer = ranks[1]["layers"][1]
    if defect == "stale":
        layer.update(prefill_calls=2, decode_calls=32)
    elif defect == "short":
        layer["decode_calls"] -= 1
    elif defect == "extra":
        layer["prefill_calls"] += 1
    elif defect == "renamed":
        layer["name"] = "unknown"
    elif defect == "duplicate":
        layer["name"] = "layer0"
    elif defect == "negative":
        starts[1]["layer1"][0] = -1
    elif defect == "not_integer":
        starts[1]["layer1"][0] = True
    elif defect == "missing_rank":
        starts.pop()
    elif defect == "missing_snapshot":
        starts = None
    elif defect == "wrong_length":
        layer["active_tokens"] -= 1
    elif defect == "missing_peak":
        del layer["peak_tokens"]
    else:
        layer["peak_tokens"] = {"zero_peak": 0, "low_peak": 300, "high_peak": 321}[defect]
    with pytest.raises(ValueError):
        val.validate_execution(starts, ranks, requests, args, 1)


def test_adaptive_selection_must_cover_every_sealed_page(validation):
    val, report = validation
    ranks = [report("fused")]
    for layer in ranks[0]["layers"]:
        layer["adaptive_k"] = {"page_heads": 8}
    starts = val.start_counters(ranks, "fused")
    for layer in ranks[0]["layers"]:
        layer.update(prefill_calls=8, decode_calls=890)
        layer["adaptive_k"]["page_heads"] += 7 * 511 * 4
    val.validate_counter_deltas(starts, ranks, prefill=7, decode=889, page_heads=14308)
    ranks[0]["layers"][1]["adaptive_k"]["page_heads"] -= 4
    with pytest.raises(ValueError, match="counter deltas"):
        val.validate_counter_deltas(starts, ranks, prefill=7, decode=889, page_heads=14308)
