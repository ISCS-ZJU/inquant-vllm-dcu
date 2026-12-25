import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from inquant.codec import CodecConfig, quantize, quantize_borrow_candidates
from inquant.paged_kv.layout import PageLayout, _write_reference_key, pack_adaptive_pages, pack_pages, unpack_pages_reference
from inquant.value_codec import quantize_values
from inquant_vllm_v2 import paged_attention
from inquant_vllm_v2.paged_attention import PageStep, PagedAttention
from inquant_vllm_v2.report import validate_packed_storage


def runner_metadata(blocks, slots, context):
    return SimpleNamespace(num_reqs=1, causal=True, num_actual_tokens=len(slots),
                           query_start_loc_cpu=torch.tensor([0, len(slots)]),
                           seq_lens_cpu_upper_bound=torch.tensor([context + len(slots)]),
                           seq_lens=torch.tensor([context + len(slots)]),
                           block_table_tensor=torch.tensor([blocks], dtype=torch.int32),
                           slot_mapping=torch.tensor(slots, dtype=torch.int64))


def test_prefill_slots_include_the_noncontiguous_partial_page():
    metadata = runner_metadata([7, 2, 0], [*range(7 * 64, 8 * 64), 2 * 64], 0)
    step = PageStep.from_metadata(metadata, 64, 0)
    assert (step.tokens, step.context, step.first_page) == (65, 0, 7)

    metadata.slot_mapping[-1] = 9 * 64
    with pytest.raises(RuntimeError, match="prefill slot mapping"):
        PageStep.from_metadata(metadata, 64, 0)


@pytest.mark.parametrize("blocks,position,slot,error", [
    ([7, 2], 64, 9 * 64, "current block and offset"),
    ([7, 2], 65, 2 * 64 + 2, "current block and offset"),
    ([7, 7], 64, 7 * 64, "reuses an active physical page"),
    ([7], 64, 2 * 64, "does not cover"),
])
def test_decode_rejects_a_mismatched_or_reused_block(blocks, position, slot, error):
    with pytest.raises(RuntimeError, match=error):
        PageStep.from_metadata(runner_metadata(blocks, [slot], position), 64, 0)


def test_decode_reads_exact_length_when_cpu_bound_is_missing():
    metadata = runner_metadata([7, 2], [2 * 64], 64)
    del metadata.seq_lens_cpu_upper_bound
    step = PageStep.from_metadata(metadata, 64, 0)
    assert (step.tokens, step.context, step.first_page) == (1, 64, 7)


def test_dummy_slot_is_ignored():
    metadata = SimpleNamespace(num_reqs=1, causal=True, slot_mapping=torch.tensor([-1]))
    assert PageStep.from_metadata(metadata, 64, 0) is None


@pytest.mark.parametrize("views", [
    [("a", 0, 16, 8), ("b", 8, 16, 8)],
    [("a", 0, 8, 8), ("b", 24, 8, 8)],
])
def test_packed_storage_accepts_disjoint_views(views):
    validate_packed_storage(48, 3, views)


@pytest.mark.parametrize("views,error", [
    ([("a", 0, 16, 8), ("b", 8, 20, 8)], "overlaps"),
    ([("a", 0, 7, 8)], "do not fit"),
    ([("a", 17, 16, 8)], "do not fit"),
])
def test_packed_storage_rejects_overlapping_or_out_of_bounds_views(views, error):
    with pytest.raises(RuntimeError, match=error):
        validate_packed_storage(56, 3, views)


def test_prefill_fallback_limits_scores_and_preserves_causal_positions(monkeypatch):
    tokens, heads, kv_heads, dim = 37, 28, 4, 128
    scale = dim ** -0.5
    rng = torch.Generator().manual_seed(61)
    query = torch.randn(tokens, heads, dim, generator=rng).bfloat16()
    key, value = torch.randn(2, tokens, kv_heads, dim, generator=rng).bfloat16()
    expected = paged_attention.dense_attention(query, key, value, scale, causal=True)
    budget = heads * tokens * 7
    monkeypatch.setattr(paged_attention, "PREFILL_SCORE_ELEMENTS", budget)

    original = paged_attention.scaled_dot_product_attention
    areas = []

    def record_scores(q, k, v, **kwargs):
        areas.append(q.shape[1] * q.shape[2] * k.shape[2])
        return original(q, k, v, **kwargs)

    monkeypatch.setattr(paged_attention, "scaled_dot_product_attention", record_scores)
    output = torch.empty_like(query)
    assert paged_attention.prefill_attention(query, key, value, scale, output)
    assert len(areas) == 6 and max(areas) <= budget
    torch.testing.assert_close(output, expected, atol=0.005, rtol=0.025)


@pytest.mark.parametrize("uniform", [False, True])
@pytest.mark.parametrize("value_group_size,page_bytes", [(64, 14_976), (32, 16_000)])
def test_page_matches_codec_for_adjacent_outliers(uniform, value_group_size, page_bytes):
    layout = PageLayout(64, 2, value_group_size=value_group_size)
    generator = torch.Generator().manual_seed(21)
    keys, values = torch.randn(2, 2, 2, 64, 128, generator=generator).to(torch.bfloat16)
    keys[..., 53:69] *= 64
    config = CodecConfig(salient_fraction=0 if uniform else 0.125, donor_policy="min_error")
    packed = quantize(keys, config)
    pages = pack_pages(keys, values, layout, uniform=uniform)
    assert pages.shape == (2, page_bytes)
    fields = layout.views(pages)
    assert fields["key_payload"].nelement() == keys.numel() // 2
    assert fields["value_payload"].nelement() == values.numel() // 4
    torch.testing.assert_close(fields["key_payload"], packed.payload, rtol=0, atol=0)
    actual_k, actual_v = unpack_pages_reference(pages, layout)
    torch.testing.assert_close(actual_k, packed.dequantize(), rtol=0, atol=0)
    v = quantize_values(values, group_size=value_group_size)
    for name, tensor in v.tensors.items():
        assert torch.equal(fields[f"value_{name}"].contiguous().view(torch.uint8), tensor.view(torch.uint8))
    torch.testing.assert_close(actual_v, v.dequantize(), rtol=0, atol=0)
    if uniform:
        assert (fields["key_map"] == -1).all()
        return
    roles = fields["key_map"].reshape(-1, 128)
    for i, role in enumerate(roles):
        sources = packed.salient_channels.reshape(-1, 16)[i].long()
        donors = packed.donor_channels.reshape(-1, 16)[i].long()
        assert sources.tolist() == list(range(53, 69))
        assert torch.cat((sources, donors)).unique().numel() == 32
        assert torch.equal(role[sources].long(), donors)
        assert torch.equal(role[donors].long(), -2 - torch.arange(16))


@pytest.mark.parametrize("block_size", [64, 128, 256])
def test_eight_borrow_pairs_keep_the_page_budget(block_size):
    layout = PageLayout(block_size, 2)
    generator = torch.Generator().manual_seed(243)
    keys, values = torch.randn(2, 3, 2, block_size, 128, generator=generator).to(torch.bfloat16)
    keys[0, ..., 51:69] *= 32
    pages = pack_pages(keys, values, layout, borrow_pairs=8)
    baseline = pack_pages(keys, values, layout)
    assert pages.shape == baseline.shape == (3, layout.page_bytes)
    actual = layout.views(pages)
    original = layout.views(baseline)
    assert not actual["key_padding"][..., 8:].count_nonzero()
    assert ((actual["key_map"] >= 0).sum(-1) == 8).all()
    assert ((actual["key_map"] <= -2).sum(-1) == 8).all()
    for name in ("value_payload", "value_scales", "value_offsets"):
        assert torch.equal(actual[name], original[name])
    expected_k = quantize(keys, CodecConfig(salient_fraction=8 / 128, donor_policy="min_error")).dequantize()
    torch.testing.assert_close(unpack_pages_reference(pages, layout)[0], expected_k, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_adaptive_pages_pick_the_better_bf16_reconstruction_per_head(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Triton GPU required")
    layout = PageLayout(64, 2)
    rng = torch.Generator().manual_seed(243)
    keys, values = torch.randn(2, 2, 2, 64, 128, generator=rng).bfloat16()
    # 同一页的连续 16 个异常通道需要 16 对，另一个 head 的误差在 8 对时更小。
    outliers = keys[0, 1, :, 53:69].clone() * 64
    keys[0, 1].zero_()
    keys[0, 1, :, 53:69] = outliers
    keys[1, 0].zero_()

    keys, values = keys.to(device), values.to(device)
    pages, use_eight, mse = pack_adaptive_pages(keys, values, layout,
                                               donor_backend="triton" if device == "cuda" else "torch")
    fixed_pages = [pack_pages(keys, values, layout, borrow_pairs=pairs) for pairs in (8, 16)]
    fits = [unpack_pages_reference(fixed, layout)[0] for fixed in fixed_pages]
    expected_mse = torch.stack([(fit.float() - keys.float()).square().mean(dim=(-2, -1))
                                for fit in fits], dim=-1)
    torch.testing.assert_close(mse, expected_mse, rtol=0, atol=0)
    assert use_eight.tolist() == [[True, False], [False, True]]
    assert mse[1, 0].tolist() == [0.0, 0.0]
    assert pages.shape == (2, 14_976)
    fields8, fields16 = [layout.views(fixed) for fixed in fixed_pages]
    for name, field in layout.views(pages).items():
        select = use_eight.reshape(2, 2, *([1] * (field.ndim - 2)))
        expected = torch.where(select, fields8[name], fields16[name])
        assert torch.equal(field.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)), name
    roles = layout.views(pages)["key_map"]
    assert (roles >= 0).sum(-1).tolist() == [[8, 16], [16, 8]]
    assert torch.equal((roles >= 0).sum(-1), (roles <= -2).sum(-1))
    assert (roles[0, 1] >= 0).nonzero().flatten().tolist() == list(range(53, 69))
    assert not layout.views(pages)["key_padding"][use_eight][..., 8:].count_nonzero()
    if device == "cuda":
        selected = pack_adaptive_pages(keys, values, layout, donor_backend="triton", key_writer="triton")
        assert all(torch.equal(actual, expected) for actual, expected in zip(selected, (pages, use_eight, mse)))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("block_size", [64, 128, 256])
def test_shared_adaptive_k_preserves_both_candidates_and_page_bytes(device, block_size):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Triton GPU required")
    rng = torch.Generator().manual_seed(918)
    layout = PageLayout(block_size, 2)
    keys, values = torch.randn(2, 3, block_size, 2, 128, generator=rng).bfloat16().to(device)
    keys, values = keys.transpose(1, 2), values.transpose(1, 2)
    keys[0, 0, :, 53:69] *= 64
    keys[1].zero_()
    backend = "triton" if device == "cuda" else "torch"
    eight, sixteen, _ = quantize_borrow_candidates(keys, donor_backend=backend)
    for pairs, candidate in ((8, eight), (16, sixteen)):
        expected = quantize(keys, CodecConfig(salient_fraction=pairs / 128, donor_policy="min_error",
                                              donor_backend=backend))
        for name, tensor in candidate.tensors.items():
            actual_bytes = tensor.contiguous().view(torch.uint8)
            expected_bytes = expected.tensors[name].contiguous().view(torch.uint8)
            assert torch.equal(actual_bytes, expected_bytes), (pairs, name)
    baseline = pack_adaptive_pages(keys, values, layout, donor_backend=backend)
    shared = pack_adaptive_pages(keys, values, layout, donor_backend=backend, share_key_work=True)
    assert all(torch.equal(a, b) for a, b in zip(baseline, shared, strict=True))


def expected_decode(query, keys, values, sealed_pages, block, scale, borrow_pairs=16, *,
                    uniform=False, value_group_size=64):
    if sealed_pages:
        full = sealed_pages * block
        shape = (sealed_pages, block, keys.shape[1], keys.shape[2])
        key_pages = keys[:full].reshape(shape).transpose(1, 2)
        key_config = CodecConfig(salient_fraction=0 if uniform else 0.125, donor_policy="min_error")
        key_ref = quantize(key_pages, key_config).dequantize()
        if borrow_pairs == "adaptive":
            eight = quantize(key_pages, CodecConfig(salient_fraction=8 / 128,
                                                    donor_policy="min_error")).dequantize()
            error8 = (eight.float() - key_pages.float()).square().mean(dim=(-2, -1), keepdim=True)
            error16 = (key_ref.float() - key_pages.float()).square().mean(dim=(-2, -1), keepdim=True)
            key_ref = torch.where(error8 < error16, eight, key_ref)
        value_ref = quantize_values(values[:full].reshape(shape).transpose(1, 2),
                                    group_size=value_group_size).dequantize()
        key_ref = key_ref.transpose(1, 2).reshape_as(keys[:full])
        value_ref = value_ref.transpose(1, 2).reshape_as(values[:full])
        keys = torch.cat((keys[:4], key_ref[4:], keys[full:]))
        values = torch.cat((values[:4], value_ref[4:], values[full:]))
    share = query.shape[1] // keys.shape[1]
    keys = keys.float().repeat_interleave(share, dim=1)
    values = values.float().repeat_interleave(share, dim=1)
    weights = (torch.einsum("qhd,khd->qhk", query.float(), keys) * scale).softmax(dim=-1)
    return torch.einsum("qhk,khd->qhd", weights, values)


def _check_page_boundaries(mode, tile, direct, borrow_pairs, share_adaptive_k, *,
                           heads, query_heads, value_group_size=64):
    fused = mode in ("fused", "uniform-fused")
    if fused and not torch.cuda.is_available():
        pytest.skip("Triton GPU required")
    device = "cuda" if fused else "cpu"
    torch.manual_seed(83)
    block = 64
    scale = 128 ** -0.5
    layout = PageLayout(block, heads, value_group_size=value_group_size)
    # A neighboring layer shares the backing allocation. Its bytes must survive.
    backing = torch.full((11, 2, layout.page_bytes), 0xAB, dtype=torch.uint8, device=device)
    pool = backing[:, 0]
    donor_backend = "triton" if direct or (mode == "fused" and borrow_pairs == "adaptive") else "torch"
    uniform = mode == "uniform-fused"
    state = PagedAttention(layout, scale, mode="fused" if fused else mode, tile=tile, direct_write=direct,
                           donor_backend=donor_backend, borrow_pairs=borrow_pairs, uniform=uniform,
                           share_adaptive_k=share_adaptive_k)

    def run(ids, prefill, steps):
        ids = torch.tensor(ids, dtype=torch.int32, device=device)
        seq_len = prefill + steps
        key, value = torch.randn(2, seq_len, heads, 128, dtype=torch.bfloat16, device=device)
        queries = torch.randn(seq_len, query_heads, 128, dtype=torch.bfloat16, device=device)
        state.forward(queries[:prefill], key[:prefill], value[:prefill], pool,
                      PageStep(prefill, 0, int(ids[0]), ids), torch.empty_like(queries[:prefill]))
        for context in range(prefill, seq_len):
            before = context // block
            end = context + 1
            query = queries[context:end]
            output = state.forward(query, key[context:end], value[context:end], pool,
                                   PageStep(1, context, int(ids[0]), ids), torch.empty_like(query))
            expected = expected_decode(query, key[:end], value[:end], before, block, scale, borrow_pairs,
                                       uniform=uniform, value_group_size=value_group_size)
            torch.testing.assert_close(output.float(), expected,
                                       atol=0.018 if fused else 0.005, rtol=0.025)
            assert state.sealed_pages == end // block
        return pool[ids[0]].clone()

    # Prefill seals one scattered page. Decode fills the second and reads a third.
    original = run([7, 2, 9], 2 * block - 2, 4)
    # Reset at context zero on the same first physical page. Its old bytes
    # cannot affect sub-page decode, and are overwritten when the page seals.
    run([7], 2, 4)
    assert torch.equal(pool[7], original)
    updated = run([7, 9, 2], block - 1, 3)
    assert not torch.equal(updated, original)
    assert (backing[:, 1] == 0xAB).all()
    assert (pool[4] == 0xAB).all()
    if borrow_pairs == "adaptive":
        stats = state.adaptive_k_report()
        assert sum(stats["pages_by_eight_heads"]) == 3
        assert sum(stats["borrow_pair_counts"].values()) == stats["page_heads"] == 3 * heads
        assert stats["mean_mse"]["selected"] <= min(stats["mean_mse"]["8"], stats["mean_mse"]["16"])


@pytest.mark.parametrize("mode,tile,direct,borrow_pairs,share_adaptive_k", [
    ("reference", 32, False, 16, False), ("reference", 32, False, "adaptive", False),
    ("fused", 32, False, 16, False), ("fused", 16, True, 16, False), ("fused", 64, True, 16, False),
    ("fused", 32, False, "adaptive", False),
    ("reference", 32, False, "adaptive", True), ("fused", 32, False, "adaptive", True),
    ("uniform-fused", 32, False, 16, False),
])
def test_page_boundaries_scatter_and_reuse(mode, tile, direct, borrow_pairs, share_adaptive_k):
    _check_page_boundaries(mode, tile, direct, borrow_pairs, share_adaptive_k, heads=2, query_heads=4)


@pytest.mark.parametrize("mode", ("reference", "fused"))
@pytest.mark.parametrize("heads,query_heads,value_group_size", [(8, 32, 64), (4, 20, 32)])
def test_qwen3_page_boundaries_scatter_and_reuse(mode, heads, query_heads, value_group_size):
    _check_page_boundaries(mode, 32, False, "adaptive", False, heads=heads, query_heads=query_heads,
                           value_group_size=value_group_size)


def test_prefill_seal_batch_preserves_pages_and_boundary_decode(monkeypatch):
    layout = PageLayout(64, 1)
    scale = layout.dim ** -0.5
    full_pages = 70
    prefill_tokens = (full_pages + 1) * layout.block_size - 1
    generator = torch.Generator().manual_seed(18)
    query, key, value = torch.randn(3, prefill_tokens + 1, 1, 128, generator=generator).bfloat16()
    table = torch.randperm(full_pages + 1, generator=generator, dtype=torch.int32) + 1
    prefill = PageStep(prefill_tokens, 0, int(table[0]), table)
    decode = PageStep(1, prefill_tokens, int(table[0]), table)
    # 这里只检查量化写页和跨页解码，避免为构造多批完整页计算整个 prefill score 矩阵。
    monkeypatch.setattr(paged_attention, "prefill_attention", lambda *args: False)
    assert PagedAttention(layout, scale).seal_batch_pages == 8
    results = []

    for batch in (8, 32, 64):
        state = PagedAttention(layout, scale, seal_batch_pages=batch)
        pool = torch.full((full_pages + 3, layout.page_bytes), 0xAB, dtype=torch.uint8)
        with patch.object(state, "_seal", wraps=state._seal) as seal:
            state.forward(query[:-1], key[:-1], value[:-1], pool, prefill, torch.empty_like(query[:-1]))
            actual = [len(call.args[3]) for call in seal.call_args_list]
            assert actual == [min(batch, full_pages - begin) for begin in range(0, full_pages, batch)]
            assert (pool[table[-1]] == 0xAB).all()
            output = state.forward(query[-1:], key[-1:], value[-1:], pool, decode, torch.empty_like(query[-1:]))
            assert len(seal.call_args.args[3]) == 1 and state.sealed_pages == full_pages + 1
        assert (pool[[0, -1]] == 0xAB).all()
        results.append((pool, output))

    first_pool, first_output = results[0]
    for pool, output in results[1:]:
        assert torch.equal(pool, first_pool)
        assert torch.equal(output, first_output)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("block", [64, 128, 256])
@pytest.mark.parametrize("change", ["value", "key-writer"])
@pytest.mark.parametrize("value_group_size", [64, 32])
def test_adaptive_triton_preserves_page_bytes_and_reuse(monkeypatch, device, block, change, value_group_size):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Triton GPU required")
    calls = []
    if device == "cpu":
        # 本地只验证后端选择。实卡用例执行真正的 Triton V2。
        def encode(values, group_size=64):
            calls.append(values.shape[0])
            assert group_size == value_group_size
            return quantize_values(values, bits=2, group_size=group_size)

        def write_keys(eight, sixteen, use_eight, layout, pages):
            calls.append(pages.shape[0])
            fields = layout.views(pages)
            alternate = {name: torch.empty_like(field) for name, field in fields.items() if name.startswith("key_")}
            _write_reference_key(fields, sixteen)
            _write_reference_key(alternate, eight)
            for name, other in alternate.items():
                field = fields[name]
                mask = use_eight.reshape(*use_eight.shape, *([1] * (field.ndim - 2)))
                field.copy_(torch.where(mask, other, field))

        packing = ModuleType("inquant.paged_kv.packing")
        packing.quantize_v2 = encode
        packing.write_adaptive_key_fields = write_keys
        monkeypatch.setitem(sys.modules, packing.__name__, packing)

    mode, donor = ("fused", "triton") if device == "cuda" else ("reference", "torch")
    layout = PageLayout(block, 4, value_group_size=value_group_size)
    rng = torch.Generator().manual_seed(147)
    tokens = 3 * block + 1
    query, keys = torch.randn(2, tokens, 4, 128, generator=rng).to(device, dtype=torch.bfloat16)
    values = torch.randn(tokens, 4, 256, generator=rng).to(device, dtype=torch.bfloat16)[..., ::2]
    values[0, 0].fill_(-0.0)
    values[1, 0].zero_()
    values[1, 0, ::2].fill_(-0.0)
    monkeypatch.setattr(paged_attention, "prefill_attention", lambda *args: False)

    common = dict(mode=mode, donor_backend=donor, seal_batch_pages=1, borrow_pairs="adaptive")
    new_options = {"value_backend": "triton"}
    if change == "key-writer":
        common["value_backend"] = "triton" if device == "cuda" else "torch"
        new_options = {"adaptive_k_writer": "triton"}
    old = PagedAttention(layout, layout.dim ** -0.5, **common)
    new = PagedAttention(layout, layout.dim ** -0.5, **new_options, **common)
    baseline = torch.full((11, 2, layout.page_bytes), 0xA9, device=device, dtype=torch.uint8)
    candidate = baseline.clone()
    ids = torch.tensor([7, 2, 9, 3], device=device, dtype=torch.int32)
    # 预填充写两页，解码写第三页后再读，最后把第一页交给另一个请求。
    cases = ((0, 3 * block - 1, 0, ids), (3 * block - 1, 3 * block, 3 * block - 1, ids),
             (3 * block, tokens, 3 * block, ids), (block, 2 * block, 0, ids[:1]))
    for start, stop, context, table in cases:
        step = PageStep(stop - start, context, 7, table)
        q, k, v = query[start:stop], keys[start:stop], values[start:stop]
        expected = old.forward(q, k, v, baseline[:, 0], step, torch.empty_like(q))
        actual = new.forward(q, k, v, candidate[:, 0], step, torch.empty_like(q))
        assert torch.equal(candidate, baseline)
        if context:
            assert torch.equal(actual, expected)
    assert (candidate[:, 1] == 0xA9).all()
    assert (candidate[4, 0] == 0xA9).all()

    invalid = values[:block].clone()
    invalid[-1, 0, 3] = float("nan")
    with pytest.raises(ValueError, match="must be finite"):
        new.forward(query[:block], keys[:block], invalid, candidate[:, 0],
                    PageStep(block, 0, 7, ids[:1]), torch.empty_like(query[:block]))
    assert torch.equal(candidate, baseline)
    if device == "cpu":
        assert calls == [1, 1, 1, 1, 1]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("block", [64, 128, 256])
@pytest.mark.parametrize("shared", [False, True])
def test_check_k_by_layer_rejects_later_batch_before_writing(monkeypatch, device, block, shared):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Triton GPU required")
    mode, donor = ("fused", "triton") if device == "cuda" else ("reference", "torch")
    layout = PageLayout(block, 2)
    tokens = 3 * block
    rng = torch.Generator().manual_seed(81)
    query = torch.randn(tokens, 4, layout.dim, generator=rng).to(device, dtype=torch.bfloat16)
    keys, values = torch.randn(2, tokens, layout.heads, layout.dim, generator=rng).to(
        device, dtype=torch.bfloat16)
    table = torch.tensor([7, 2, 9], device=device, dtype=torch.int32)
    prefill = PageStep(tokens - 1, 0, 7, table)
    decode = PageStep(1, tokens - 1, 7, table)
    monkeypatch.setattr(paged_attention, "prefill_attention", lambda *args: False)

    kwargs = dict(mode=mode, donor_backend=donor, seal_batch_pages=1,
                  borrow_pairs="adaptive", share_adaptive_k=shared)
    baseline = PagedAttention(layout, layout.dim ** -0.5, **kwargs)
    checked = PagedAttention(layout, layout.dim ** -0.5, check_k_by_layer=True, **kwargs)
    expected = torch.full((11, 2, layout.page_bytes), 0xAB, device=device, dtype=torch.uint8)
    actual = expected.clone()
    bad = keys.clone()
    # 第二个封页批次含 NaN。按层检查须在写第一页之前拒绝请求。
    bad[block + 1, 0, 13] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        checked.forward(query[:-1], bad[:-1], values[:-1], actual[:, 0], prefill, torch.empty_like(query[:-1]))
    assert torch.equal(actual, expected)
    assert checked.adaptive_k_report() is None

    outputs = []
    for attention, backing in ((baseline, expected), (checked, actual)):
        attention.forward(query[:-1], keys[:-1], values[:-1], backing[:, 0], prefill, torch.empty_like(query[:-1]))
        outputs.append(attention.forward(query[-1:], keys[-1:], values[-1:], backing[:, 0], decode,
                                         torch.empty_like(query[-1:])))
        assert attention.sealed_pages == 3
    assert torch.equal(actual, expected)
    assert torch.equal(*outputs)
    assert (actual[:, 1] == 0xAB).all()


def test_mismatched_continuation_and_profile_keep_old_state():
    layout = PageLayout(64, 1)
    state = PagedAttention(layout, 128 ** -0.5)
    cache = torch.zeros(6, layout.page_bytes, dtype=torch.uint8)
    data = torch.zeros(1, 1, 128, dtype=torch.bfloat16)
    output = torch.empty_like(data)
    tables = torch.tensor([5])
    state.forward(data, data, data, cache, PageStep(1, 0, 5, tables), output)
    state.forward(data, data, data, cache, None, output)
    assert state.tokens == 1 and state.prefill_calls == 1
    with pytest.raises(RuntimeError, match="request state"):
        state.forward(data, data, data, cache, PageStep(1, 1, 4, torch.tensor([4])), output)
    assert state.tokens == 1 and state.decode_calls == 0


@pytest.mark.parametrize("context", [2, 4, 62, 63])
def test_fused_append_precedes_page_sealing(monkeypatch, context):
    """The fused path passes a new token once and seals only after writing it."""
    layout = PageLayout(64, 1)
    state = PagedAttention(layout, 128 ** -0.5, mode="fused", workspace=object())
    page_ids = torch.tensor([0], dtype=torch.int32)
    pool = torch.zeros((1, layout.page_bytes), dtype=torch.uint8)
    query = torch.zeros((1, 1, 128), dtype=torch.bfloat16)
    key, value = query + 2, query + 3
    state.allocate_aux(query)
    state.dense.zero_()
    state.first_page = 0
    state.tokens = context
    events = []

    def decode(q, pages, ids, dense, count, tail, sink, spec, workspace, scale, out, **options):
        assert (count, tail, sink) == (0, context + 1, min(context + 1, 4))
        assert options["input_precision"] == "ieee"
        assert dense[:, :, 4 + context].count_nonzero() == 0
        k, v = options["append"]
        assert k.data_ptr() == key.data_ptr() and v.data_ptr() == value.data_ptr()
        dense[0, :, 4 + context].copy_(k[0])
        dense[1, :, 4 + context].copy_(v[0])
        events.append("append")
        return out.zero_()

    def seal(keys, values, *args, **kwargs):
        assert torch.equal(keys[0, :, -1], key[0])
        assert torch.equal(values[0, :, -1], value[0])
        events.append("seal")

    monkeypatch.setitem(sys.modules, "inquant.paged_kv.kernels", SimpleNamespace(paged_decode=decode))
    monkeypatch.setattr(state, "_seal", seal)
    state.forward(query, key, value, pool, PageStep(1, context, 0, page_ids), torch.empty_like(query))
    assert events == (["append", "seal"] if context == 63 else ["append"])
