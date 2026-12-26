"""Fused paged K4/V2 decode. No dense history or host page lookup."""
import math

import torch
import triton
import triton.language as tl
from inquant.triton_attention import _decode_tile, _decode_value_tile, _reduce_partials


@triton.jit
def _paged_partials(Q, CACHE, BLOCKS, DENSE, PARTIAL, NEW_K, NEW_V,
                    N_PAGES, TAIL_T, SINK_T, PARTITIONS,
                    SCALE: tl.constexpr, H: tl.constexpr, GROUPS: tl.constexpr,
                    B: tl.constexpr, SINK_SLOTS: tl.constexpr, PAGE_STRIDE: tl.constexpr,
                    KS: tl.constexpr, KM: tl.constexpr, KP: tl.constexpr,
                    VP: tl.constexpr, VS: tl.constexpr, VO: tl.constexpr, V_GROUP_SIZE: tl.constexpr,
                    PRECISION: tl.constexpr, TILE: tl.constexpr,
                    APPEND: tl.constexpr, K_STRIDE_H: tl.constexpr, K_STRIDE_D: tl.constexpr,
                    V_STRIDE_H: tl.constexpr, V_STRIDE_D: tl.constexpr, Q_TILE: tl.constexpr = 16):
    kvh, part = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, 128)
    g = tl.arange(0, Q_TILE)
    head = kvh * GROUPS + g
    q = tl.load(Q + head[:, None] * 128 + d[None, :], mask=g[:, None] < GROUPS, other=0)
    m = tl.full((Q_TILE,), float('-inf'), tl.float32)
    norm = tl.full((Q_TILE,), 0., tl.float32)
    acc = tl.full((Q_TILE, 128), 0., tl.float32)
    if part < N_PAGES:
        # 通过 block table 读取物理页。交错布局下 PAGE_STRIDE 可以大于单层页宽。
        block = tl.load(BLOCKS + part).to(tl.int64)
        page = CACHE + block * PAGE_STRIDE
        scales = (page + KS).to(tl.pointer_type(tl.float32))
        roles = (page + KM).to(tl.pointer_type(tl.int16))
        padding = (page + KP).to(tl.pointer_type(tl.float32))
        vscales = (page + VS).to(tl.pointer_type(tl.float16))
        offsets = (page + VO).to(tl.pointer_type(tl.float16))
        for base in range(B // TILE):
            t = base * TILE + tl.arange(0, TILE)
            # sink 由最后一个 BF16 分区处理，压缩历史中相同位置必须屏蔽。
            valid = (part * B + t) >= SINK_T
            keys = _decode_tile(page, scales, padding, roles, t, d, valid, kvh, H, B, 128, 16)
            values = _decode_value_tile(page + VP, vscales, offsets, t, d, valid, kvh, B, 128, 2, V_GROUP_SIZE)
            score = tl.dot(q, tl.trans(keys.to(q.dtype)), input_precision=PRECISION) * SCALE
            score = tl.where(valid[None, :], score, float('-inf'))
            next_m = tl.maximum(m, tl.max(score, 1))
            # A wide sink may mask a whole leading tile. Keep m = -inf
            # until a live token arrives, with zero probability for that tile.
            shift = next_m
            if SINK_SLOTS >= TILE:
                shift = tl.where(next_m == float('-inf'), 0.0, next_m)
            alpha = tl.exp(m - shift)
            p = tl.exp(score - shift[:, None])
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), values.to(q.dtype), input_precision=PRECISION)
            norm = norm * alpha + tl.sum(p, 1)
            m = next_m
    else:
        # 最后一分区读取精确 BF16 sink/tail。首个页尚未封页时，两段有重合位置。
        if APPEND:
            fresh_k = tl.load(NEW_K + kvh * K_STRIDE_H + d * K_STRIDE_D)
            fresh_v = tl.load(NEW_V + kvh * V_STRIDE_H + d * V_STRIDE_D)
            append_tail = SINK_SLOTS + TAIL_T - 1
            append_sink = (N_PAGES == 0) & (TAIL_T <= SINK_T)
            dense_head = DENSE + kvh * (B + SINK_SLOTS) * 128 + d
            dense_value = dense_head + H * (B + SINK_SLOTS) * 128
            tl.store(dense_head + append_tail * 128, fresh_k)
            tl.store(dense_value + append_tail * 128, fresh_v)
            if append_sink:
                tl.store(dense_head + (TAIL_T - 1) * 128, fresh_k)
                tl.store(dense_value + (TAIL_T - 1) * 128, fresh_v)
        for base in range(triton.cdiv(B + SINK_SLOTS, TILE)):
            t = base * TILE + tl.arange(0, TILE)
            tail_index = t - SINK_SLOTS
            valid = (t < SINK_T) | ((tail_index >= 0) & (tail_index < TAIL_T)
                                    & (N_PAGES * B + tail_index >= SINK_T))
            pos = (kvh * (B + SINK_SLOTS) + t[:, None]) * 128 + d[None, :]
            previous = valid
            if APPEND:
                fresh = valid & ((t == append_tail) | (append_sink & (t == TAIL_T - 1)))
                previous = previous & ~fresh
            keys = tl.load(DENSE + pos, mask=previous[:, None], other=0)
            values = tl.load(DENSE + H * (B + SINK_SLOTS) * 128 + pos, mask=previous[:, None], other=0)
            if APPEND:
                # New positions use registers. No load depends on stores in this program.
                keys = tl.where(fresh[:, None], fresh_k[None, :], keys)
                values = tl.where(fresh[:, None], fresh_v[None, :], values)
            score = tl.dot(q, tl.trans(keys), input_precision=PRECISION) * SCALE
            score = tl.where(valid[None, :], score, float('-inf'))
            next_m = tl.maximum(m, tl.max(score, 1))
            # A wide sink may mask a whole leading tile. Keep m = -inf
            # until a live token arrives, with zero probability for that tile.
            shift = next_m
            if SINK_SLOTS >= TILE:
                shift = tl.where(next_m == float('-inf'), 0.0, next_m)
            alpha = tl.exp(m - shift)
            p = tl.exp(score - shift[:, None])
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), values, input_precision=PRECISION)
            norm = norm * alpha + tl.sum(p, 1)
            m = next_m
    ptr = PARTIAL + (head * PARTITIONS + part) * 130
    tl.store(ptr[:, None] + d[None, :], acc, mask=g[:, None] < GROUPS)
    tl.store(ptr + 128, m, mask=g < GROUPS)
    tl.store(ptr + 129, norm, mask=g < GROUPS)


def paged_decode(query, cache, blocks, dense, num_pages, tail_tokens,
                 sink_tokens, layout, workspace, scale, output=None, *,
                 input_precision="ieee", tile=32, append=None):
    if query.ndim != 3 or query.shape[0] != 1 or query.shape[-1] != 128 or query.dtype != torch.bfloat16:
        raise ValueError("Paged decode expects one BF16 query [1, heads, 128]")
    hq, hkv = query.shape[1], layout.heads
    if not hq or hq % hkv or hq // hkv > 16:
        raise ValueError("Expected 1..16 query heads per KV head")
    if (dense.ndim != 4 or dense.shape[:2] != (2, hkv) or dense.shape[-1] != layout.dim
            or not dense.is_contiguous() or dense.dtype != query.dtype or dense.device != query.device):
        raise ValueError("Expected contiguous dense KV [2, KV heads, sink slots + block size, channels]")
    # Pages may be interleaved across layers, but each page contains densely
    # packed bytes, including fields read through aligned FP32 pointers.
    if (cache.ndim != 2 or cache.shape[1] != layout.page_bytes or cache.dtype != torch.uint8
            or cache.device != query.device or cache.stride(1) != 1 or cache.stride(0) < layout.page_bytes
            or cache.stride(0) % 4 or cache.storage_offset() % 4):
        raise ValueError("Expected aligned packed uint8 pages with contiguous bytes within each page")
    if (blocks.ndim != 1 or blocks.dtype not in (torch.int32, torch.int64)
            or blocks.device != query.device or not 0 <= num_pages <= blocks.numel()):
        raise ValueError("Expected a one-dimensional integer block table covering all sealed pages")
    if output is not None:
        if output.shape != query.shape or output.dtype != query.dtype or output.device != query.device:
            raise ValueError("Paged decode output must match the query shape, dtype and device")
        if not output.is_contiguous():
            # Two [head, channel] positions alias iff their stride multiples
            # meet within both dimensions. Preserve e.g. transposed outputs.
            sh, sd = output.stride()[1:]
            unit = math.gcd(sh, sd)
            if sd == 0 or (sd // unit < hq and sh // unit < layout.dim):
                raise ValueError("Paged decode output cannot have overlapping elements")
    sink_slots = dense.shape[2] - layout.block_size
    if not 0 <= sink_tokens <= sink_slots or not 0 <= tail_tokens <= layout.block_size:
        raise ValueError("Live sink and tail must fit their reserved slots")
    if append is not None and tail_tokens == 0:
        raise ValueError("Appending a token requires a live tail slot")
    if not query.is_contiguous():
        query = query.contiguous()
    # The Triton kernels index BLOCKS and OUTPUT as flat arrays. Normalize
    # only strided views and keep the usual vLLM path free of extra copies.
    if not blocks.is_contiguous():
        blocks = blocks[:num_pages].contiguous()
    # 每个封页一分区，BF16 sink 与 tail 共享额外一分区。
    parts = num_pages + 1
    scratch = workspace.acquire((hq, parts, 130), query.device)
    target = output if output is not None and output.is_contiguous() else torch.empty_like(query)
    if append is None:
        new_key = new_value = query
    else:
        new_key, new_value = append
        expected = (1, hkv, 128)
        if any(tensor.shape != expected or tensor.dtype != query.dtype or tensor.device != query.device
               for tensor in append):
            raise ValueError("Expected one new BF16 key and value per KV head")
    offsets = layout.offsets
    _paged_partials[(hkv, parts)](
        query, cache, blocks, dense, scratch, new_key, new_value, num_pages, tail_tokens, sink_tokens, parts,
        scale, hkv, hq // hkv, layout.block_size, sink_slots, cache.stride(0),
        offsets['key_scales'], offsets['key_map'], offsets['key_padding'],
        offsets['value_payload'], offsets['value_scales'], offsets['value_offsets'],
        layout.value_group_size, input_precision, tile, append is not None,
        *new_key.stride()[-2:], *new_value.stride()[-2:],
        num_warps=4,
    )
    _reduce_partials[(hq, 4)](scratch, target, parts, 128, triton.next_power_of_2(parts), 32, num_warps=4)
    if output is not None and target is not output:
        return output.copy_(target)
    return target
