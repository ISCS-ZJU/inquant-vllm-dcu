"""Fused paged K4/V2 decode. No dense history or host page lookup."""
import torch
import triton
import triton.language as tl
from inquant.triton_attention import _decode_tile, _decode_value_tile, _reduce_partials


@triton.jit
def _paged_partials(Q, CACHE, BLOCKS, DENSE, PARTIAL,
                    N_PAGES, TAIL_T, SINK_T, PARTITIONS,
                    SCALE: tl.constexpr, H: tl.constexpr, GROUPS: tl.constexpr,
                    B: tl.constexpr, SINK_SLOTS: tl.constexpr, PAGE_STRIDE: tl.constexpr,
                    KS: tl.constexpr, KM: tl.constexpr, KP: tl.constexpr,
                    VP: tl.constexpr, VS: tl.constexpr, VO: tl.constexpr, V_GROUP_SIZE: tl.constexpr,
                    PRECISION: tl.constexpr, TILE: tl.constexpr, Q_TILE: tl.constexpr = 16):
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
            alpha = tl.exp(m - next_m)
            p = tl.exp(score - next_m[:, None])
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), values.to(q.dtype), input_precision=PRECISION)
            norm = norm * alpha + tl.sum(p, 1)
            m = next_m
    else:
        # 最后一分区读取精确 BF16 sink/tail。首个页尚未封页时，两段有重合位置。
        dense_tokens: tl.constexpr = B + SINK_SLOTS
        for base in range(triton.cdiv(dense_tokens, TILE)):
            t = base * TILE + tl.arange(0, TILE)
            tail_index = t - SINK_SLOTS
            valid_tail = (tail_index >= 0) & (tail_index < TAIL_T) & (N_PAGES * B + tail_index >= SINK_T)
            valid = (t < SINK_T) | valid_tail
            pos = (kvh * dense_tokens + t[:, None]) * 128 + d[None, :]
            keys = tl.load(DENSE + pos, mask=valid[:, None], other=0)
            values = tl.load(DENSE + H * dense_tokens * 128 + pos, mask=valid[:, None], other=0)
            score = tl.dot(q, tl.trans(keys), input_precision=PRECISION) * SCALE
            score = tl.where(valid[None, :], score, float('-inf'))
            next_m = tl.maximum(m, tl.max(score, 1))
            alpha = tl.exp(m - next_m)
            p = tl.exp(score - next_m[:, None])
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), values, input_precision=PRECISION)
            norm = norm * alpha + tl.sum(p, 1)
            m = next_m
    ptr = PARTIAL + (head * PARTITIONS + part) * 130
    tl.store(ptr[:, None] + d[None, :], acc, mask=g[:, None] < GROUPS)
    tl.store(ptr + 128, m, mask=g < GROUPS)
    tl.store(ptr + 129, norm, mask=g < GROUPS)


def paged_decode(query, cache, blocks, dense, num_pages, tail_tokens,
                 sink_tokens, layout, workspace, scale, output=None, *,
                 input_precision="ieee", tile=32):
    if query.shape[0] != 1 or query.shape[-1] != 128 or query.dtype != torch.bfloat16:
        raise ValueError("Paged decode expects one BF16 query [1, heads, 128]")
    hq, hkv = query.shape[1], layout.heads
    if hq % hkv or hq // hkv > 16:
        raise ValueError("Expected 1..16 query heads per KV head")
    if dense.ndim != 4 or dense.shape[:2] != (2, hkv) or dense.shape[-1] != layout.dim or not dense.is_contiguous():
        raise ValueError("Expected contiguous dense KV [2, KV heads, sink slots + block size, channels]")
    sink_slots = dense.shape[2] - layout.block_size
    if not 0 <= sink_tokens <= sink_slots or not 0 <= tail_tokens <= layout.block_size:
        raise ValueError("Live sink and tail must fit their reserved slots")
    if not query.is_contiguous():
        query = query.contiguous()
    # 每个封页一分区，BF16 sink 与 tail 共享额外一分区。
    parts = num_pages + 1
    scratch = workspace.acquire((hq, parts, 130), query.device)
    if output is None:
        output = torch.empty_like(query)
    offsets = layout.offsets
    _paged_partials[(hkv, parts)](
        query, cache, blocks, dense, scratch, num_pages, tail_tokens, sink_tokens, parts,
        scale, hkv, hq // hkv, layout.block_size, sink_slots, cache.stride(0),
        offsets['key_scales'], offsets['key_map'], offsets['key_padding'],
        offsets['value_payload'], offsets['value_scales'], offsets['value_offsets'],
        layout.value_group_size, input_precision, tile,
        num_warps=4,
    )
    _reduce_partials[(hq, 4)](scratch, output, parts, 128, triton.next_power_of_2(parts), 32, num_warps=4)
    return output
