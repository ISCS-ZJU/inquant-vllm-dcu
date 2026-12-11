"""Pack V2 groups and write codec output directly to physical pages."""
import torch
import triton
import triton.language as tl

from inquant.value_codec import PackedValues

FP16_MIN_NORMAL = torch.finfo(torch.float16).tiny
FP16_MAX = torch.finfo(torch.float16).max
FP32_MAX = torch.finfo(torch.float32).max


@triton.jit
def _quantize_v2(values, payload, scales, offsets, status, groups,
                 HEADS: tl.constexpr, TOKENS: tl.constexpr,
                 STRIDE_PAGE: tl.constexpr, STRIDE_HEAD: tl.constexpr,
                 STRIDE_TOKEN: tl.constexpr, STRIDE_CHANNEL: tl.constexpr,
                 GROUP_SIZE: tl.constexpr, GROUPS_PER_TILE: tl.constexpr,
                 MIN_SCALE: tl.constexpr, MAX_PARAMETER: tl.constexpr, MAX_VALUE: tl.constexpr):
    GROUPS_PER_TOKEN: tl.constexpr = 128 // GROUP_SIZE
    BYTES_PER_GROUP: tl.constexpr = GROUP_SIZE // 4
    row = tl.program_id(0) * GROUPS_PER_TILE + tl.arange(0, GROUPS_PER_TILE)
    channel = tl.arange(0, GROUP_SIZE)
    page = (row // (HEADS * TOKENS * GROUPS_PER_TOKEN)).to(tl.int64)
    head = row // (TOKENS * GROUPS_PER_TOKEN) % HEADS
    token = row // GROUPS_PER_TOKEN % TOKENS
    start = (page * STRIDE_PAGE + head * STRIDE_HEAD + token * STRIDE_TOKEN
             + (row % GROUPS_PER_TOKEN) * GROUP_SIZE * STRIDE_CHANNEL)
    data = tl.load(values + start[:, None] + channel[None, :] * STRIDE_CHANNEL,
                   row[:, None] < groups, other=0).to(tl.float32)
    lower = tl.min(data, axis=1)
    upper = tl.max(data, axis=1)
    # 量化码以写入页内的 FP16 元数据为准，最小 scale 取 FP16 正规数下界。
    offset = lower.to(tl.float16)
    scale = tl.maximum((upper - lower) * (1.0 / 3.0), MIN_SCALE).to(tl.float16)
    offset_fp32, scale_fp32 = offset.to(tl.float32), scale.to(tl.float32)
    ratio = tl.div_rn(data - offset_fp32[:, None], scale_fp32[:, None])
    clipped = tl.minimum(tl.maximum(ratio, 0.0), 3.0)
    base = clipped.to(tl.int32)
    remainder = clipped - base.to(tl.float32)
    # 与 torch.round 一致，半格向偶数舍入。每四个 2-bit 码占一个字节。
    up = (remainder > 0.5) | ((remainder == 0.5) & ((base & 1) != 0))
    codes = tl.reshape(base + up.to(tl.int32), (GROUPS_PER_TILE, BYTES_PER_GROUP, 4))
    shifts = tl.arange(0, 4) * 2
    data_bytes = tl.sum(codes << shifts[None, None, :], axis=2)
    out = row[:, None] * BYTES_PER_GROUP + tl.arange(0, BYTES_PER_GROUP)[None, :]
    tl.store(payload + out, data_bytes.to(tl.uint8), row[:, None] < groups)
    tl.store(scales + row, scale, row < groups)
    tl.store(offsets + row, offset, row < groups)

    finite = tl.min((tl.abs(data) <= MAX_VALUE).to(tl.int32), axis=1) != 0
    valid = finite & (tl.abs(offset_fp32) <= MAX_PARAMETER) & (scale_fp32 <= MAX_PARAMETER)
    bad = tl.max(((row < groups) & ~valid).to(tl.int32), axis=0)
    negative_zero = tl.max((data.to(tl.uint32, bitcast=True) == 0x80000000).to(tl.int32), axis=1)
    zero_sign = tl.max(((row < groups) & (lower == 0.0) & (negative_zero != 0)).to(tl.int32), axis=0)
    flags = bad | (zero_sign << 1)
    if flags != 0:
        tl.atomic_or(status, flags, sem="relaxed")


@torch.no_grad()
def quantize_v2(values, group_size=64):
    """Pack BF16 V into the reference 2-bit format with 32- or 64-channel groups."""
    if type(group_size) is not int or group_size not in (32, 64):
        raise ValueError("Expected a V2 group size of 32 or 64")
    if (values.ndim != 4 or min(values.shape) < 1 or values.shape[-1] != 128
            or values.dtype != torch.bfloat16 or not values.is_cuda):
        raise ValueError("Expected nonempty BF16 [pages, heads, tokens, 128] on a CUDA device")
    pages, heads, tokens, _ = values.shape
    groups_per_token = 128 // group_size
    groups = pages * heads * tokens * groups_per_token
    groups_per_tile = 4
    payload = torch.empty((pages, heads, tokens, 32), dtype=torch.uint8, device=values.device)
    scale = torch.empty((pages, heads, tokens, groups_per_token), dtype=torch.float16, device=values.device)
    offset = torch.empty_like(scale)
    status = torch.zeros((), dtype=torch.int32, device=values.device)
    _quantize_v2[(triton.cdiv(groups, groups_per_tile),)](
        values, payload, scale, offset, status, groups, heads, tokens, *values.stride(),
        group_size, groups_per_tile, FP16_MIN_NORMAL, FP16_MAX, FP32_MAX,
        num_warps=4, enable_fp_fusion=False,
    )
    # 校验失败时只会丢弃临时张量，物理 KV 页尚未写入。
    flags = status.item()
    if flags & 1:
        raise ValueError("Values and stored FP16 quantization parameters must be finite")
    if flags & 2:
        # PyTorch 与 Triton 的最小值归约可能保留不同的零符号。使用参考归约保留 offset 的原始位。
        # 零符号不影响量化码和 scale，只需重新生成元数据中的 offset。
        grouped = values.float().reshape(pages, heads, tokens, groups_per_token, group_size)
        offset = grouped.amin(-1).to(torch.float16).contiguous()
    return PackedValues(payload, scale, offset, tuple(values.shape), values.dtype, 2, group_size)


@triton.jit
def _store_key_fields(K, KS, KP, SOURCE, DONOR, page, page_index, head, byte_offsets, tile,
                      H: tl.constexpr, B: tl.constexpr, PAIRS: tl.constexpr,
                      OKS: tl.constexpr, OKM: tl.constexpr, OKP: tl.constexpr):
    input_head = page_index * H + head
    bytes_per_head: tl.constexpr = B * 64
    valid_bytes = byte_offsets < bytes_per_head
    payload = tl.load(K + input_head * bytes_per_head + byte_offsets, mask=valid_bytes, other=0)
    tl.store(page + head * bytes_per_head + byte_offsets, payload, mask=valid_bytes)
    # 每页每 head 只由第一个 tile 写元数据，角色编号与参考写页一致。
    if tile == 0:
        channels = tl.arange(0, 128)
        pairs = tl.arange(0, 16)
        pair_offsets = input_head * PAIRS + pairs
        source = tl.load(SOURCE + pair_offsets, mask=pairs < PAIRS, other=255).to(tl.int32)
        donor = tl.load(DONOR + pair_offsets, mask=pairs < PAIRS, other=255).to(tl.int32)
        source_role = tl.max(tl.where(channels[:, None] == source[None, :], donor[None, :], -1), axis=1)
        donor_role = tl.min(tl.where(channels[:, None] == donor[None, :], -2 - pairs[None, :], 0), axis=1)
        role = tl.where(donor_role < 0, donor_role, source_role)
        output_channels = head * 128 + channels
        tl.store((page + OKM).to(tl.pointer_type(tl.int16)) + output_channels, role)
        scales = tl.load(KS + input_head * 128 + channels)
        tl.store((page + OKS).to(tl.pointer_type(tl.float32)) + output_channels, scales)
        # 物理页始终保留 16 个均值槽，未用槽与参考写页一样写零。
        padding = tl.load(KP + pair_offsets, mask=pairs < PAIRS, other=0)
        tl.store((page + OKP).to(tl.pointer_type(tl.float32)) + head * 16 + pairs, padding)


@triton.jit
def _write_pages(K, KS, KP, SOURCE, DONOR, V, VS, VO, POOL, IDS,
                 H: tl.constexpr, B: tl.constexpr, PAGE_STRIDE: tl.constexpr, PAIRS: tl.constexpr,
                 V_GROUPS: tl.constexpr,
                 OKS: tl.constexpr, OKM: tl.constexpr, OKP: tl.constexpr,
                 OVP: tl.constexpr, OVS: tl.constexpr, OVO: tl.constexpr,
                 TILE: tl.constexpr = 2048):
    page_index, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    # IDS 由 vLLM 分配。两物理页之间可交错存放其他层，寻址使用实际 stride。
    physical = tl.load(IDS + page_index).to(tl.int64)
    page = POOL + physical * PAGE_STRIDE
    byte_offsets = tile * TILE + tl.arange(0, TILE)
    _store_key_fields(K, KS, KP, SOURCE, DONOR, page, page_index, head, byte_offsets,
                      tile, H, B, PAIRS, OKS, OKM, OKP)
    input_head = page_index * H + head
    payload = tl.load(V + input_head * B * 32 + byte_offsets, mask=byte_offsets < B * 32, other=0)
    tl.store(page + OVP + head * B * 32 + byte_offsets, payload, mask=byte_offsets < B * 32)
    if tile == 0:
        parameter = tl.arange(0, B * V_GROUPS)
        source_parameter = input_head * B * V_GROUPS + parameter
        page_parameter = head * B * V_GROUPS + parameter
        scales = tl.load(VS + source_parameter)
        value_offsets = tl.load(VO + source_parameter)
        tl.store((page + OVS).to(tl.pointer_type(tl.float16)) + page_parameter, scales)
        tl.store((page + OVO).to(tl.pointer_type(tl.float16)) + page_parameter, value_offsets)


@triton.jit
def _write_adaptive_keys(K8, KS8, KP8, SOURCE8, DONOR8, K16, KS16, KP16, SOURCE16, DONOR16,
                         USE_EIGHT, PAGES, H: tl.constexpr, B: tl.constexpr, PAGE_STRIDE: tl.constexpr,
                         OKS: tl.constexpr, OKM: tl.constexpr, OKP: tl.constexpr, TILE: tl.constexpr = 2048):
    page_index, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    page = PAGES + page_index.to(tl.int64) * PAGE_STRIDE
    byte_offsets = tile * TILE + tl.arange(0, TILE)
    # 同页的各个 head 可选不同的对数。每个 block 只加载选中的 K，直接写入待封页缓冲区。
    if tl.load(USE_EIGHT + page_index * H + head):
        _store_key_fields(K8, KS8, KP8, SOURCE8, DONOR8, page, page_index, head, byte_offsets,
                          tile, H, B, 8, OKS, OKM, OKP)
    else:
        _store_key_fields(K16, KS16, KP16, SOURCE16, DONOR16, page, page_index, head, byte_offsets,
                          tile, H, B, 16, OKS, OKM, OKP)


def write_adaptive_key_fields(eight, sixteen, use_eight, layout, pages):
    """Assemble the selected K fields into one contiguous staged page buffer."""
    if pages.ndim != 2 or pages.shape[0] < 1:
        raise ValueError("Expected nonempty [pages, page_bytes] staging storage")
    shape = (pages.shape[0], layout.heads, layout.block_size, layout.dim)
    if (not pages.is_cuda or pages.dtype != torch.uint8 or not pages.is_contiguous()
            or pages.shape != (shape[0], layout.page_bytes) or pages.storage_offset() % 4
            or eight.shape != shape or sixteen.shape != shape
            or eight.padding.shape[-1] != 8 or sixteen.padding.shape[-1] != 16
            or use_eight.shape != shape[:2] or use_eight.dtype != torch.bool
            or not (eight.payload.device == sixteen.payload.device == use_eight.device == pages.device)):
        raise ValueError("Expected aligned staging pages and matching CUDA K candidates")
    offsets = layout.offsets
    grid = (shape[0], layout.heads, triton.cdiv(layout.block_size * 64, 2048))
    _write_adaptive_keys[grid](
        eight.payload, eight.scales, eight.padding, eight.salient_channels, eight.donor_channels,
        sixteen.payload, sixteen.scales, sixteen.padding, sixteen.salient_channels, sixteen.donor_channels,
        use_eight.contiguous(), pages, layout.heads, layout.block_size, layout.page_bytes,
        offsets["key_scales"], offsets["key_map"], offsets["key_padding"], num_warps=4,
    )


def write_codec_pages(keys, values, layout, pool, page_ids):
    """Caller owns allocation and supplies unique, in-range GPU page IDs."""
    if (pool.dtype != torch.uint8 or pool.ndim != 2 or pool.shape[1] != layout.page_bytes
            or pool.stride(1) != 1 or pool.stride(0) < layout.page_bytes
            or pool.stride(0) % 4 or pool.storage_offset() % 4):
        raise ValueError('Expected aligned, contiguous bytes within each destination page')
    if page_ids.ndim != 1 or page_ids.numel() != keys.shape[0] or page_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError('One integer physical page ID is required per input page')
    if not (page_ids.device == pool.device == keys.payload.device == values.payload.device):
        raise ValueError('Codec tensors, page IDs and pool must share a CUDA device')
    if values.bits != 2 or values.group_size != layout.value_group_size or values.shape != keys.shape:
        raise ValueError("V2 codec parameters must match the destination page")
    offsets = layout.offsets
    grid = (page_ids.numel(), layout.heads, triton.cdiv(layout.block_size * 64, 2048))
    _write_pages[grid](
        keys.payload, keys.scales, keys.padding, keys.salient_channels, keys.donor_channels,
        values.payload, values.scales, values.offsets, pool, page_ids.contiguous(),
        layout.heads, layout.block_size, pool.stride(0), keys.salient_channels.shape[-1], layout.value_groups,
        offsets['key_scales'], offsets['key_map'], offsets['key_padding'],
        offsets['value_payload'], offsets['value_scales'], offsets['value_offsets'], num_warps=4,
    )
