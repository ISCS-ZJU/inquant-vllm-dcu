"""Pack V2 groups and write codec output directly to physical pages."""
import torch
import triton
import triton.language as tl

from inquant.value_codec import PackedValues


@triton.jit
def _quantize_v2(values, payload, scales, offsets, status, groups,
                 HEADS: tl.constexpr, TOKENS: tl.constexpr,
                 STRIDE_PAGE: tl.constexpr, STRIDE_HEAD: tl.constexpr,
                 STRIDE_TOKEN: tl.constexpr, STRIDE_CHANNEL: tl.constexpr,
                 GROUP_SIZE: tl.constexpr, GROUPS_PER_TILE: tl.constexpr):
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
    scale = tl.maximum((upper - lower) * (1.0 / 3.0), 0.00006103515625).to(tl.float16)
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

    finite = tl.min((tl.abs(data) <= 3.4028234663852886e38).to(tl.int32), axis=1) != 0
    valid = finite & (tl.abs(offset_fp32) <= 65504.0) & (scale_fp32 <= 65504.0)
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
        group_size, groups_per_tile, num_warps=4, enable_fp_fusion=False,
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
def _store_key_fields(K, KS, KP, SOURCE, DONOR, page, p, h, i, tile,
                      H: tl.constexpr, B: tl.constexpr, PAIRS: tl.constexpr,
                      OKS: tl.constexpr, OKM: tl.constexpr, OKP: tl.constexpr):
    k=tl.load(K+(p*H+h)*B*64+i,mask=i<B*64,other=0)
    tl.store(page+h*B*64+i,k,mask=i<B*64)
    # 每页每 head 只由第一个 tile 写元数据，角色编号与参考写页一致。
    if tile == 0:
        d=tl.arange(0,128)
        j=tl.arange(0,16)
        source=tl.load(SOURCE+(p*H+h)*PAIRS+j,mask=j<PAIRS,other=255).to(tl.int32)
        donor=tl.load(DONOR+(p*H+h)*PAIRS+j,mask=j<PAIRS,other=255).to(tl.int32)
        source_role=tl.max(tl.where(d[:,None]==source[None,:],donor[None,:],-1),axis=1)
        donor_role=tl.min(tl.where(d[:,None]==donor[None,:],-2-j[None,:],0),axis=1)
        role=tl.where(donor_role<0,donor_role,source_role)
        tl.store((page+OKM).to(tl.pointer_type(tl.int16))+h*128+d,role)
        scales=tl.load(KS+(p*H+h)*128+d)
        tl.store((page+OKS).to(tl.pointer_type(tl.float32))+h*128+d,scales)
        # 物理页始终保留 16 个均值槽，未用槽与参考写页一样写零。
        padding=tl.load(KP+(p*H+h)*PAIRS+j,mask=j<PAIRS,other=0)
        tl.store((page+OKP).to(tl.pointer_type(tl.float32))+h*16+j,padding)


@triton.jit
def _write_pages(K, KS, KP, SOURCE, DONOR, V, VS, VO, POOL, IDS,
                 H: tl.constexpr, B: tl.constexpr, PAGE_STRIDE: tl.constexpr, PAIRS: tl.constexpr,
                 V_GROUPS: tl.constexpr,
                 OKS: tl.constexpr, OKM: tl.constexpr, OKP: tl.constexpr,
                 OVP: tl.constexpr, OVS: tl.constexpr, OVO: tl.constexpr,
                 TILE: tl.constexpr = 2048):
    p,h,tile=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    # IDS 由 vLLM 分配。两物理页之间可交错存放其他层，寻址使用实际 stride。
    physical=tl.load(IDS+p).to(tl.int64)
    page=POOL+physical*PAGE_STRIDE
    i=tile*TILE+tl.arange(0,TILE)
    _store_key_fields(K, KS, KP, SOURCE, DONOR, page, p, h, i, tile, H, B, PAIRS, OKS, OKM, OKP)
    v=tl.load(V+(p*H+h)*B*32+i,mask=i<B*32,other=0)
    tl.store(page+OVP+h*B*32+i,v,mask=i<B*32)
    if tile == 0:
        parameter = tl.arange(0, B * V_GROUPS)
        source_parameter = (p * H + h) * B * V_GROUPS + parameter
        page_parameter = h * B * V_GROUPS + parameter
        vs = tl.load(VS + source_parameter)
        vo = tl.load(VO + source_parameter)
        tl.store((page + OVS).to(tl.pointer_type(tl.float16)) + page_parameter, vs)
        tl.store((page + OVO).to(tl.pointer_type(tl.float16)) + page_parameter, vo)


@triton.jit
def _write_adaptive_keys(K8, KS8, KP8, SOURCE8, DONOR8, K16, KS16, KP16, SOURCE16, DONOR16,
                         USE_EIGHT, PAGES, H: tl.constexpr, B: tl.constexpr, PAGE_STRIDE: tl.constexpr,
                         OKS: tl.constexpr, OKM: tl.constexpr, OKP: tl.constexpr, TILE: tl.constexpr = 2048):
    p, h, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    page = PAGES + p.to(tl.int64) * PAGE_STRIDE
    i = tile * TILE + tl.arange(0, TILE)
    # 同页的各个 head 可选不同的对数。每个 block 只加载选中的 K，直接写入待封页缓冲区。
    if tl.load(USE_EIGHT + p * H + h):
        _store_key_fields(K8, KS8, KP8, SOURCE8, DONOR8, page, p, h, i, tile, H, B, 8, OKS, OKM, OKP)
    else:
        _store_key_fields(K16, KS16, KP16, SOURCE16, DONOR16, page, p, h, i, tile, H, B, 16, OKS, OKM, OKP)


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
    if page_ids.ndim!=1 or page_ids.numel()!=keys.shape[0] or page_ids.dtype not in (torch.int32,torch.int64):
        raise ValueError('One integer physical page ID is required per input page')
    if page_ids.device!=pool.device or keys.payload.device!=pool.device or values.payload.device!=pool.device:
        raise ValueError('Codec tensors, page IDs and pool must share a CUDA device')
    if values.bits != 2 or values.group_size != layout.value_group_size or values.shape != keys.shape:
        raise ValueError("V2 codec parameters must match the destination page")
    offsets=layout.offsets
    _write_pages[(page_ids.numel(),layout.heads,triton.cdiv(layout.block_size*64,2048))](
        keys.payload,keys.scales,keys.padding,keys.salient_channels,keys.donor_channels,
        values.payload,values.scales,values.offsets,pool,page_ids.contiguous(),
        layout.heads,layout.block_size,pool.stride(0),keys.salient_channels.shape[-1],layout.value_groups,
        offsets['key_scales'],offsets['key_map'],offsets['key_padding'],
        offsets['value_payload'],offsets['value_scales'],offsets['value_offsets'],num_warps=4)
