"""Pack K codes and compute BF16 reconstruction residuals in one Triton kernel."""
import torch
import triton
import triton.language as tl

from inquant.codec import CodecConfig, PackedTensor, _channel_statistics, _checked_float32
from inquant.triton_selection import reuse_map


@triton.jit
def _pack_key_candidate(X, SCALE4, SCALE8, S, D, MEAN, PACKED, SCALE, ERROR,
                        STRIDE_PAGE: tl.constexpr, STRIDE_HEAD: tl.constexpr, STRIDE_TOKEN: tl.constexpr,
                        STRIDE_CHANNEL: tl.constexpr, HEADS: tl.constexpr, TOKENS: tl.constexpr,
                        PAIRS: tl.constexpr):
    head, tile = tl.program_id(0), tl.program_id(1)
    channel = tl.arange(0, 128)
    pair = tl.arange(0, PAIRS)
    source = tl.load(S + head * PAIRS + pair).to(tl.int32)
    donor = tl.load(D + head * PAIRS + pair).to(tl.int32)
    is_source = tl.sum((channel[:, None] == source[None, :]).to(tl.int32), 1) != 0
    donor_pair = tl.max(tl.where(channel[:, None] == donor[None, :], pair[None, :], -1), axis=1)
    is_donor = donor_pair >= 0
    donor_source = tl.load(S + head * PAIRS + tl.maximum(donor_pair, 0), is_donor, other=0).to(tl.int32)
    scale4 = tl.load(SCALE4 + head * 128 + channel)
    scale8 = tl.load(SCALE8 + head * 128 + channel)
    donor_scale = tl.load(SCALE8 + head * 128 + donor_source, is_donor, other=1.0)

    token = tile * 16 + tl.arange(0, 16)
    valid = token[:, None] < TOKENS
    start = (head // HEADS).to(tl.int64) * STRIDE_PAGE + (head % HEADS) * STRIDE_HEAD + token * STRIDE_TOKEN
    value = tl.load(X + start[:, None] + channel[None, :] * STRIDE_CHANNEL, valid, other=0)
    borrowed = tl.load(X + start[:, None] + donor_source[None, :] * STRIDE_CHANNEL,
                       valid & is_donor[None, :], other=0)
    base = tl.where(is_donor[None, :], borrowed, value)
    wide = is_source | is_donor
    own_scale = tl.where(is_source, scale8, scale4)
    ratio = tl.div_rn(base, tl.where(is_donor, donor_scale, own_scale)[None, :])
    limit = tl.where(wide, 127.0, 7.0)
    clipped = tl.minimum(tl.maximum(ratio, -limit[None, :]), limit[None, :])
    floor = tl.floor(clipped)
    lower = floor.to(tl.int32)
    fraction = clipped - floor
    code = lower + ((fraction > 0.5) | ((fraction == 0.5) & ((lower & 1) != 0))).to(tl.int32)
    shifted = code + tl.where(wide, 128, 8)[None, :]
    nibble = tl.where(is_source[None, :], shifted >> 4,
                      tl.where(is_donor[None, :], shifted & 15, shifted))
    halves = tl.reshape(nibble, (16, 64, 2)) << (4 * tl.arange(0, 2)[None, None, :])
    byte = tl.sum(halves, axis=2).to(tl.uint8)
    row = head * TOKENS + token
    tl.store(PACKED + row[:, None] * 64 + tl.arange(0, 64)[None, :], byte, valid)
    if tile == 0:
        tl.store(SCALE + head * 128 + channel, own_scale)

    average = tl.load(MEAN + head * 128 + channel)
    restored = tl.where(is_donor[None, :], average[None, :], code.to(tl.float32) * own_scale[None, :])
    difference = restored.to(tl.bfloat16).to(tl.float32) - value
    tl.store(ERROR + row[:, None] * 128 + channel[None, :], difference * difference, valid)


def _candidate(keys, original_dtype, statistics, scales4, scales8, pairs):
    pages, heads, tokens, dim = keys.shape
    saliency, mean, donor_error, _ = statistics
    source, donor = reuse_map(saliency, pairs, donor_error)
    source = source.to(torch.uint8).contiguous()
    padding = mean.gather(-1, donor).contiguous()
    donor = donor.to(torch.uint8).contiguous()
    payload = torch.empty((pages, heads, tokens, dim // 2), dtype=torch.uint8, device=keys.device)
    scales = torch.empty_like(scales4)
    residual_squared = torch.empty(keys.shape, dtype=torch.float32, device=keys.device)
    _pack_key_candidate[(pages * heads, triton.cdiv(tokens, 16))](
        keys, scales4, scales8, source, donor, mean.contiguous(), payload, scales, residual_squared,
        *keys.stride(), heads, tokens, pairs, num_warps=4, enable_fp_fusion=False,
    )
    packed = PackedTensor(payload, scales, source, donor, padding, tuple(keys.shape), original_dtype)
    return packed, residual_squared.mean(dim=(-2, -1))


def encode_adaptive(keys, *, finite_checked=False):
    """Use the reference statistics and donor mapping for both K candidates."""
    if keys.dtype != torch.bfloat16 or not keys.is_cuda or keys.shape[-1] != 128:
        raise ValueError("Expected 128-channel BF16 keys on the device")
    x32 = _checked_float32(keys, finite_checked=finite_checked)
    config = CodecConfig(salient_fraction=8 / 128, donor_policy="min_error", donor_backend="triton")
    statistics = _channel_statistics(x32, config)
    maximum = statistics[-1]
    tiny = torch.finfo(torch.float32).tiny
    scales4 = (maximum / torch.full_like(maximum, 7.0)).clamp_min(tiny).contiguous()
    scales8 = (maximum / torch.full_like(maximum, 127.0)).clamp_min(tiny).contiguous()
    eight, mse8 = _candidate(x32, keys.dtype, statistics, scales4, scales8, 8)
    sixteen, mse16 = _candidate(x32, keys.dtype, statistics, scales4, scales8, 16)
    return eight, sixteen, torch.stack((mse8, mse16), dim=-1)
