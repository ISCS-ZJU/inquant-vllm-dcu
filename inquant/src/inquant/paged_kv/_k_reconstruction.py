"""Reconstruct a packed key candidate for page-wise error comparison."""
import torch
import triton
import triton.language as tl

@triton.jit
def reconstruct(PAYLOAD, SCALE, SOURCE, DONOR, PAD, OUT, TOKENS: tl.constexpr, PAIRS: tl.constexpr):
    head, tile = tl.program_id(0), tl.program_id(1)
    channels = tl.arange(0, 128)
    pairs = tl.arange(0, PAIRS)
    sources = tl.load(SOURCE + head * PAIRS + pairs).to(tl.int32)
    donors = tl.load(DONOR + head * PAIRS + pairs).to(tl.int32)
    source_partner = tl.max(tl.where(channels[:, None] == sources[None, :], donors[None, :], -1), axis=1)
    donor_slot = tl.max(tl.where(channels[:, None] == donors[None, :], pairs[None, :], -1), axis=1)

    tokens = tile * 16 + tl.arange(0, 16)
    base = (head * TOKENS + tokens) * 64
    current = tl.load(PAYLOAD + base[:, None] + channels[None, :] // 2, tokens[:, None] < TOKENS, other=0)
    current = ((current >> (4 * (channels[None, :] % 2))) & 15).to(tl.int32)
    partner = tl.maximum(source_partner, 0)
    borrowed = tl.load(PAYLOAD + base[:, None] + partner[None, :] // 2,
                       (tokens[:, None] < TOKENS) & (source_partner[None, :] >= 0), other=0)
    borrowed = ((borrowed >> (4 * (partner[None, :] % 2))) & 15).to(tl.int32)

    codes = tl.where(source_partner[None, :] >= 0, current * 16 + borrowed - 128, current - 8)
    scale = tl.load(SCALE + head * 128 + channels)
    padding = tl.load(PAD + head * PAIRS + tl.maximum(donor_slot, 0), donor_slot >= 0, other=0)
    values = tl.where(donor_slot[None, :] >= 0, padding[None, :], codes.to(tl.float32) * scale[None, :])
    index = (head * TOKENS + tokens[:, None]) * 128 + channels[None, :]
    tl.store(OUT + index, values.to(tl.bfloat16), tokens[:, None] < TOKENS)

def reconstruct_keys(packed):
    pages, heads, tokens, dim = packed.shape
    if dim != 128 or packed.padding.shape[-1] not in (8, 16):
        raise ValueError("Expected 128 channels with 8 or 16 donor slots")
    result = torch.empty(packed.shape, dtype=torch.bfloat16, device=packed.payload.device)
    reconstruct[(pages * heads, triton.cdiv(tokens, 16))](
        packed.payload, packed.scales, packed.salient_channels, packed.donor_channels, packed.padding,
        result, tokens, packed.padding.shape[-1], num_warps=4,
    )
    return result

