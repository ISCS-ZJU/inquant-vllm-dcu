"""Triton decode primitives and workspace shared by the DCU paged backend."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

@triton.jit
def _decode_tile(PAYLOAD, SCALES, PADDING, MAP, token, channel,
                 valid_token, kv_head, H: tl.constexpr, T: tl.constexpr,
                 D: tl.constexpr, M: tl.constexpr):
    role = tl.load(MAP + kv_head * D + channel).to(tl.int32)
    packed_offset = kv_head * T * (D // 2) + token[:, None] * (D // 2)
    byte = tl.load(PAYLOAD + packed_offset + channel[None, :] // 2,
                   mask=valid_token[:, None], other=0).to(tl.int32)
    slot = (byte >> ((channel[None, :] % 2) * 4)) & 15
    partner = tl.maximum(role, 0)
    partner_byte = tl.load(PAYLOAD + packed_offset + partner[None, :] // 2,
                           mask=valid_token[:, None] & (role[None, :] >= 0), other=0).to(tl.int32)
    partner_slot = (partner_byte >> ((partner[None, :] % 2) * 4)) & 15
    integer = tl.where(role[None, :] >= 0, ((slot << 4) | partner_slot) - 128, slot - 8)
    scale = tl.load(SCALES + kv_head * D + channel)
    padding_index = tl.maximum(-role - 2, 0)
    padding = tl.load(PADDING + kv_head * M + padding_index, mask=role <= -2, other=0)
    return tl.where(role[None, :] <= -2, padding[None, :], integer.to(tl.float32) * scale[None, :])


@triton.jit
def _decode_value_tile(PAYLOAD, SCALES, OFFSETS, token, channel, valid_token, kv_head,
                       T: tl.constexpr, D: tl.constexpr, BITS: tl.constexpr, GROUP: tl.constexpr):
    per_byte: tl.constexpr = 8 // BITS
    packed_offset = (kv_head * T + token[:, None]) * (D // per_byte)
    byte = tl.load(PAYLOAD + packed_offset + channel[None, :] // per_byte,
                   mask=valid_token[:, None], other=0).to(tl.int32)
    code = (byte >> ((channel[None, :] % per_byte) * BITS)) & ((1 << BITS) - 1)
    parameter = (kv_head * T + token[:, None]) * (D // GROUP) + channel[None, :] // GROUP
    scale = tl.load(SCALES + parameter, mask=valid_token[:, None], other=0).to(tl.float32)
    offset = tl.load(OFFSETS + parameter, mask=valid_token[:, None], other=0).to(tl.float32)
    return code.to(tl.float32) * scale + offset


@triton.jit
def _reduce_partials(PARTIAL, OUTPUT, PARTITIONS: tl.constexpr, D: tl.constexpr,
                     BLOCK_PARTITIONS: tl.constexpr, OUTPUT_TILE: tl.constexpr):
    head = tl.program_id(0)
    channel = tl.program_id(1) * OUTPUT_TILE + tl.arange(0, OUTPUT_TILE)
    partition = tl.arange(0, BLOCK_PARTITIONS)
    pointer = PARTIAL + (head * PARTITIONS + partition) * (D + 2)
    # 归约将分区数补齐到二的幂。例如 511 个有效分区时，补齐槽对 softmax 权重贡献为零。
    m = tl.load(pointer + D, mask=partition < PARTITIONS, other=float("-inf"))
    # An empty partition can carry NaNs in its accumulator and normalizer.
    # Ignore both fields. An entirely empty head returns a zero vector.
    live = m != float("-inf")
    maximum = tl.max(m, axis=0)
    empty = maximum == float("-inf")
    normalizer = tl.load(pointer + D + 1, mask=live, other=0.0)
    weights = tl.exp(m - tl.where(empty, 0.0, maximum))
    values = tl.load(pointer[:, None] + channel[None, :],
                     mask=live[:, None] & (channel[None, :] < D), other=0.0)
    denominator = tl.sum(normalizer * weights, axis=0)
    result = tl.sum(values * weights[:, None], axis=0) / tl.where(empty, 1.0, denominator)
    tl.store(OUTPUT + head * D + channel, result, mask=channel < D)


class SharedDecodeWorkspace:
    """One scratch allocation per request, usable only on one CUDA stream.

    Layers consume the scratch in stream order and never retain its views.
    The cache owns/counts this allocation once; layer states exclude it.
    """

    def __init__(self):
        self.tensor = None
        self._stream_identity = None

    @property
    def nbytes(self):
        return 0 if self.tensor is None else self.tensor.untyped_storage().nbytes()

    def acquire(self, shape, device):
        stream = torch.cuda.current_stream(device)
        identity = (stream.device, stream.cuda_stream)
        if self._stream_identity is not None and identity != self._stream_identity:
            raise RuntimeError("Shared decode workspace requires one CUDA stream per cache")
        self._stream_identity = identity
        required = math.prod(shape)
        if self.tensor is None or self.tensor.numel() < required:
            self.tensor = torch.empty(required, dtype=torch.float32, device=device)
        return self.tensor[:required].view(shape)
