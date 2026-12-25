"""Device-resident reference codec for InQuant's packed KV layout.

Each channel owns a 4-bit slot; salient channels borrow a donor slot to store
an 8-bit code. Explicit source and donor indices describe the layout, and
overwritten donor values are reconstructed from sampled channel means.

Saliency is computed independently per batch item and head using sampled tokens.
The ``neighbors`` policy searches outside each contiguous salient run;
``min_error`` first selects donors by reconstruction error. Per-channel FP32
scales use the full temporal-block maxima.

Callers must bound the temporal block size. Persistent tensors remain on the
input device; Python loops and validation may synchronize CUDA. Storage counts
include payload, scales, indices, and padding, but exclude temporary workspace.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class CodecConfig:
    # Sample every eighth token and select 16 salient channels in a 128-wide head.
    # V2 page packing selects min_error explicitly. The general codec defaults to neighbors.
    sample_stride: int = 8
    salient_fraction: float = 0.125
    donor_policy: str = "neighbors"
    donor_backend: str = "torch"

    def __post_init__(self) -> None:
        if self.donor_backend not in ("torch", "triton", "auto"):
            raise ValueError("donor_backend must be torch, triton or auto")
        if isinstance(self.sample_stride, bool) or not isinstance(self.sample_stride, int):
            raise ValueError("sample_stride must be a positive integer")
        if self.sample_stride < 1:
            raise ValueError("sample_stride must be a positive integer")
        if not math.isfinite(self.salient_fraction) or not 0 <= self.salient_fraction <= 0.5:
            raise ValueError("salient_fraction must be finite and in [0, 0.5]")
        if self.donor_policy not in ("neighbors", "min_error"):
            raise ValueError("donor_policy must be neighbors or min_error")


@dataclass(frozen=True)
class PackedTensor:
    """Persistent packed values and a descriptor shared by every token in a block.

    ``salient_channels[..., i]`` borrows ``donor_channels[..., i]``. The
    disjoint indices determine channel roles independently of payload values.
    """

    payload: torch.Tensor
    scales: torch.Tensor
    salient_channels: torch.Tensor
    donor_channels: torch.Tensor
    padding: torch.Tensor
    shape: tuple[int, int, int, int]
    original_dtype: torch.dtype

    @property
    def tensors(self) -> dict[str, torch.Tensor]:
        return {
            "payload": self.payload,
            "scales": self.scales,
            "salient_channels": self.salient_channels,
            "donor_channels": self.donor_channels,
            "padding": self.padding,
        }

    @property
    def payload_nbytes(self) -> int:
        return self.payload.untyped_storage().nbytes()

    @property
    def nbytes(self) -> int:
        # quantize() creates independently owned, compact contiguous tensors.
        return sum(t.untyped_storage().nbytes() for t in self.tensors.values())

    @property
    def metadata_nbytes(self) -> int:
        return self.nbytes - self.payload_nbytes

    def storage_stats(self) -> dict[str, int | float]:
        source_nbytes = math.prod(self.shape) * self.original_dtype.itemsize
        return {
            "payload_nbytes": self.payload_nbytes,
            "scale_nbytes": self.scales.untyped_storage().nbytes(),
            "descriptor_nbytes": self.salient_channels.untyped_storage().nbytes()
            + self.donor_channels.untyped_storage().nbytes(),
            "padding_nbytes": self.padding.untyped_storage().nbytes(),
            "metadata_nbytes": self.metadata_nbytes,
            "nbytes": self.nbytes,
            "source_nbytes": source_nbytes,
            "compression_ratio": source_nbytes / self.nbytes,
        }

    @torch.no_grad()
    def dequantize(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Recover a dense tensor, including sampled-mean donor approximation."""
        dtype = self.original_dtype if dtype is None else dtype
        if not dtype.is_floating_point:
            raise ValueError("dequantize dtype must be floating point")
        # Each byte stores the even channel in the low nibble and the odd channel in the high nibble.
        # A salient channel's own slot holds the high nibble of its 8-bit code.
        slots = torch.stack((self.payload & 15, self.payload >> 4), dim=-1)
        slots = slots.flatten(-2)
        decoded = (slots.to(torch.float32) - 8) * self.scales.unsqueeze(-2)
        if self.salient_channels.shape[-1]:
            sources = self.salient_channels.to(torch.int64)
            donors = self.donor_channels.to(torch.int64)
            source_tokens = sources.unsqueeze(-2).expand(-1, -1, self.shape[-2], -1)
            donor_tokens = donors.unsqueeze(-2).expand_as(source_tokens)
            high = slots.gather(-1, source_tokens)
            low = slots.gather(-1, donor_tokens)
            codes = ((high << 4) | low).to(torch.float32) - 128
            source_scales = self.scales.gather(-1, sources).unsqueeze(-2)
            decoded.scatter_(-1, source_tokens, codes * source_scales)
            decoded.scatter_(-1, donor_tokens, self.padding.unsqueeze(-2).expand_as(codes))
        return decoded.to(dtype=dtype)


def _reuse_map(saliency: torch.Tensor, count: int, donor_error: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose disjoint sources/donors using only tensors on saliency.device."""
    *prefix, channels = saliency.shape
    positions = torch.arange(channels, device=saliency.device)
    # Stable sort fixes channel order on zero pages and ties so the PyTorch and Triton bytes can be compared.
    sources = torch.argsort(saliency, dim=-1, descending=True, stable=True)[..., :count]
    sources = sources.sort(dim=-1).values
    selected = torch.zeros_like(saliency, dtype=torch.bool)
    selected.scatter_(-1, sources, True)
    available = ~selected
    if donor_error is not None:
        # Restrict donors to unselected channels with the lowest sampled-mean reconstruction error.
        pool = torch.argsort(donor_error.masked_fill(selected, float("inf")), dim=-1, stable=True)[..., :count]
        available = torch.zeros_like(selected)
        available.scatter_(-1, pool, True)
    donors = torch.empty((*prefix, count), dtype=torch.int64, device=saliency.device)

    for i in range(count):
        source = sources[..., i, None]
        distance = (positions - source).abs()
        immediate = available & (distance == 1)

        # Search outward from both ends of a contiguous salient run when adjacent slots are unavailable.
        left = torch.where((positions < source) & ~selected, positions, -1).amax(-1) + 1
        right = torch.where((positions > source) & ~selected, positions, channels).amin(-1) - 1
        boundary_distance = torch.minimum(
            (positions - left.unsqueeze(-1)).abs(),
            (positions - right.unsqueeze(-1)).abs(),
        )
        nearest = boundary_distance.masked_fill(~available, channels + 1).amin(-1, keepdim=True)
        fallback = available & (boundary_distance == nearest)
        candidates = torch.where(immediate.any(-1, keepdim=True), immediate, fallback)
        donor = saliency.masked_fill(~candidates, float("inf")).argmin(-1)
        donors[..., i] = donor
        # Remove each borrowed slot immediately to keep the mapping one-to-one.
        available.scatter_(-1, donor.unsqueeze(-1), False)

    return sources, donors


def check_channel_range(x: torch.Tensor, tokens_per_block: int) -> None:
    """Reject data that may overflow FP32 channel statistics before choosing donors."""
    # If |x| <= M, the sum of squared deviations is bounded by 4 * tokens * M**2.
    # Leave headroom for rounding. Infinite donor errors would tie the +inf mask
    # of selected channels, allowing a source to be selected as its own donor.
    limit = math.sqrt(torch.finfo(torch.float32).max / (8 * tokens_per_block))
    if not bool(x.abs().amax() <= limit):
        raise ValueError("Keys must contain finite values in range for float32 channel statistics")


def _checked_float32(x: torch.Tensor, *, finite_checked: bool = False) -> torch.Tensor:
    if x.ndim != 4 or any(size < 1 for size in x.shape):
        raise ValueError("x must have nonempty [batch, heads, tokens, channels] dimensions")
    if not x.is_floating_point():
        raise ValueError("x must have a floating-point dtype")
    if x.shape[-1] % 2:
        raise ValueError("head dimension must be even for two nibbles per byte")
    x32 = x.to(torch.float32)
    if not finite_checked:
        check_channel_range(x32, x32.shape[-2])
    return x32


def _channel_statistics(x32: torch.Tensor, config: CodecConfig):
    samples = x32[..., ::config.sample_stride, :]
    # Mean(abs) avoids overflow in the full-token L1 sum. The omitted scalar
    # factor is shared by all channels and cannot alter their ranking.
    saliency = samples.abs().mean(dim=-2)
    sampled_mean = samples.mean(dim=-2)
    donor_error = None
    if config.donor_policy == "min_error":
        # Full-page mean squared error against the sampled mean equals variance plus squared mean bias.
        variance, full_mean = torch.var_mean(x32, dim=-2, correction=0)
        donor_error = variance + (full_mean - sampled_mean).square()
    return saliency, sampled_mean, donor_error, x32.abs().amax(dim=-2)


def _four_bit_slots(x32, scales):
    return (torch.round(x32 / scales.unsqueeze(-2)).clamp(-7, 7) + 8).to(torch.uint8)


def _pack_from_statistics(x32, original_dtype, config, statistics, base_slots=None):
    batch, heads, tokens, channels = x32.shape
    count = math.floor(channels * config.salient_fraction)
    saliency, sampled_mean, donor_error, maximum = statistics
    use_triton = config.donor_backend == "triton" or (
        config.donor_backend == "auto" and x32.device.type == "cuda" and channels == 128)
    if use_triton:
        from .triton_selection import reuse_map
        sources, donors = reuse_map(saliency, count, donor_error)
    else:
        sources, donors = _reuse_map(saliency, count, donor_error)
    selected = torch.zeros_like(saliency, dtype=torch.bool)
    selected.scatter_(-1, sources, True)
    denominator = torch.where(selected, 127.0, 7.0)
    scales = (maximum / denominator).clamp_min(torch.finfo(torch.float32).tiny)

    slots = _four_bit_slots(x32, scales) if base_slots is None else base_slots.clone()
    if count:
        source_tokens = sources.unsqueeze(-2).expand(batch, heads, tokens, count)
        donor_tokens = donors.unsqueeze(-2).expand_as(source_tokens)
        values = x32.gather(-1, source_tokens)
        source_scales = scales.gather(-1, sources).unsqueeze(-2)
        codes = (torch.round(values / source_scales).clamp(-127, 127) + 128).to(torch.uint8)
        # Keep one 4-bit slot per channel. Write the high nibble in its own slot and the low nibble in the donor slot.
        slots.scatter_(-1, source_tokens, codes >> 4)
        slots.scatter_(-1, donor_tokens, codes & 15)
    payload = (slots[..., 0::2] | (slots[..., 1::2] << 4)).contiguous()
    padding = sampled_mean.gather(-1, donors).contiguous()
    descriptor_dtype = torch.uint8 if channels <= 256 else torch.int32
    return PackedTensor(
        payload=payload,
        scales=scales.contiguous(),
        salient_channels=sources.to(descriptor_dtype).contiguous(),
        donor_channels=donors.to(descriptor_dtype).contiguous(),
        padding=padding,
        shape=tuple(x32.shape),
        original_dtype=original_dtype,
    )


@torch.no_grad()
def quantize(x: torch.Tensor, config: CodecConfig = CodecConfig(),
             *, _finite_checked: bool = False) -> PackedTensor:
    """Pack one ``[batch, heads, tokens, even_head_dim]`` temporal KV block.

    ``floor(head_dim * salient_fraction)`` channels receive 8-bit precision;
    the same number of low-saliency channels are replaced by sampled means.
    Keys and values must be passed independently. Empty inputs, odd channel
    dimensions and values outside the safe FP32 statistics range are rejected.
    """
    x32 = _checked_float32(x, finite_checked=_finite_checked)
    return _pack_from_statistics(x32, x.dtype, config, _channel_statistics(x32, config))


@torch.no_grad()
def quantize_borrow_candidates(x: torch.Tensor, *, donor_backend="torch", _finite_checked=False):
    """Encode the existing 8- and 16-pair min_error candidates for a 128-D page."""
    eight = CodecConfig(salient_fraction=8 / 128, donor_policy="min_error", donor_backend=donor_backend)
    sixteen = CodecConfig(salient_fraction=16 / 128, donor_policy="min_error", donor_backend=donor_backend)
    x32 = _checked_float32(x, finite_checked=_finite_checked)
    if x32.shape[-1] != 128:
        raise ValueError("Adaptive borrow candidates require 128 key channels per head")
    # Both candidates share FP32 inputs, sampled statistics, magnitudes and ordinary 4-bit codes.
    # Select each set of borrowed slots independently.
    statistics = _channel_statistics(x32, eight)
    maximum = statistics[-1]
    denominator = torch.full(maximum.shape, 7.0, device=x32.device)
    scales = (maximum / denominator).clamp_min(torch.finfo(torch.float32).tiny)
    slots = _four_bit_slots(x32, scales)
    return (_pack_from_statistics(x32, x.dtype, eight, statistics, slots),
            _pack_from_statistics(x32, x.dtype, sixteen, statistics, slots), x32)
