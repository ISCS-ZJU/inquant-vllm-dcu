"""Versioned byte layout. Every packed page owns all its decoding metadata."""
from dataclasses import dataclass
from os import getenv
import os
import torch
from inquant.codec import CodecConfig, quantize, quantize_borrow_candidates
from inquant.value_codec import quantize_values


_TRIAL_RECONSTRUCTION = os.getenv("INQUANT_V2_TRITON_K_RECONSTRUCTION") == "1"


@dataclass(frozen=True)
class PageLayout:
    block_size: int
    heads: int
    dim: int = 128
    value_group_size: int = 64

    def __post_init__(self):
        if self.block_size not in (64, 128, 256) or self.dim != 128 or self.heads < 1:
            raise ValueError("Expected block_size 64/128/256, head_dim 128, positive KV heads")
        if type(self.value_group_size) is not int or self.value_group_size not in (32, 64):
            raise ValueError("Expected a V2 group size of 32 or 64")

    @property
    def value_groups(self):
        return self.dim // self.value_group_size

    @property
    def fields(self):
        # 该顺序定义参考解包和 Triton 共用的页格式。每页随 payload 持有自己的解码元数据。
        b, h, d = self.block_size, self.heads, self.dim
        return (
            ("key_payload", torch.uint8, (h, b, d // 2)),
            ("key_scales", torch.float32, (h, d)),
            ("key_map", torch.int16, (h, d)),
            ("key_padding", torch.float32, (h, d // 8)),
            ("value_payload", torch.uint8, (h, b, d // 4)),
            ("value_scales", torch.float16, (h, b, self.value_groups)),
            ("value_offsets", torch.float16, (h, b, self.value_groups)),
        )

    @property
    def offsets(self):
        import math
        offset, result = 0, {}
        for name, dtype, shape in self.fields:
            result[name] = offset
            offset += math.prod(shape) * dtype.itemsize
        return result

    @property
    def page_bytes(self):
        # V 组宽只改变每 token 的 FP16 scale 与 offset 数量，每组占 4 B。
        # K/V payload 共 96 B/token/head，K 的 scale、角色表和 donor 均值共 832 B/page/head。
        return self.heads * ((96 + 4 * self.value_groups) * self.block_size + 832)

    def views(self, pages):
        import math
        if pages.dtype != torch.uint8 or pages.ndim != 2 or pages.shape[1] != self.page_bytes:
            raise ValueError("Expected [pages, page_bytes] uint8 storage")
        out = {}
        for name, dtype, shape in self.fields:
            offset = self.offsets[name]
            size = math.prod(shape) * dtype.itemsize
            out[name] = pages[:, offset:offset + size].view(dtype).view(-1, *shape)
        return out


def _page_key_config(uniform, donor_backend, donor_policy, borrow_pairs):
    if borrow_pairs not in (8, 16):
        raise ValueError("A mixed K4 page supports 8 or 16 borrow pairs per head")
    return CodecConfig(salient_fraction=0.0 if uniform else borrow_pairs / 128,
                       donor_policy="neighbors" if uniform else donor_policy,
                       donor_backend="torch" if uniform else donor_backend)


def _check_page_shapes(keys, values, layout):
    if keys.shape != values.shape or tuple(keys.shape[1:]) != (layout.heads, layout.block_size, 128):
        raise ValueError("Invalid full-page K/V shape")


def _write_reference_key(fields, k):
    fields["key_payload"].copy_(k.payload)
    fields["key_scales"].copy_(k.scales)
    role = fields["key_map"]
    # -1 表示普通 K 槽，非负值是显著通道的 donor 槽编号，-2-j 表示第 j 个 donor 均值。
    role.fill_(-1)
    borrow_pairs = k.padding.shape[-1]
    padding = fields["key_padding"]
    # 8 对候选沿用 16 对的页规格。每次封页清零未用条目，页复用时也保持确定字节。
    if borrow_pairs < padding.shape[-1]:
        padding[..., borrow_pairs:].zero_()
    if borrow_pairs:
        padding[..., :borrow_pairs].copy_(k.padding)
        role.scatter_(-1, k.salient_channels.long(), k.donor_channels.to(torch.int16))
        donor_roles = -2 - torch.arange(borrow_pairs, dtype=torch.int16, device=role.device)
        role.scatter_(-1, k.donor_channels.long(), donor_roles.expand_as(k.donor_channels))


def _write_reference_value(fields, v):
    fields["value_payload"].copy_(v.payload)
    fields["value_scales"].copy_(v.scales)
    fields["value_offsets"].copy_(v.offsets)


@torch.no_grad()
def pack_pages(keys, values, layout, *, uniform=False, donor_backend="torch",
               donor_policy="min_error", borrow_pairs=16):
    """Reference sealing path, batched over full temporal pages [P,H,B,D].

    Only freshly sealed pages are quantized. Existing packed history is never
    dequantized/requantized. Temporary PyTorch quantization allocations are not
    part of persistent cache; worker CUDA peak counters include their peak.
    """
    _check_page_shapes(keys, values, layout)
    # 均匀对照只关闭 K 借槽。V、固定页宽及预留元数据保持同一预算。
    k = quantize(keys, _page_key_config(uniform, donor_backend, donor_policy, borrow_pairs))
    v = quantize_values(values, bits=2, group_size=layout.value_group_size)
    result = torch.empty((keys.shape[0], layout.page_bytes), dtype=torch.uint8, device=keys.device)
    fields = layout.views(result)
    _write_reference_key(fields, k)
    _write_reference_value(fields, v)
    return result


def _key_reconstruction_mse(keys_fp32, packed_key):
    # 先按参考解包的 BF16 精度还原，再用 FP32 比较整页每个 head 的误差。
    if _TRIAL_RECONSTRUCTION:
        from ._trial_k_reconstruction import candidate
        residual = candidate(packed_key).float()
    else:
        residual = packed_key.dequantize(torch.bfloat16).float()
    return residual.sub_(keys_fp32).square_().mean(dim=(-2, -1))


_TRIAL_FUSED_KEY_CODEC = getenv("INQUANT_V2_TRIAL_FUSED_KEY_CODEC") == "1"


@torch.no_grad()
def pack_adaptive_pages(keys, values, layout, *, donor_backend="torch", value_backend="torch", share_key_work=False,
                        key_writer="torch", _finite_keys_checked=False):
    """Seal reference pages and return the per-head decision and two FP32 MSEs."""
    _check_page_shapes(keys, values, layout)
    if keys.dtype != torch.bfloat16:
        raise ValueError("Adaptive borrow pairs require BF16 keys")
    if value_backend not in ("torch", "triton"):
        raise ValueError("Value backend must be torch or triton")
    if key_writer not in ("torch", "triton"):
        raise ValueError("Adaptive K writer must be torch or triton")
    with torch.profiler.record_function("inquant::adaptive_k_decision"):
        # 上层可一次检查预填充的全部 BF16 K。量化误差和 V 仍由各批检查。
        if _TRIAL_FUSED_KEY_CODEC and share_key_work and donor_backend == "triton":
            from ._trial_fused_key_codec import encode_adaptive
            eight, sixteen, mse = encode_adaptive(keys, finite_checked=_finite_keys_checked)
        else:
            if share_key_work:
                eight, sixteen, keys_fp32 = quantize_borrow_candidates(
                    keys, donor_backend=donor_backend, _finite_checked=_finite_keys_checked)
            else:
                eight = quantize(keys, _page_key_config(False, donor_backend, "min_error", 8),
                                 _finite_checked=_finite_keys_checked)
                sixteen = quantize(keys, _page_key_config(False, donor_backend, "min_error", 16),
                                   _finite_checked=_finite_keys_checked)
                keys_fp32 = keys.float()
            mse = torch.stack((_key_reconstruction_mse(keys_fp32, eight),
                               _key_reconstruction_mse(keys_fp32, sixteen)), dim=-1)
        if not bool(torch.isfinite(mse).all()):
            raise ValueError("Adaptive K reconstruction MSE must be finite")
        # 页与 head 各自选择。相等时沿用 16 对，同页可以有不同对数。
        use_eight = mse[..., 0] < mse[..., 1]
    result = torch.empty((keys.shape[0], layout.page_bytes), dtype=torch.uint8, device=keys.device)
    fields = layout.views(result)
    # 先由相同的 MSE 决定每个 head。Triton 将选中的 K 字段直接组装到原待封页缓冲区。
    if key_writer == "triton":
        from .packing import write_adaptive_key_fields
        write_adaptive_key_fields(eight, sixteen, use_eight, layout, result)
    else:
        _write_reference_key(fields, sixteen)
        eight_fields = {name: torch.empty_like(field) for name, field in fields.items()
                        if name.startswith("key_")}
        _write_reference_key(eight_fields, eight)
        for name, alternate in eight_fields.items():
            field = fields[name]
            choice = use_eight.reshape(*use_eight.shape, *([1] * (field.ndim - 2)))
            field.copy_(torch.where(choice, alternate, field))
    # V 的两种实现产出相同的 2-bit 分组字段。有限性校验通过后才返回页给 Worker 写入。
    if value_backend == "triton":
        from .packing import quantize_v2
        packed_values = quantize_v2(values, group_size=layout.value_group_size)
    else:
        packed_values = quantize_values(values, bits=2, group_size=layout.value_group_size)
    _write_reference_value(fields, packed_values)
    return result, use_eight, mse


def unpack_pages_reference(pages, layout, dtype=torch.bfloat16):
    """Reconstruct logical K/V for reference attention and inspection."""
    fields = layout.views(pages)
    role = fields["key_map"].long()
    slots = torch.stack((fields["key_payload"] & 15, fields["key_payload"] >> 4), -1).flatten(-2)
    partner = slots.gather(-1, role.clamp_min(0).unsqueeze(-2).expand_as(slots))
    # 显著通道从两个槽拼回 8-bit 码。被借通道直接读取采样均值。
    code = torch.where(role.unsqueeze(-2) >= 0,
                       (slots.int() << 4 | partner.int()) - 128, slots.int() - 8)
    keys = code.float() * fields["key_scales"].unsqueeze(-2)
    padding = fields["key_padding"].gather(-1, (-role - 2).clamp_min(0))
    keys = torch.where(role.unsqueeze(-2) <= -2, padding.unsqueeze(-2), keys)
    vp = fields["value_payload"]
    codes = torch.stack([(vp >> i) & 3 for i in (0, 2, 4, 6)], -1).flatten(-2)
    values = codes.float().reshape(*codes.shape[:-1], layout.value_groups, layout.value_group_size)
    values = (values * fields["value_scales"].float().unsqueeze(-1)
              + fields["value_offsets"].float().unsqueeze(-1))
    return keys.to(dtype), values.flatten(-2).to(dtype)


@torch.no_grad()
def pack_pages_into(keys, values, layout, destination, page_ids, *, donor_backend="torch", value_backend="torch",
                    donor_policy="min_error", borrow_pairs=16):
    """Seal fresh pages directly into their assigned physical slots.

    The page allocator owns unique in-range IDs. No packed staging page pool
    or host page lookup is created; codec temporaries remain separately owned.
    """
    _check_page_shapes(keys, values, layout)
    if value_backend not in ("torch", "triton"):
        raise ValueError("Value backend must be torch or triton")
    from .packing import quantize_v2, write_codec_pages

    k = quantize(keys, _page_key_config(False, donor_backend, donor_policy, borrow_pairs))
    group_size = layout.value_group_size
    v = (quantize_v2(values, group_size=group_size) if value_backend == "triton"
         else quantize_values(values, bits=2, group_size=group_size))
    write_codec_pages(k, v, layout, destination, page_ids)
