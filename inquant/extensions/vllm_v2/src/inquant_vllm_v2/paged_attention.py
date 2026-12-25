"""Single-request paged K4/V2 attention shared by the V2 backend and CPU tests."""
from dataclasses import dataclass
from functools import cached_property
import os

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

from inquant.codec import check_channel_range
from inquant.paged_kv.layout import pack_adaptive_pages, pack_pages, pack_pages_into, unpack_pages_reference


# 前 4 个 sink token 和当前未封页 tail 使用 BF16。
SINK_TOKENS = 4
SEAL_BATCH_PAGES = 8
# math SDPA 分段时，每段逻辑分数矩阵最多 64 Mi 个元素。
PREFILL_SCORE_ELEMENTS = 64 * 1024**2


@dataclass(frozen=True)
class PageStep:
    tokens: int
    context: int
    first_page: int
    block_table: torch.Tensor

    @cached_property
    def audit_table(self):
        # Only the optional audit reads the whole table. Layers sharing this
        # scheduler step reuse the same host snapshot, even for device tables.
        return tuple(self.block_table.tolist())

    @classmethod
    def from_metadata(cls, metadata, block_size, common_prefix_len):
        m = metadata
        if common_prefix_len or m.num_reqs != 1 or m.causal is not True:
            raise RuntimeError("InQuant requires one causal request without a cached prefix")
        slot = int(m.slot_mapping[0])
        if slot < 0:
            # V2 的 dummy attention 使用负数 PAD_SLOT_ID，不能写入真实压缩页。
            return None

        n = int(m.query_start_loc_cpu[1])
        # 当前关闭推测解码和异步调度，V2 的 CPU 长度上界等于实际长度。
        # 缺少该字段时读取实际 seq_lens。
        lengths = getattr(m, "seq_lens_cpu_upper_bound", None)
        seq_len = int((m.seq_lens if lengths is None else lengths)[0])
        context = seq_len - n
        if n < 1 or context < 0 or n != m.num_actual_tokens or (context and n != 1):
            raise RuntimeError("Unexpected V2 sequence length for InQuant")
        table = m.block_table_tensor[0]
        pages = (seq_len + block_size - 1) // block_size
        if pages > table.numel():
            raise RuntimeError("InQuant block table does not cover the scheduled sequence")

        if n == 1:
            logical_page, offset = divmod(context, block_size)
            if logical_page:
                first, current = torch.stack((table[0], table[logical_page])).tolist()
            else:
                first = current = int(table[0])
            if first <= 0 or current <= 0 or slot != current * block_size + offset:
                raise RuntimeError("InQuant slot mapping disagrees with the current block and offset")
            # 新逻辑页首次使用时，验证其物理页未被本请求的更早逻辑页占用。
            if logical_page and offset == 0 and bool((table[:logical_page] == current).any()):
                raise RuntimeError("InQuant block table reuses an active physical page")
            return cls(n, context, first, table)

        # Prefill 写整页前核对所有 token 的 slot，包括末尾未封页中的 token。
        active = table[:pages]
        positions = torch.arange(n, device=table.device)
        physical = active.index_select(0, positions // block_size)
        expected = physical * block_size + positions % block_size
        if active.unique().numel() != pages:
            raise RuntimeError("InQuant block table reuses an active physical page")
        if not bool(((physical > 0) & (expected == m.slot_mapping[:n])).all()):
            raise RuntimeError("InQuant prefill slot mapping disagrees with the block table")
        return cls(n, 0, slot // block_size, table)


def dense_attention(query, key, value, scale, *, causal=False, mask=None):
    result = scaled_dot_product_attention(
        query.transpose(0, 1).unsqueeze(0),
        key.transpose(0, 1).unsqueeze(0),
        value.transpose(0, 1).unsqueeze(0),
        attn_mask=mask,
        is_causal=causal,
        scale=scale,
        enable_gqa=query.shape[1] != key.shape[1],
    )
    return result.squeeze(0).transpose(0, 1)


def prefill_attention(query, key, value, scale, output) -> bool:
    """Write exact causal attention. Return whether the queries were split."""
    tokens, heads, _ = query.shape
    query_batch = max(1, PREFILL_SCORE_ELEMENTS // (tokens * heads))
    if tokens <= query_batch:
        output.copy_(dense_attention(query, key, value, scale, causal=True))
        return False

    if query.is_cuda:
        cuda = torch.backends.cuda
        enabled_backends = [backend for backend, enabled in (
            (SDPBackend.FLASH_ATTENTION, cuda.flash_sdp_enabled()),
            (SDPBackend.EFFICIENT_ATTENTION, cuda.mem_efficient_sdp_enabled()),
            (SDPBackend.CUDNN_ATTENTION, cuda.cudnn_sdp_enabled()),
        ) if enabled]
        if enabled_backends:
            try:
                with sdpa_kernel(enabled_backends):
                    output.copy_(dense_attention(query, key, value, scale, causal=True))
                return False
            except RuntimeError as error:
                if "No available kernel" not in str(error) and "No viable backend" not in str(error):
                    raise

    positions = torch.arange(tokens, device=query.device)
    for start in range(0, tokens, query_batch):
        end = min(start + query_batch, tokens)
        # 分段只切 query。每段都读完整历史前缀，因果掩码使用全局 token 位置。
        mask = positions[start:end, None] >= positions[None, :end]
        output[start:end].copy_(dense_attention(query[start:end], key[:end], value[:end], scale, mask=mask))
    return True


class PagedAttention:
    def __init__(self, layout, scale, *, mode="reference", uniform=False,
                 donor_backend="torch", direct_write=False, tile=32, workspace=None,
                 seal_batch_pages=SEAL_BATCH_PAGES, value_backend="torch",
                 donor_policy="min_error", borrow_pairs=16, share_adaptive_k=False, check_k_by_layer=False,
                 adaptive_k_writer="torch"):
        if mode not in ("reference", "fused"):
            raise ValueError("InQuant mode must be reference or fused")
        if donor_backend not in ("torch", "triton") or tile not in (16, 32, 64):
            raise ValueError("Expected torch/triton donor backend and token tile 16, 32 or 64")
        if donor_policy not in ("min_error", "neighbors") or borrow_pairs not in (8, 16, "adaptive"):
            raise ValueError("Expected min_error/neighbors and 8, 16 or adaptive borrow pairs")
        if borrow_pairs == "adaptive" and (donor_policy != "min_error" or uniform or direct_write):
            raise ValueError("Adaptive borrow pairs require min_error and staged writes")
        if share_adaptive_k and borrow_pairs != "adaptive":
            raise ValueError("Shared adaptive K encoding requires adaptive borrow pairs")
        if check_k_by_layer and borrow_pairs != "adaptive":
            raise ValueError("Layer-level K validation requires adaptive borrow pairs")
        if adaptive_k_writer not in ("torch", "triton") or (
                adaptive_k_writer == "triton" and borrow_pairs != "adaptive"):
            raise ValueError("Triton K assembly requires adaptive borrow pairs")
        if uniform and direct_write:
            raise ValueError("Direct writes currently require mixed K4")
        if value_backend not in ("torch", "triton") or (
                value_backend == "triton" and not (direct_write or borrow_pairs == "adaptive")):
            raise ValueError("Triton V2 packing requires direct writes or adaptive borrow pairs")
        if type(seal_batch_pages) is not int or seal_batch_pages < 1:
            raise ValueError("Prefill seal batch must be a positive page count")
        self.layout = layout
        self.scale = scale
        self.mode = mode
        self.uniform = uniform
        self.donor_backend = donor_backend
        self.donor_policy = donor_policy
        self.borrow_pairs = borrow_pairs
        self.share_adaptive_k = share_adaptive_k
        self.check_k_by_layer = check_k_by_layer
        self.adaptive_k_writer = adaptive_k_writer
        self.direct_write = direct_write
        self.value_backend = value_backend
        self.tile = tile
        self.seal_batch_pages = seal_batch_pages
        self.dense = None
        self.workspace = workspace
        self.tokens = 0
        self.first_page = -1
        self.sealed_pages = 0
        self.peak_tokens = 0
        self.prefill_calls = 0
        # Counts math SDPA fallback splits, independent of vLLM chunked prefill.
        self.prefill_chunked_calls = 0
        self.decode_calls = 0
        self._adaptive_k_totals = None
        self._audit_pages = os.getenv("INQUANT_V2_AUDIT_PAGES") == "1"
        self._sealed_ids = ()

    def _check_page_mapping(self, step, pool_size):
        block = self.layout.block_size
        pages = (step.context + step.tokens + block - 1) // block
        active = step.audit_table[:pages]
        if len(active) != pages or not active or active[0] != step.first_page:
            raise RuntimeError("InQuant block table does not cover the request")
        if min(active) <= 0 or max(active) >= pool_size:
            raise RuntimeError("InQuant active page is outside the usable cache pool")
        if len(set(active)) != pages:
            raise RuntimeError("InQuant block table reuses an active physical page")
        # The single-request backend has no page migration protocol.
        if step.context and active[:self.sealed_pages] != self._sealed_ids:
            raise RuntimeError("InQuant block table changed a sealed page mapping")

    def allocate_aux(self, query):
        if self.dense is None:
            layout = self.layout
            self.dense = query.new_empty((2, layout.heads, layout.block_size + SINK_TOKENS, layout.dim))

    def _seal(self, key, value, pool, ids, *, finite_keys_checked=False):
        if self.borrow_pairs == "adaptive":
            # 正式质量对照中，reference 与 fused 共享封页。两路只切换读取压缩页的 attention。
            pages, use_eight, mse = pack_adaptive_pages(key, value, self.layout,
                                                        donor_backend=self.donor_backend,
                                                        value_backend=self.value_backend,
                                                        share_key_work=self.share_adaptive_k,
                                                        key_writer=self.adaptive_k_writer,
                                                        _finite_keys_checked=finite_keys_checked)
            pool.index_copy_(0, ids.long(), pages)
            self._record_adaptive_k(use_eight, mse)
            return
        if self.direct_write:
            pack_pages_into(key, value, self.layout, pool, ids, donor_backend=self.donor_backend,
                            value_backend=self.value_backend, donor_policy=self.donor_policy,
                            borrow_pairs=self.borrow_pairs)
        else:
            pages = pack_pages(key, value, self.layout, uniform=self.uniform,
                               donor_backend=self.donor_backend, donor_policy=self.donor_policy,
                               borrow_pairs=self.borrow_pairs)
            pool.index_copy_(0, ids.long(), pages)

    def _record_adaptive_k(self, use_eight, mse):
        # 在设备上累计每层的页和 head 选择。统计不依赖仍在使用的物理页，也不随页回收丢失。
        heads_using_eight = use_eight.sum(dim=1)
        bins = torch.arange(self.layout.heads + 1, device=use_eight.device)
        histogram = (heads_using_eight[:, None] == bins).sum(dim=0)
        selected = torch.where(use_eight, mse[..., 0], mse[..., 1])
        mse_sums = torch.cat((mse.sum(dim=(0, 1)), selected.sum().reshape(1)))
        if self._adaptive_k_totals is None:
            self._adaptive_k_totals = (histogram, mse_sums)
        else:
            self._adaptive_k_totals[0].add_(histogram)
            self._adaptive_k_totals[1].add_(mse_sums)

    def adaptive_k_report(self):
        if self._adaptive_k_totals is None:
            return None
        histogram, mse_sums = self._adaptive_k_totals
        pages_by_eight_heads = histogram.tolist()
        pages = sum(pages_by_eight_heads)
        page_heads = pages * self.layout.heads
        heads8 = sum(heads * count for heads, count in enumerate(pages_by_eight_heads))
        return {
            "pages_by_eight_heads": pages_by_eight_heads,
            "page_heads": page_heads,
            "borrow_pair_counts": {"8": heads8, "16": page_heads - heads8},
            "mean_mse": dict(zip(("8", "16", "selected"),
                                 (total / page_heads for total in mse_sums.tolist()), strict=True)),
        }

    def _read_reference_kv(self, pool, step, tail, sink):
        dense_tail = self.dense[:, :, SINK_TOKENS:SINK_TOKENS + tail]
        if self.sealed_pages:
            ids = step.block_table[:self.sealed_pages].long()
            keys, values = unpack_pages_reference(pool.index_select(0, ids), self.layout)
            history = [tensor.transpose(0, 1).reshape(self.layout.heads, -1, self.layout.dim)
                       for tensor in (keys, values)]
            keys = torch.cat((self.dense[0, :, :sink], history[0][:, sink:], dense_tail[0]), dim=1)
            values = torch.cat((self.dense[1, :, :sink], history[1][:, sink:], dense_tail[1]), dim=1)
        else:
            # Exact tail already includes the sink until the first page seals.
            keys, values = dense_tail.unbind()
        return keys.transpose(0, 1), values.transpose(0, 1)

    def _decode(self, query, pool, step, tail, sink, output, *, append=None):
        if self.mode == "fused":
            if self.workspace is None:
                from inquant.triton_attention import SharedDecodeWorkspace
                self.workspace = SharedDecodeWorkspace()
            from inquant.paged_kv.kernels import paged_decode
            return paged_decode(
                query, pool, step.block_table, self.dense, self.sealed_pages, tail, sink,
                self.layout, self.workspace, self.scale, output,
                # 海光 Triton 使用 ieee 精度模式。
                input_precision="ieee", tile=self.tile, append=append,
            )

        keys, values = self._read_reference_kv(pool, step, tail, sink)
        output.copy_(dense_attention(query, keys, values, self.scale))
        return output

    @torch.no_grad()
    def forward(self, query, key, value, pool, step, output):
        self.allocate_aux(query)
        if step is None:
            return output.zero_()
        layout = self.layout
        if pool.dtype != torch.uint8 or pool.ndim != 2 or pool.shape[1] != layout.page_bytes:
            raise RuntimeError("The InQuant backend requires allocated uint8 K4/V2 pages")
        n, b = step.tokens, layout.block_size
        if self._audit_pages:
            self._check_page_mapping(step, pool.shape[0])
        query, key, value = query[:n], key[:n], value[:n]
        if step.context == 0:
            full_pages, tail = divmod(n, b)
            finite_keys_checked = self.check_k_by_layer and full_pages > 0
            # Check all pages in the layer once, before writing the first batch.
            if finite_keys_checked:
                check_channel_range(key[:full_pages * b], b)
            chunked = prefill_attention(query, key, value, self.scale, output[:n])
            sink = min(SINK_TOKENS, n)
            self.dense[0, :, :sink].copy_(key[:sink].transpose(0, 1))
            self.dense[1, :, :sink].copy_(value[:sink].transpose(0, 1))
            # 批大小只分组本次 prefill 的完整页，保留每页独立量化和原 block table 映射。
            for begin in range(0, full_pages, self.seal_batch_pages):
                end = min(begin + self.seal_batch_pages, full_pages)
                shape = (end - begin, b, layout.heads, layout.dim)
                keys = key[begin * b:end * b].reshape(shape).transpose(1, 2)
                values = value[begin * b:end * b].reshape(shape).transpose(1, 2)
                self._seal(keys, values, pool, step.block_table[begin:end],
                           finite_keys_checked=finite_keys_checked)
            self.dense[0, :, SINK_TOKENS:SINK_TOKENS + tail].copy_(key[full_pages * b:].transpose(0, 1))
            self.dense[1, :, SINK_TOKENS:SINK_TOKENS + tail].copy_(value[full_pages * b:].transpose(0, 1))
            self.first_page = step.first_page
            self.sealed_pages = full_pages
            self.prefill_calls += 1
            self.prefill_chunked_calls += int(chunked)
        else:
            if n != 1 or step.context != self.tokens or step.first_page != self.first_page:
                raise RuntimeError("InQuant request state does not match the V2 block table and sequence length")
            tail = self.tokens % b
            append = (key, value) if self.mode == "fused" else None
            if append is None:
                self.dense[0, :, SINK_TOKENS + tail].copy_(key[0])
                self.dense[1, :, SINK_TOKENS + tail].copy_(value[0])
                if self.tokens < SINK_TOKENS:
                    self.dense[0, :, self.tokens].copy_(key[0])
                    self.dense[1, :, self.tokens].copy_(value[0])
            self._decode(query, pool, step, tail + 1, min(SINK_TOKENS, self.tokens + 1), output[:1], append=append)
            if tail + 1 == b:
                # 边界 token 的 query 先读完整 BF16 tail。封页后下一 token 才读压缩页。
                self._seal(self.dense[0, :, SINK_TOKENS:].unsqueeze(0),
                           self.dense[1, :, SINK_TOKENS:].unsqueeze(0), pool,
                           step.block_table[self.sealed_pages:self.sealed_pages + 1])
                self.sealed_pages += 1
            self.decode_calls += 1
        self.tokens = step.context + n
        if self._audit_pages:
            self._sealed_ids = step.audit_table[:self.sealed_pages]
        self.peak_tokens = max(self.peak_tokens, self.tokens)
        return output
