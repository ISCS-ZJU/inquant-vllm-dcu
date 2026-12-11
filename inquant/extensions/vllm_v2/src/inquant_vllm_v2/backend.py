"""vLLM Model Runner V2 integration for the pinned 0.28.1 source contract."""
from dataclasses import replace
import os

import torch
from vllm.config import get_current_vllm_config
from vllm.v1.attention.backend import AttentionBackend, AttentionImpl, AttentionMetadataBuilder, AttentionType
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVQuantMode

from inquant.paged_kv.layout import PageLayout
from .paged_attention import PagedAttention, PageStep, SEAL_BATCH_PAGES


BLOCK_SIZES = (64, 128, 256)
_decode_workspace = None


def _cache_layout(block_size, num_kv_heads, head_size):
    # 分配规格、物理视图和 attention 读写必须从同一进程配置取得 V 组宽。
    value_group_size = int(os.getenv("INQUANT_V2_VALUE_GROUP_SIZE", "64"))
    return PageLayout(block_size, num_kv_heads, head_size, value_group_size=value_group_size)


def _get_decode_workspace():
    global _decode_workspace
    if _decode_workspace is None:
        from inquant.triton_attention import SharedDecodeWorkspace

        _decode_workspace = SharedDecodeWorkspace()
    return _decode_workspace


class InQuantMetadataBuilder(AttentionMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        return PageStep.from_metadata(common_attn_metadata, self.kv_cache_spec.block_size,
                                      common_prefix_len)


class InQuantBackend(AttentionBackend):
    supported_dtypes = [torch.bfloat16]
    supported_kv_cache_dtypes = ["auto", "bfloat16"]

    @staticmethod
    def get_name():
        return "CUSTOM"

    @staticmethod
    def get_impl_cls():
        return InQuantImpl

    @staticmethod
    def get_builder_cls():
        return InQuantMetadataBuilder

    @staticmethod
    def get_supported_head_sizes():
        return [128]

    @staticmethod
    def get_supported_kernel_block_sizes():
        return list(BLOCK_SIZES)

    @staticmethod
    def get_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size,
                           cache_dtype_str="auto"):
        # 固定 HCU allocator 通过此接口获取物理视图。最后一维是单层压缩页的字节数。
        layout = _cache_layout(block_size, num_kv_heads, head_size)
        return (num_blocks, 1, 1, layout.page_bytes)

    @staticmethod
    def get_kv_cache_stride_order():
        return (0, 1, 2, 3)

    @classmethod
    def supports_block_size(cls, block_size):
        return block_size is None or block_size in BLOCK_SIZES

    @classmethod
    def supports_kv_connector(cls):
        return False

    @classmethod
    def customize_spec(cls, spec):
        if (type(spec) is not FullAttentionSpec or spec.sliding_window is not None
                or spec.attention_chunk_size is not None or spec.non_causal
                or spec.head_size != spec.head_size_v or spec.page_size_padded is not None
                or spec.kv_quant_mode != KVQuantMode.NONE):
            raise ValueError("InQuant requires an unpadded full causal attention cache")
        layout = _cache_layout(spec.block_size, spec.num_kv_heads, spec.head_size)
        # 每个调度块对应一个 uint8 压缩状态，由 allocator 按实际页宽分配。
        # 继续使用 FullAttentionSpec，让 vLLM 管理 block table、页回收及合并规则。
        return replace(spec, dtype=torch.uint8, num_head_slots=1,
                       tokens_per_state=spec.block_size, state_content_bytes=layout.page_bytes)


class InQuantImpl(AttentionImpl):
    supports_dcp = False

    def __init__(self, num_heads, head_size, scale, num_kv_heads=None, alibi_slopes=None,
                 sliding_window=None, kv_cache_dtype="auto", logits_soft_cap=None,
                 attn_type=AttentionType.DECODER, kv_sharing_target_layer_name=None):
        self.num_heads, self.head_size, self.scale = num_heads, head_size, scale
        self.kv_cache_dtype = kv_cache_dtype
        if (alibi_slopes is not None or sliding_window is not None or logits_soft_cap
                or attn_type != AttentionType.DECODER or kv_sharing_target_layer_name is not None):
            raise ValueError("InQuant requires standard full causal decoder attention")
        config = get_current_vllm_config()
        cache, scheduler, parallel = config.cache_config, config.scheduler_config, config.parallel_config
        tp = parallel.tensor_parallel_size
        # Qwen3 在模型层完成逐 head 的 Q/K 归一化和 RoPE，后端接收变换后的 Q/K。
        if (not config.use_v2_model_runner or not config.model_config.enforce_eager
                or config.model_config.hf_config.model_type not in ("qwen2", "qwen3")
                or config.model_config.dtype != torch.bfloat16
                or parallel.world_size != tp or parallel.data_parallel_size != 1
                or parallel.decode_context_parallel_size != 1
                or parallel.prefill_context_parallel_size != 1
                or scheduler.max_num_seqs != 1 or scheduler.async_scheduling
                or scheduler.enable_chunked_prefill or cache.enable_prefix_caching
                or config.kv_transfer_config is not None or config.speculative_config is not None):
            raise ValueError("InQuant requires Runner V2, dense Qwen2 or Qwen3 BF16, eager, "
                             "tensor parallelism with one request, "
                             "and disabled async scheduling, chunking, prefix caching, KV transfer and speculation")
        layout = _cache_layout(cache.block_size, num_kv_heads or num_heads, head_size)
        # 各 rank 仅编码本地的完整 KV head。借槽和页元数据均在同一个 head 内，页宽按本地 head 数计算。
        if tp > 1 and layout.heads * tp != config.model_config.hf_config.num_key_value_heads:
            raise ValueError("InQuant tensor parallelism requires disjoint, evenly sharded KV heads")
        if num_heads % layout.heads or num_heads // layout.heads > 16:
            raise ValueError("InQuant requires 1..16 query heads per KV head")
        mode = os.getenv("INQUANT_V2_MODE", "reference")
        pairs = os.getenv("INQUANT_V2_BORROW_PAIRS", "16")
        self.state = PagedAttention(
            layout, scale, mode=mode,
            uniform=os.getenv("INQUANT_V2_UNIFORM") == "1",
            donor_backend=os.getenv("INQUANT_V2_DONOR", "torch"),
            donor_policy=os.getenv("INQUANT_V2_DONOR_POLICY", "min_error"),
            borrow_pairs=pairs if pairs == "adaptive" else int(pairs),
            share_adaptive_k=os.getenv("INQUANT_V2_SHARE_ADAPTIVE_K") == "1",
            check_k_by_layer=os.getenv("INQUANT_V2_CHECK_K_BY_LAYER") == "1",
            adaptive_k_writer=os.getenv("INQUANT_V2_ADAPTIVE_K_WRITER", "torch"),
            value_backend=os.getenv("INQUANT_V2_VALUE_BACKEND", "torch"),
            direct_write=os.getenv("INQUANT_V2_DIRECT_WRITE") == "1",
            tile=int(os.getenv("INQUANT_V2_TILE", "32")),
            workspace=_get_decode_workspace() if mode == "fused" else None,
            seal_batch_pages=int(os.getenv("INQUANT_V2_SEAL_BATCH_PAGES", str(SEAL_BATCH_PAGES))),
        )

    def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                output, output_scale=None, output_block_scale=None):
        if output_scale is not None or output_block_scale is not None:
            raise ValueError("InQuant does not support fused output quantization")
        if attn_metadata is None:
            return self.state.forward(query, key, value, kv_cache, None, output)
        if kv_cache.ndim != 4 or kv_cache.shape[1:3] != (1, 1):
            raise RuntimeError("InQuant requires V2 allocator views shaped [blocks, 1, 1, bytes]")
        return self.state.forward(query, key, value, kv_cache[:, 0, 0], attn_metadata, output)
