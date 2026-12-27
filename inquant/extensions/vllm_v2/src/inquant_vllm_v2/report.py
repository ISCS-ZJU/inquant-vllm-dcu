"""Read actual vLLM cache allocations from the HCU worker."""
from collections import defaultdict
from itertools import pairwise


def validate_packed_storage(storage_bytes, num_blocks, views):
    intervals = []
    for name, offset, stride, page_bytes in views:
        end = offset + (num_blocks - 1) * stride + page_bytes
        if stride < page_bytes or end > storage_bytes:
            raise RuntimeError(f"Packed pages for {name} do not fit their backing storage")
        for block in range(num_blocks):
            start = offset + block * stride
            intervals.append((start, start + page_bytes, name, block))

    intervals.sort()
    for first, second in pairwise(intervals):
        if second[0] < first[1]:
            raise RuntimeError(f"Packed page {first[3]} of {first[2]} overlaps "
                               f"page {second[3]} of {second[2]} at byte offset {second[0]}")


class MemoryReporter:
    def inquant_v2_request_stats(self):
        # 短测逐请求核对已消费的 token 和封页数，此处只查一个同构压缩层。
        context = self.vllm_config.compilation_config.static_forward_context
        for group in self.model_runner.kv_cache_config.kv_cache_groups:
            for name in group.layer_names:
                state = getattr(context[name].impl, "state", None)
                if hasattr(state, "sealed_pages"):
                    return {"active_tokens": state.tokens, "sealed_pages": state.sealed_pages,
                            "prefill_calls": state.prefill_calls, "decode_calls": state.decode_calls}
        return None

    def inquant_v2_memory_snapshot(self, reset_peak=False):
        import torch

        # 在请求边界同步。记录常驻分配后重置高水位，得到单次请求的额外分配峰值。
        cuda = torch.cuda
        cuda.synchronize()
        if reset_peak:
            self._inquant_lifetime_peak = max(
                getattr(self, "_inquant_lifetime_peak", 0), cuda.max_memory_allocated())
            cuda.reset_peak_memory_stats()
        return {
            "allocated_bytes": cuda.memory_allocated(),
            "reserved_bytes": cuda.memory_reserved(),
            "peak_allocated_bytes": cuda.max_memory_allocated(),
            "peak_reserved_bytes": cuda.max_memory_reserved(),
        }

    def inquant_v2_report(self):
        import torch
        from vllm.model_executor.layers.attention import Attention
        from vllm.platforms import current_platform

        runner = self.model_runner
        config = runner.kv_cache_config
        layers = []
        workspaces = {}
        storages = {}
        context = self.vllm_config.compilation_config.static_forward_context
        for group in config.kv_cache_groups:
            # vLLM 允许不同缓存组复用同一底层缓冲区。字节范围检查在组内进行。
            locations = {}
            packed_storages = defaultdict(list)
            for name in group.layer_names:
                layer = context[name]
                if not isinstance(layer, Attention):
                    raise ValueError(f"Unexpected cache layer {name}")
                cache = layer.kv_cache
                storage = cache.untyped_storage()
                storages[storage.data_ptr()] = storage.nbytes()
                location = (storage.data_ptr(), cache.storage_offset() * cache.element_size())
                if location in locations:
                    raise RuntimeError(f"Cache layers {locations[location]} and {name} refer to the same "
                                       f"backing storage at byte offset {location[1]}")
                locations[location] = name
                row = {
                    "name": name,
                    "backend": layer.get_attn_backend().get_name(),
                    "dtype": str(cache.dtype),
                    "shape": list(cache.shape),
                    "strides": list(cache.stride()),
                    "storage_offset_bytes": location[1],
                    "page_bytes": cache.numel() * cache.element_size() // config.num_blocks,
                }
                state = getattr(layer.impl, "state", None)
                if hasattr(state, "sealed_pages"):
                    layout = state.layout
                    if (cache.shape != (config.num_blocks, 1, 1, layout.page_bytes)
                            or cache.dtype != torch.uint8 or cache.stride(-1) != 1):
                        raise RuntimeError(f"Invalid packed page view for {name}: {row}")
                    packed_storages[location[0]].append(
                        (name, location[1], cache.stride(0), layout.page_bytes)
                    )
                    packed_payload = layout.block_size * layout.heads * layout.dim * 3 // 4
                    row.update(
                        page_payload_bytes=packed_payload,
                        page_metadata_bytes=layout.page_bytes - packed_payload,
                        exact_bf16_reserved_bytes=(0 if state.dense is None else
                                                  state.dense.numel() * state.dense.element_size()),
                        prefill_calls=state.prefill_calls, decode_calls=state.decode_calls,
                        prefill_chunked_calls=state.prefill_chunked_calls,
                        decode_mode=state.mode, tile=state.tile,
                        donor_backend=state.donor_backend, direct_write=state.direct_write,
                        seal_batch_pages=state.seal_batch_pages,
                        value_backend=state.value_backend,
                        value_group_size=layout.value_group_size,
                        donor_policy="uniform" if state.uniform else state.donor_policy,
                        borrow_pairs=0 if state.uniform else state.borrow_pairs,
                        share_adaptive_k=state.share_adaptive_k,
                        check_k_by_layer=state.check_k_by_layer,
                        adaptive_k_writer=state.adaptive_k_writer,
                        peak_tokens=state.peak_tokens, active_tokens=state.tokens,
                        sealed_pages=state.sealed_pages,
                    )
                    if state.borrow_pairs == "adaptive":
                        row["adaptive_k"] = state.adaptive_k_report()
                    if state.workspace is not None:
                        workspaces[id(state.workspace)] = state.workspace.nbytes
                layers.append(row)
            for pointer, views in packed_storages.items():
                validate_packed_storage(storages[pointer], config.num_blocks, views)
        return {
            "runner": f"{type(runner).__module__}.{type(runner).__name__}",
            "model_runner_v2": self.vllm_config.use_v2_model_runner,
            "worker": f"{type(self).__module__}.{type(self).__name__}",
            "platform": type(current_platform).__name__,
            "device": torch.cuda.get_device_name(),
            "device_memory_peak_allocated_bytes": max(
                getattr(self, "_inquant_lifetime_peak", 0), torch.cuda.max_memory_allocated()),
            "pool_pages": config.num_blocks,
            "pool_reserved_bytes": sum(storages.values()),
            "pool_descriptors": [
                {"layers": list(getattr(desc, "layers", None) or getattr(desc, "shared_by", ())),
                 "size_bytes": desc.size, "layer_stride_bytes": getattr(desc, "layer_stride", None),
                 "block_stride_bytes": getattr(desc, "block_stride", None),
                 "offset_bytes": getattr(desc, "offset", None)}
                for desc in config.kv_cache_tensors
            ],
            "block_size": self.vllm_config.cache_config.block_size,
            "decode_workspace_bytes": sum(workspaces.values()),
            "layers": layers,
        }
