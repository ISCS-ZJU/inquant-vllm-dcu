"""Read actual vLLM cache allocations from the HCU worker."""
from collections import defaultdict
from itertools import pairwise, product


def validate_packed_storage(storage_bytes, num_blocks, views):
    """Validate the byte ranges of strided, individually contiguous pages."""
    validate_storage(storage_bytes, (
        (dict(name=name, storage_offset_bytes=offset, shape=[num_blocks, page_bytes],
              strides=[stride, 1]), 1) for name, offset, stride, page_bytes in views
    ))


def validate_storage(storage_bytes, views):
    """Check one physical allocation. Strides are in elements, offsets in bytes."""
    intervals = []
    for row, itemsize in views:
        name, offset = row["name"], row["storage_offset_bytes"]
        dims, strides = row["shape"], row["strides"]
        if (type(offset) is not int or offset < 0 or offset % itemsize or not dims or len(dims) != len(strides)
                or any(type(n) is not int or n < 1 for n in dims)
                or any(type(s) is not int or s < 0 for s in strides)):
            raise RuntimeError(f"Invalid KV view for {name}")
        # Collapse contiguous axes in physical order. Keep gaps between interleaved
        # pages out of the intervals, including when the tensor is a permuted view.
        width = itemsize
        steps = []
        for stride, count in sorted(zip(strides, dims)):
            if count == 1:
                continue
            step = stride * itemsize
            if step < width:
                raise RuntimeError(f"KV pages for {name} overlap and do not fit their strides")
            if not steps and step == width:
                width *= count
            else:
                steps.append(range(0, step * count, step))
        if offset + sum(axis[-1] for axis in steps) + width > storage_bytes:
            raise RuntimeError(f"KV pages for {name} do not fit their backing storage")
        for indices in product(*steps):
            start = offset + sum(indices)
            intervals.append((start, start + width, name))

    intervals.sort()
    for first, second in pairwise(intervals):
        if second[0] < first[1]:
            raise RuntimeError(f"KV view {first[2]} overlaps {second[2]} at byte offset {second[0]}")


def validate_native_storage(report):
    """Recheck BF16 byte ranges from the recorded allocations and cache descriptors."""
    layers = {layer["name"]: layer for layer in report["layers"]}
    if len(layers) != len(report["layers"]):
        raise ValueError("Duplicate BF16 cache layer")
    descriptors = report["pool_descriptors"]
    pool = report["pool_reserved_bytes"]
    if "pool_storages" in report:
        allocations = report["pool_storages"]
    else:
        # Older reports identify one shared allocation through a single descriptor.
        if len(descriptors) != 1:
            raise ValueError("Missing physical KV storage assignments")
        allocations = [dict(layers=descriptors[0]["layers"], size_bytes=pool)]

    remaining = set(layers)
    total = 0
    owners = {}
    for allocation in allocations:
        size, names = allocation["size_bytes"], allocation["layers"]
        if type(size) is not int or size < 1 or not names:
            raise ValueError("Invalid BF16 storage allocation")
        total += size
        for name in names:
            if name not in remaining:
                raise ValueError("Duplicate or unknown BF16 storage assignment")
            remaining.remove(name)
            owners[name] = allocation
        validate_storage(size, ((layers[name], 2) for name in names))
    if remaining or total != pool:
        raise ValueError("Incomplete BF16 storage coverage or incorrect pool size")

    if not descriptors:
        return
    remaining = set(layers)
    for desc in descriptors:
        names = desc["layers"]
        if not names or any(name not in remaining for name in names) or len(names) != len(set(names)):
            raise ValueError("Invalid BF16 descriptor layer coverage")
        remaining.difference_update(names)
        owner = owners[names[0]]
        if (not 0 < desc["size_bytes"] <= owner["size_bytes"]
                or any(owners[name] is not owner for name in names)):
            raise ValueError("BF16 descriptor differs from backing storage")
        offset, stride = desc.get("offset_bytes"), desc.get("layer_stride_bytes")
        block = desc.get("block_stride_bytes")
        for index, name in enumerate(names):
            row = layers[name]
            if (offset is not None and (index == 0 or stride is not None)
                    and row["storage_offset_bytes"] != offset + index * (stride or 0)):
                raise ValueError(f"Incorrect BF16 layer offset for {name}")
            if block is not None and row["backend"] == "FLASH_ATTN":
                physical = row["shape"][0]
                pages = report["pool_pages"]
                if physical % pages or block != 2 * row["strides"][0] * (physical // pages):
                    raise ValueError(f"Incorrect BF16 page stride for {name}")
    if remaining:
        raise ValueError("Incomplete BF16 descriptor coverage")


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
        storage_layers = defaultdict(list)
        context = self.vllm_config.compilation_config.static_forward_context
        for group in config.kv_cache_groups:
            # vLLM 允许不同缓存组复用同一底层缓冲区。字节范围检查在组内进行。
            views = defaultdict(list)
            for name in group.layer_names:
                layer = context[name]
                if not isinstance(layer, Attention):
                    raise ValueError(f"Unexpected cache layer {name}")
                cache = layer.kv_cache
                storage = cache.untyped_storage()
                pointer = storage.data_ptr()
                storages[pointer] = storage.nbytes()
                storage_layers[pointer].append(name)
                row = {
                    "name": name,
                    "backend": layer.get_attn_backend().get_name(),
                    "dtype": str(cache.dtype),
                    "shape": list(cache.shape),
                    "strides": list(cache.stride()),
                    "storage_offset_bytes": cache.storage_offset() * cache.element_size(),
                    "page_bytes": cache.numel() * cache.element_size() // config.num_blocks,
                }
                state = getattr(layer.impl, "state", None)
                if hasattr(state, "sealed_pages"):
                    layout = state.layout
                    if (cache.shape != (config.num_blocks, 1, 1, layout.page_bytes)
                            or cache.dtype != torch.uint8 or cache.stride(-1) != 1):
                        raise RuntimeError(f"Invalid packed page view for {name}: {row}")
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
                views[pointer].append((row, cache.element_size()))
            for pointer, allocations in views.items():
                validate_storage(storages[pointer], allocations)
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
            # Preserve storage identity for offline checks without exposing device addresses.
            "pool_storages": [{"size_bytes": size, "layers": storage_layers[pointer]}
                              for pointer, size in storages.items()],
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
