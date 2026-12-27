"""Read actual vLLM cache allocations from the HCU worker."""
from collections import defaultdict
from itertools import pairwise, product
from math import prod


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
        base = row.get("storage_base_bytes", 0)
        if type(base) is not int or base < 0:
            raise RuntimeError(f"Invalid KV storage base for {name}")
        dims, strides = row["shape"], row["strides"]
        if (type(offset) is not int or offset < 0 or offset % itemsize or not dims or len(dims) != len(strides)
                or any(type(n) is not int or n < 1 for n in dims)
                or any(type(s) is not int or s < 0 for s in strides)):
            raise RuntimeError(f"Invalid KV view for {name}")
        offset += base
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


def checked_allocations(views):
    """Merge overlapping storage slices on each device, then check the actual view bytes."""
    allocations = []
    for device_views in views.values():
        # A storage can be a slice into another allocation. Its data_ptr() identifies
        # the beginning of the slice, not necessarily the base of the allocation.
        regions = []
        for start, size, group, row, width in sorted(device_views, key=lambda v: v[0]):
            if not regions or start >= regions[-1]["end"]:
                regions.append(dict(start=start, end=start + size, groups=defaultdict(list), layers=[]))
            region = regions[-1]
            region["end"] = max(region["end"], start + size)
            if start != region["start"]:
                row["storage_base_bytes"] = start - region["start"]
            region["layers"].append(row["name"])
            region["groups"][group].append((row, width))
        for region in regions:
            size = region["end"] - region["start"]
            # Separate cache groups may reuse storage. A gap between strided
            # pages is available to another view even inside the same group.
            for group_views in region["groups"].values():
                validate_storage(size, group_views)
            allocations.append(dict(size_bytes=size, layers=region["layers"]))
    return allocations


def validate_pool_storage(report):
    """Recheck recorded allocation ownership, byte ranges and descriptor geometry."""
    layers = {layer["name"]: layer for layer in report["layers"]}
    if len(layers) != len(report["layers"]):
        raise ValueError("Duplicate KV cache layer")
    descriptors = report.get("pool_descriptors", [])
    pool = report["pool_reserved_bytes"]
    if "pool_storages" in report:
        allocations = report["pool_storages"]
    else:
        # Older reports identify one shared allocation through a single descriptor.
        if len(descriptors) != 1:
            raise ValueError("Missing physical KV storage assignments")
        allocations = [dict(layers=descriptors[0]["layers"], size_bytes=pool)]

    total = 0
    owners = {}
    for allocation in allocations:
        size, names = allocation["size_bytes"], allocation["layers"]
        if type(size) is not int or size < 1 or not isinstance(names, list) or not names:
            raise ValueError("Invalid KV storage allocation")
        total += size
        for name in names:
            if name not in layers or name in owners:
                raise ValueError("Duplicate or unknown KV storage assignment")
            owners[name] = allocation
    if len(owners) != len(layers) or total != pool:
        raise ValueError("Incomplete KV storage coverage or incorrect pool size")

    for allocation in allocations:
        views = []
        for name in allocation["layers"]:
            row = layers[name]
            width = {"torch.bfloat16": 2, "torch.uint8": 1}.get(row["dtype"])
            if width is None or prod(row["shape"]) * width != row["page_bytes"] * report["pool_pages"]:
                raise ValueError(f"Invalid KV allocation geometry for {name}")
            if row["backend"] == "FLASH_ATTN" and (len(row["shape"]) != 5 or row["shape"][1] != 2):
                raise ValueError(f"Invalid BF16 K/V axis for {name}")
            views.append((row, width))
        validate_storage(allocation["size_bytes"], views)

    if not descriptors:
        return
    remaining = set(layers)
    for desc in descriptors:
        names = desc["layers"]
        if not names or any(name not in remaining for name in names) or len(names) != len(set(names)):
            raise ValueError("Invalid KV descriptor layer coverage")
        remaining.difference_update(names)
        owner = owners[names[0]]
        size = desc["size_bytes"]
        if (type(size) is not int or not 0 < size <= owner["size_bytes"]
                or any(owners[name] is not owner for name in names)):
            raise ValueError("KV descriptor differs from backing storage")
        offset, stride = desc.get("offset_bytes"), desc.get("layer_stride_bytes")
        block = desc.get("block_stride_bytes")
        for index, name in enumerate(names):
            row = layers[name]
            width = 2 if row["dtype"] == "torch.bfloat16" else 1
            # A descriptor's offsets are local to its storage slice.
            last = sum((n - 1) * s for n, s in zip(row["shape"], row["strides"]))
            if (row["storage_offset_bytes"] + width * (last + 1) > size
                    or row.get("storage_base_bytes", 0) + size > owner["size_bytes"]):
                raise ValueError(f"Incorrect KV descriptor size for {name}")
            if (offset is not None and (index == 0 or stride is not None)
                    and row["storage_offset_bytes"] != offset + index * (stride or 0)):
                raise ValueError(f"Incorrect KV layer offset for {name}")
            if block is not None and row["backend"] in ("FLASH_ATTN", "CUSTOM", "TURBOQUANT"):
                physical, pages = row["shape"][0], report["pool_pages"]
                if physical % pages or block != width * row["strides"][0] * (physical // pages):
                    raise ValueError(f"Incorrect KV page stride for {name}")
    if remaining:
        raise ValueError("Incomplete KV descriptor coverage")


class MemoryReporter:
    def inquant_v2_request_stats(self):
        # 每题结束时就核对所有压缩层，下一题的预填充会覆盖当前请求状态。
        context = self.vllm_config.compilation_config.static_forward_context
        stats = None
        missing = None
        for group in self.model_runner.kv_cache_config.kv_cache_groups:
            for name in group.layer_names:
                state = getattr(context[name].impl, "state", None)
                if not hasattr(state, "sealed_pages"):
                    missing = name
                    continue
                current = {"active_tokens": state.tokens, "sealed_pages": state.sealed_pages,
                           "prefill_calls": state.prefill_calls, "decode_calls": state.decode_calls}
                if stats is None:
                    stats = current
                elif stats != current:
                    raise RuntimeError(f"Inconsistent quality request state at {name}")
        if stats is not None and missing is not None:
            raise RuntimeError(f"Missing compressed quality request state at {missing}")
        return stats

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
        views = defaultdict(list)
        context = self.vllm_config.compilation_config.static_forward_context
        for group_id, group in enumerate(config.kv_cache_groups):
            for name in group.layer_names:
                layer = context[name]
                if not isinstance(layer, Attention):
                    raise ValueError(f"Unexpected cache layer {name}")
                cache = layer.kv_cache
                storage = cache.untyped_storage()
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
                views[cache.device].append((storage.data_ptr(), storage.nbytes(), group_id,
                                            row, cache.element_size()))
        allocations = checked_allocations(views)
        # Keep reports stable regardless of allocator address order.
        order = {row["name"]: i for i, row in enumerate(layers)}
        for allocation in allocations:
            allocation["layers"].sort(key=order.__getitem__)
        allocations.sort(key=lambda entry: order[entry["layers"][0]])
        return {
            "runner": f"{type(runner).__module__}.{type(runner).__name__}",
            "model_runner_v2": self.vllm_config.use_v2_model_runner,
            "worker": f"{type(self).__module__}.{type(self).__name__}",
            "platform": type(current_platform).__name__,
            "device": torch.cuda.get_device_name(),
            "device_memory_peak_allocated_bytes": max(
                getattr(self, "_inquant_lifetime_peak", 0), torch.cuda.max_memory_allocated()),
            "pool_pages": config.num_blocks,
            "pool_reserved_bytes": sum(allocation["size_bytes"] for allocation in allocations),
            "pool_storages": allocations,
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
