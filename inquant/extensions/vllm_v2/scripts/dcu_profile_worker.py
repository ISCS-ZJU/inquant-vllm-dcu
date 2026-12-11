"""Attach temporary PyTorch trace ranges to one eager Runner V2 request."""
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from check_tensor_parallel import TensorParallelReporter


RANGE_PREFIX = "inquant-dcu"


class ProfileReporter(TensorParallelReporter):
    def inquant_profile_start(self, mode):
        if getattr(self, "_inquant_trace", None) is not None:
            raise RuntimeError("A Worker profile is already active")
        runner = self.model_runner
        phase = None
        decode_steps = 0
        execute_model = runner.execute_model

        @wraps(execute_model)
        def execute(scheduler_output, *args, **kwargs):
            nonlocal phase, decode_steps
            tokens = scheduler_output.total_num_scheduled_tokens
            if tokens == 0:
                return execute_model(scheduler_output, *args, **kwargs)
            if tokens > 1:
                phase = "prefill"
            else:
                # 固定的 32703-token 输入在第一个 decode step 达到封页边界。
                phase = "decode_first" if decode_steps == 0 else "decode"
                decode_steps += 1
            try:
                with record_function(f"{RANGE_PREFIX}/{phase}/runner"):
                    return execute_model(scheduler_output, *args, **kwargs)
            finally:
                phase = None

        with ExitStack() as hooks:
            def annotate(owner, attr, stage):
                original = getattr(owner, attr)

                @wraps(original)
                def traced(*args, **kwargs):
                    if phase is None:
                        return original(*args, **kwargs)
                    with record_function(f"{RANGE_PREFIX}/{phase}/{stage}"):
                        return original(*args, **kwargs)

                hooks.enter_context(patch.object(owner, attr, traced))

            hooks.enter_context(patch.object(runner, "execute_model", execute))
            if self.vllm_config.parallel_config.tensor_parallel_size > 1:
                from vllm.distributed.parallel_state import get_tp_group

                # 在 TP 通信组标记调用，保留底层 RCCL 或自定义归约的原有路径。
                group = get_tp_group()
                for name in ("all_reduce", "all_gather", "reduce_scatter"):
                    annotate(group, name, "communication")
            if mode == "bf16":
                context = self.vllm_config.compilation_config.static_forward_context
                for group in runner.kv_cache_config.kv_cache_groups:
                    for name in group.layer_names:
                        impl = context[name].impl
                        annotate(impl, "forward", "attention")
                        if getattr(impl, "do_kv_cache_update", None) is not None:
                            annotate(impl, "do_kv_cache_update", "native_kv_update")
            else:
                from inquant.paged_kv import layout, packing
                from inquant import triton_selection
                from inquant_vllm_v2 import backend, paged_attention

                annotate(backend.InQuantMetadataBuilder, "build", "metadata")
                annotate(paged_attention.PagedAttention, "forward", "attention_total")
                annotate(paged_attention, "prefill_attention", "attention")
                annotate(paged_attention.PagedAttention, "_decode", "attention")
                annotate(paged_attention.PagedAttention, "_seal", "seal")
                annotate(layout, "quantize", "quant_k")
                annotate(layout, "quantize_borrow_candidates", "quant_k")
                annotate(triton_selection, "reuse_map", "donor")
                annotate(layout, "quantize_values", "quant_v")
                annotate(packing, "quantize_v2", "quant_v")
                annotate(packing, "write_codec_pages", "write_pages")
            torch.cuda.synchronize()
            profiler = hooks.enter_context(profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]))
            self._inquant_trace = profiler, hooks.pop_all()

    def inquant_profile_stop(self, output):
        profiler, hooks = self._inquant_trace
        self._inquant_trace = None
        with hooks:
            # 只在请求边界同步，保留子阶段原有的异步提交和等待关系。
            torch.cuda.synchronize()
        path = Path(output)
        rank = 0
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            rank = torch.distributed.get_rank()
            # Worker 并行导出，按 rank 区分文件，避免覆盖同一份采样结果。
            path = path.with_name(f"{path.name.removesuffix('.json.gz')}.rank{rank}.json.gz")
        temp = path.with_name(f"{path.stem}.partial.json.gz")
        profiler.export_chrome_trace(str(temp))
        temp.replace(path)
        return {"rank": rank, "path": str(path)}
