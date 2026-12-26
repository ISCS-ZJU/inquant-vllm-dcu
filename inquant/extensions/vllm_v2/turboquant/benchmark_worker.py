"""Observe one decode launch during warmup and restore the launcher immediately."""
from inquant_vllm_v2.report import MemoryReporter
from check_tensor_parallel import TensorParallelReporter


class BenchmarkReporter(TensorParallelReporter):
    def inquant_v2_report(self):
        data = MemoryReporter.inquant_v2_report(self)
        context = self.vllm_config.compilation_config.static_forward_context
        tq, iq = [], []
        for row in data["layers"]:
            impl = context[row["name"]].impl
            if row["backend"] == "TURBOQUANT":
                tq.append(impl.max_num_kv_splits)
            if row["backend"] == "CUSTOM":
                iq.append([impl.state.tile, impl.state.seal_batch_pages])
        if not (iq or tq):
            return data
        if not hasattr(self, "_probe_armed"):
            self._probe_armed = True
            if tq:
                import vllm.v1.attention.ops.triton_turboquant_decode as mod
                attr = "_tq_decode_stage1"
            else:
                import inquant.paged_kv.kernels as mod
                attr = "_paged_partials"
            original = getattr(mod, attr)
            worker = self

            class LaunchOnce:
                def __getitem__(self, grid):
                    setattr(mod, attr, original)

                    def run(*a, **kw):
                        values = dict(grid=list(grid), restored=getattr(mod, attr) is original)
                        if tq:
                            values.update(splits=kw["NUM_KV_SPLITS"], tile=kw["BLOCK_KV"],
                                          bits=kw["MSE_BITS"], value_bits=kw["VQB"],
                                          nc=kw["NORM_CORRECTION"], workspace=list(a[5].shape))
                        else:
                            # Bind the actual warmup call by kernel parameter name.
                            # Triton launch options (e.g. num_warps) are not kernel parameters.
                            signature = original.signature
                            named = {k: v for k, v in kw.items() if k in signature.parameters}
                            args = signature.bind(*a, **named).arguments
                            values.update(tile=args["TILE"], pages=args["N_PAGES"],
                                          workspace=list(args["PARTIAL"].shape))
                        result = original[grid](*a, **kw)
                        worker._probe_launch = values
                        print("WARM_LAUNCH", values, flush=True)
                        return result
                    return run

            setattr(mod, attr, LaunchOnce())
        data["launch_probe"] = dict(tq=tq, iq=iq, warm_launch=getattr(self, "_probe_launch", None))
        return data
