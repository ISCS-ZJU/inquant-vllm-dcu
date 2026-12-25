"""Compile representative K4/V2 kernels to Triton GPU IR on a CPU-only host.

The stock Linux Triton wheel supports a CUDA target without a device. Use
check_hcu_compile.py and check_operators.py for HCU compilation and execution.
"""

from pathlib import Path
import sys

from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import make_backend

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extensions/vllm_v2/scripts"))
from check_hcu_compile import compile_kernel, kernel_cases


def main():
    target = GPUTarget("cuda", 80, 32)
    backend = make_backend(target)
    compiled = set()
    for group in (32, 64):
        for fn, parameters, constants, details in kernel_cases(group):
            if details.get("block", 64) != 64:
                continue
            case = (fn.__name__, tuple(constants.items()))
            if case in compiled:
                continue
            size = compile_kernel(fn, parameters, constants, target, backend, "ttgir")
            if not size:
                raise RuntimeError(f"Empty IR for {fn.__name__} {details}")
            compiled.add(case)
    names = {name for name, _ in compiled}
    missing = {"_select", "_write_pages", "_paged_partials", "_reduce_partials",
               "_pack_key_candidate", "reconstruct", "_quantize_v2", "_write_adaptive_keys"} - names
    if missing:
        raise RuntimeError(f"Missing offline kernel checks: {sorted(missing)}")
    print(f"Compiled {len(compiled)} specializations to TTGIR: {', '.join(sorted(names))}")


if __name__ == "__main__":
    main()
