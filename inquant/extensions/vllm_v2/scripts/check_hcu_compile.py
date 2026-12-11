"""Compile the InQuant K4/V2 kernels for HCU without launching them."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path

import triton
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler.compiler import make_backend
from triton.compiler.errors import CompilationError

from inquant.paged_kv.kernels import _paged_partials, _reduce_partials
from inquant.paged_kv.layout import PageLayout
from inquant.paged_kv.packing import _write_pages
from inquant.triton_selection import _select
from dcu_check_result import checks_passed, record_check


ERROR_KINDS = (
    (CompilationError, "compile_failure"),
    (OSError, "toolchain_io_failure"),
    (ValueError, "invalid_value"),
    (RuntimeError, "runtime_failure"),
)


def kernel_cases(value_group_size=64):
    yield (_select, {"SALIENCY": "*fp32", "ERROR": "*fp32",
                     "SOURCES": "*i64", "DONORS": "*i64"},
           {"COUNT": 16, "USE_ERROR": True}, {})

    for block in (64, 128, 256):
        layout = PageLayout(block, 4, value_group_size=value_group_size)
        offsets = layout.offsets
        payload_offsets = dict(zip(
            ("KS", "KM", "KP", "VP", "VS", "VO"),
            (offsets[k] for k in ("key_scales", "key_map", "key_padding",
                                 "value_payload", "value_scales", "value_offsets")),
        ))
        for layers_per_stride in (1, 2):
            stride = layout.page_bytes * layers_per_stride
            layout_constants = {"H": layout.heads, "B": block, "PAGE_STRIDE": stride}
            details = {"block": block, "page_stride_bytes": stride, "value_group_size": value_group_size}
            yield (_write_pages,
                   {"K": "*u8", "KS": "*fp32", "KP": "*fp32", "SOURCE": "*u8",
                    "DONOR": "*u8", "V": "*u8", "VS": "*fp16", "VO": "*fp16",
                    "POOL": "*u8", "IDS": "*i32"},
                   {**layout_constants, **{"O" + k: v for k, v in payload_offsets.items()}, "TILE": 2048,
                    "PAIRS": 16, "V_GROUPS": layout.value_groups},
                   details)

            for tile in (16, 32, 64):
                yield (_paged_partials,
                       {"Q": "*bf16", "CACHE": "*u8", "BLOCKS": "*i32", "DENSE": "*bf16",
                        "PARTIAL": "*fp32", "N_PAGES": "i32", "TAIL_T": "i32", "SINK_T": "i32",
                        "PARTITIONS": "i32"},
                       {**layout_constants, **payload_offsets, "SCALE": 128**-0.5, "GROUPS": 7, "SINK_SLOTS": 4,
                        "TILE": tile, "Q_TILE": 16, "PRECISION": "ieee", "V_GROUP_SIZE": value_group_size},
                       {**details, "tile": tile, "input_precision": "ieee"})

    # 32,703-token prompt: the first decode fills the tail and reduces 511
    # partitions in 512 lanes, and the next decode uses all 512 lanes.
    for parts in (1, 2, 511, 512):
        block_parts = triton.next_power_of_2(parts)
        yield (_reduce_partials, {"PARTIAL": "*fp32", "OUTPUT": "*bf16"},
               {"PARTITIONS": parts, "D": 128, "BLOCK_PARTITIONS": block_parts, "OUTPUT_TILE": 32},
               {"partitions": parts, "block_partitions": block_parts})


def compile_kernel(fn, parameters, constants, target, backend, stage):
    signature = parameters | dict.fromkeys(constants, "constexpr")
    source = ASTSource(fn, signature, constexprs=constants)
    if stage == "hsaco":
        compiled = triton.compile(source, target=target, options={"num_warps": 4})
        binary = compiled.asm["hsaco"]
        if not binary.startswith(b"\x7fELF"):
            raise ValueError("Expected an ELF code object from the HCU compiler")
        return len(binary)

    # The full compile hashes the external AICC toolchain before running any IR passes.
    options = backend.parse_options({"num_warps": 4})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    module = source.make_ir(
        target, options, backend.get_codegen_implementation(options),
        backend.get_module_map(), context,
    )
    stages = {}
    backend.add_stages(stages, options, source.language)
    metadata = {"target": target, **vars(options)}
    for name in ("ttir", "ttgir", "llir"):
        module = stages[name](module, metadata)
        if name == stage:
            return len(str(module).encode())
    raise ValueError(f"Unknown offline stage: {stage}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", nargs="+", default=["gfx936", "gfx938"])
    parser.add_argument("--stage", choices=["ttgir", "llir", "hsaco"], default="ttgir",
                        help="Stop after GPU IR, LLVM IR, or the final HSACO binary")
    parser.add_argument("--value-group-size", type=int, choices=(32, 64), default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for arch in args.arch:
        backend = None
        with record_check(rows, ERROR_KINDS, arch=arch, kernel="compiler_setup"):
            target = GPUTarget("hcu", arch, 64)
            backend = make_backend(target)
        print(json.dumps(rows[-1]), flush=True)
        if backend is None:
            continue
        for fn, parameters, constants, details in kernel_cases(args.value_group_size):
            with record_check(rows, ERROR_KINDS, arch=arch, kernel=fn.__name__, **details) as row:
                row["artifact_bytes"] = compile_kernel(
                    fn, parameters, constants, target, backend, args.stage
                )
            print(json.dumps(row), flush=True)

    passed = checks_passed(rows)
    report = {"triton": version("triton"), "rocm_path": os.environ.get("ROCM_PATH"),
              "stage": args.stage, "passed": passed, "checks": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
