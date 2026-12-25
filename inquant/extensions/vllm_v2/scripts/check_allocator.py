"""Exercise the installed HCU allocation contract without model weights."""
import argparse
import ast
from dataclasses import asdict
from email.parser import BytesParser
from importlib.metadata import version
from inspect import signature
import json
import os
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile


def inspect_source(read_source):
    paths = {
        "allocator": "vllm/v1/worker/gpu/attn_utils.py",
        "spec": "vllm/v1/kv_cache_interface.py",
        "attention": "vllm/v1/attention/backend.py",
        "planning": "vllm/v1/core/kv_cache_utils.py",
    }

    def fields(source, class_name):
        target = next((node for node in source.body if isinstance(node, ast.ClassDef)
                       and node.name == class_name), None)
        if target is None:
            return None
        return [node.target.id for node in target.body
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)]

    sources = {name: ast.parse(read_source(path), filename=path) for name, path in paths.items()}
    init = next((node for node in sources["allocator"].body if isinstance(node, ast.FunctionDef)
                 and node.name == "init_kv_cache"), None)
    planner_calls = [
        {"line": node.lineno, "keywords": [kw.arg for kw in node.keywords]}
        for node in ast.walk(sources["planning"])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "KVCacheTensor"
    ]
    return {
        "allocator_parameters": None if init is None else ast.unparse(init.args),
        "customize_spec_call_in_runner": any(
            isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "customize_spec" for node in ast.walk(sources["allocator"])
        ),
        "cache_tensor_fields": fields(sources["spec"], "KVCacheTensor"),
        "attention_spec_fields": fields(sources["spec"], "AttentionSpec"),
        "attention_metadata_fields": fields(sources["attention"], "CommonAttentionMetadata"),
        "cache_tensor_planner_calls": sorted(planner_calls, key=lambda row: row["line"]),
    }


def inspect_runtime(path):
    if path.is_dir():
        return {"source": str(path.resolve()), **inspect_source(lambda name: (path / name).read_bytes())}
    with ZipFile(path) as wheel:
        metadata_name = next(name for name in wheel.namelist() if name.endswith(".dist-info/METADATA"))
        metadata = BytesParser().parsebytes(wheel.read(metadata_name))
        return {"source": str(path.resolve()), "distribution": metadata["Name"],
                "version": metadata["Version"], **inspect_source(wheel.read)}


def check_allocator(value_group_size=64):
    import torch
    from vllm.platforms import current_platform
    from vllm.plugins import load_general_plugins

    runtime = {"platform": type(current_platform).__name__, "torch": torch.__version__,
               "vllm": version("vllm")}
    from vllm_hcu.compatibility import ensure_vllm_compatible

    if not type(current_platform).__module__.startswith("vllm_hcu."):
        raise RuntimeError(f"Expected HCU platform, got {current_platform!r}")
    compatible = ensure_vllm_compatible()
    lock = json.loads((Path(__file__).resolve().parents[1] / "runtime-lock.json").read_text(encoding="utf-8"))
    if (compatible.upstream_sha != lock["community_vllm"]
            or compatible.opendas_sha != lock["opendas_vllm"]):
        raise RuntimeError(f"Unexpected HCU integration baseline: {compatible.detail()}")
    runtime.update(asdict(compatible))
    runtime["torch_hip"] = torch.version.hip
    runtime["dtk_version"] = os.getenv("DTK_VERSION")
    runtime["rocm_path"] = os.getenv("ROCM_PATH")

    os.environ["INQUANT_V2_VALUE_GROUP_SIZE"] = str(value_group_size)
    load_general_plugins()

    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.kv_cache_interface import FullAttentionSpec
    from inquant_vllm_v2.backend import InQuantBackend

    assert AttentionBackendEnum.CUSTOM.get_class() is InQuantBackend
    b, h, d = 64, 4, 128
    spec = FullAttentionSpec(block_size=b, num_kv_heads=h, head_size=d, dtype=torch.bfloat16)
    packed = InQuantBackend.customize_spec(spec)
    assert spec.page_size_bytes == 131_072
    assert packed.page_size_bytes == {32: 32_000, 64: 29_952}[value_group_size]
    assert FullAttentionSpec.merge([packed, packed]) == packed
    page = packed.page_size_bytes
    count = 7
    raw = torch.zeros(count * page * 2, dtype=torch.int8)
    from vllm_hcu.v1.kv_cache import _reshape_modern_packed_cache
    from vllm.v1.worker.gpu import model_runner

    params = list(signature(model_runner.init_kv_cache).parameters)
    runtime["allocator_parameters"] = params
    runtime["hcu_packed_allocator_contract"] = "attn_backends" if "attn_backends" in params else "vllm_config"
    descriptors = [SimpleNamespace(block_stride=page * 2, offset=offset) for offset in (0, page)]
    first, second = (
        _reshape_modern_packed_cache(raw, descriptor, packed, InQuantBackend, count, "auto")
        for descriptor in descriptors
    )

    assert first.dtype == torch.uint8
    assert first.shape == (count, 1, 1, page)
    assert first.stride(0) == page * 2
    block_pool = BlockPool(count, enable_caching=False, hash_block_size=b)
    blocks = block_pool.get_new_blocks(count - 1)
    physical_id = blocks[0].block_id
    first[physical_id, 0, 0].fill_(0xAB)
    assert (second == 0).all()
    block_pool.free_blocks([blocks[0]])
    assert block_pool.get_new_blocks(1)[0].block_id == physical_id
    return {
        "runtime": runtime, "value_group_size": value_group_size,
        "bf16_page_bytes": spec.page_size_bytes, "packed_page_bytes": page,
        "shape": list(first.shape), "stride": first.stride(0), "physical_id_reused": physical_id,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("dcu",), default="dcu")
    parser.add_argument("--value-group-size", type=int, choices=(32, 64), default=64)
    parser.add_argument("--inspect-runtime", type=Path,
                        help="Inspect the Python ABI of a vLLM wheel or source checkout without importing it")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = (inspect_runtime(args.inspect_runtime) if args.inspect_runtime
              else check_allocator(args.value_group_size))
    result = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")
