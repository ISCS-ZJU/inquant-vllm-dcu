"""Isolate HCU attention dispatch for the two vLLM TurboQuant baselines."""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile


RUNTIME = Path(__file__).resolve().parent / "runtime.json"
WIDTH = {"turboquant_4bit_nc": 134, "turboquant_3bit_nc": 102}
ANCHOR = "        attn_selector_config = attn_selector_config._replace(block_size=None)"
CHANGE = '''
        # Only explicitly quantized TQ layers. Keep the BF16 boundary layers native.
        if str(attn_selector_config.kv_cache_dtype).startswith("turboquant_"):
            logger.info_once("DCU TQ dispatch, previous selection %s, dtype %s",
                             selected_backend, attn_selector_config.kv_cache_dtype)
            selected_backend = AttentionBackendEnum.TURBOQUANT
'''


def _check(path, name):
    expected = json.loads(RUNTIME.read_text(encoding="utf-8"))["backend_sha256"][name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"Unexpected HCU dispatch code ({name}) at {path}")


@contextmanager
def overlay():
    """Yield a private PYTHONPATH entry for TQ subprocesses only."""
    spec = importlib.util.find_spec("vllm_hcu")
    if not spec or not spec.origin:
        raise ImportError("Cannot locate the installed vllm_hcu package")
    source = Path(spec.origin).parent
    _check(source / "platforms/hcu.py", "hcu_original")
    with tempfile.TemporaryDirectory(prefix="inquant-tq-") as tmp:
        root = Path(tmp).resolve()
        target = root / "vllm_hcu"
        shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        dispatch = target / "platforms/hcu.py"
        code = dispatch.read_text(encoding="utf-8")
        if code.count(ANCHOR) != 1:
            raise RuntimeError("Expected one HCU attention dispatch site")
        dispatch.write_bytes(code.replace(ANCHOR, ANCHOR + CHANGE).encode("utf-8"))
        _check(dispatch, "hcu_dispatch_copy")
        yield root


def verify_overlay():
    """Check the loaded module in the child, including its patched hash."""
    import vllm_hcu.platforms.hcu as hp

    loaded = Path(hp.__file__).resolve()
    if loaded != Path(os.environ["TQ_OVERLAY"]).resolve() / "vllm_hcu/platforms/hcu.py":
        raise RuntimeError(f"TQ did not load the private HCU package: {loaded}")
    _check(loaded, "hcu_dispatch_copy")


def engine_options(dtype, splits):
    if dtype not in WIDTH or splits not in (16, 32, 64, 128):
        raise ValueError(f"Unsupported TurboQuant configuration: {dtype}, splits={splits}")
    return {"kv_cache_dtype": dtype, "attention_config": {"tq_max_kv_splits_for_cuda_graph": splits}}


def validate_rank_caches(reports, args, shape, *, check_execution=True):
    """Validate every physical cache view, including the four native boundary layers."""
    heads, dim, layers = shape
    if dim != 128 or args.block_size != 64 or len(reports) != args.tensor_parallel_size:
        raise RuntimeError(f"Unexpected cache layout {shape}, {len(reports)} ranks")
    width = WIDTH[args.mode]
    for rank, report in enumerate(reports):
        rows = report["layers"]
        block = report["block_size"]
        pages = report["pool_pages"]
        reserved = report["pool_reserved_bytes"]
        if (not report["model_runner_v2"] or not report["worker"].startswith("vllm_hcu.")
                or len(rows) != layers or block not in (64, 128)
                or pages * block < args.max_model_len or reserved > args.kv_cache_memory_bytes
                or sum(row["page_bytes"] for row in rows) * pages > reserved):
            raise RuntimeError(f"Invalid HCU worker, layers or KV pool on rank {rank}")
        # The cache manager can combine two physical 64-token blocks into one.
        physical = pages * (block // 64)
        seen = set()
        for row in rows:
            index = int(re.search(r"layers\.(\d+)\.", row["name"]).group(1))
            seen.add(index)
            if index in (0, 1, layers - 2, layers - 1):
                valid = (row["shape"] == [physical, 2, 64, heads, dim]
                         and row["dtype"] == "torch.bfloat16" and row["backend"] == "FLASH_ATTN")
            else:
                valid = (row["shape"] == [physical, heads, 64, width]
                         and row["strides"][1:] == [width, heads * width, 1]
                         and row["dtype"] == "torch.uint8" and row["backend"] == "TURBOQUANT")
            if not valid or row["strides"][0] < math.prod(row["shape"][1:]):
                raise RuntimeError(f"Unexpected attention backend or view on rank {rank}: {row}")
        if seen != set(range(layers)):
            raise RuntimeError(f"Incomplete layer index set on rank {rank}")


def effective_bytes(report, mode, tokens):
    out = {}
    for label, backend, size in (("boundary_bf16", "FLASH_ATTN", 2), ("turboquant", "TURBOQUANT", 1)):
        out[label + "_view_bytes_per_block"] = sum(
            math.prod(layer["shape"][1:]) * size
            for layer in report["layers"] if layer["backend"] == backend
        )
    per_page = sum(out.values())
    out["effective_kv_bytes"] = tokens * per_page // 64
    out["active_page_capacity_bytes"] = math.ceil(tokens / 64) * per_page
    return out
