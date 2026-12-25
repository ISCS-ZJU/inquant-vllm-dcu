"""Verify the DCU stack and prepare a private directory of operators for one run."""
from contextlib import contextmanager
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
import tempfile


HERE = Path(__file__).resolve().parent
EXTENSION = HERE.parent
SOURCES = {
    "inquant": EXTENSION.parents[1] / "src" / "inquant",
    "inquant_vllm_v2": EXTENSION / "src" / "inquant_vllm_v2",
}
OPERATORS = {
    "inquant/paged_kv/_trial_fused_key_codec.py",
    "inquant/paged_kv/_trial_k_reconstruction.py",
    "inquant/paged_kv/kernels.py",
    "inquant/paged_kv/packing.py",
    "inquant/paged_kv/layout.py",
    "inquant_vllm_v2/paged_attention.py",
}


def check_file(path, expected):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    if hasher.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def source_bytes(path, digest):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Source file differs from the benchmark manifest: {path}")
    return raw


def verify_source(config, installed=False):
    for name, expected in config["scripts_sha256"].items():
        source_bytes(EXTENSION / "scripts" / name, expected)
    for name, expected in config["modules_sha256"].items():
        package, relative = name.split("/", 1)
        path = HERE / "ops" / Path(name).name if name in OPERATORS else SOURCES[package] / relative
        source_bytes(path, expected)
    if installed:
        entries = list(importlib.metadata.entry_points(group="vllm.general_plugins", name="inquant_v2"))
        if len(entries) != 1 or entries[0].value != "inquant_vllm_v2:register" or not callable(entries[0].load()):
            raise ValueError("Expected one installed inquant_v2 plugin")
        for package in SOURCES:
            spec = importlib.util.find_spec(package)
            if not spec or not spec.origin:
                raise ImportError(f"Missing {package}")
            for name, expected in config["modules_sha256"].items():
                top, relative = name.split("/", 1)
                if top == package and name not in OPERATORS:
                    source_bytes(Path(spec.origin).parent / relative, expected)
    print("InQuant_DCU benchmark sources verified")


@contextmanager
def operators(config):
    """Combine shared modules with the measured Triton operators for the IQ child only."""
    with tempfile.TemporaryDirectory(prefix="inquant-ops-") as tmp:
        root = Path(tmp).resolve()
        for name, expected in config["modules_sha256"].items():
            top, relative = name.split("/", 1)
            source = HERE / "ops" / Path(name).name if name in OPERATORS else SOURCES[top] / relative
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source_bytes(source, expected))
        yield root


def verify_dcu(config):
    for name in ("torch", "triton", "vllm", "vllm_hcu"):
        actual = importlib.metadata.version(name)
        if actual != config["environment"][name]:
            raise ValueError(f"{name} version differs from the measured environment: {actual}")
    for key, relative in {
        "turboquant_attn.py": "vllm/v1/attention/backends/turboquant_attn.py",
        "triton_turboquant_decode.py": "vllm/v1/attention/ops/triton_turboquant_decode.py",
        "triton_turboquant_store.py": "vllm/v1/attention/ops/triton_turboquant_store.py",
        "hcu_original": "vllm_hcu/platforms/hcu.py",
    }.items():
        package, inner = relative.split("/", 1)
        spec = importlib.util.find_spec(package)
        if spec is None or not spec.origin:
            raise ValueError(f"Cannot find {package}")
        check_file(Path(spec.origin).parent / inner, config["backend_sha256"][key])
    import torch
    if not torch.cuda.is_available() or not torch.version.hip:
        raise ValueError("A HIP device must be visible")
    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, "gcnArchName", "").split(":")[0]
    if arch and arch != config["environment"]["architecture"]:
        raise ValueError(f"Unexpected HIP architecture {arch}")
    print("DCU software and backend files match. Visible device:", props.name, arch)


def main():
    cfg = json.loads((HERE / "runtime.json").read_text(encoding="utf8"))
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--installed", action="store_true", help="check the installed vLLM plugin and shared modules")
    cli.add_argument("--dcu", action="store_true", help="also check installed package, DCU software and device")
    cli.add_argument("--model", choices=sorted(cfg["models"]))
    cli.add_argument("--weights", type=Path, help="local checkpoint directory")
    args = cli.parse_args()
    if bool(args.model) != bool(args.weights):
        cli.error("--model and --weights must be supplied together")
    verify_source(cfg, args.installed or args.dcu)
    for model, info in cfg["models"].items():
        manifest = HERE / "checksums" / f"{model}.sha256"
        source_bytes(manifest, info["manifest_sha256"])
        if args.model == model:
            lines = manifest.read_text(encoding="utf8").splitlines()
            for line in lines:
                expected, name = line.split(maxsplit=1)
                if Path(name).name != name:
                    raise ValueError(f"Expected a checkpoint filename, got {name!r}")
                check_file(args.weights / name, expected)
            print(f"Matched {len(lines)} checkpoint files for {model}")
    if args.dcu:
        verify_dcu(cfg)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError) as error:
        sys.exit(str(error))
