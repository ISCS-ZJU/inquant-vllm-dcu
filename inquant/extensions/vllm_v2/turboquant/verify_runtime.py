"""Verify the checkout, installed InQuant modules and DCU runtime used for 32K tests."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
EXTENSION = HERE.parent
BENCHMARK_SCRIPTS = {
    "arm.py", "benchmark_results.py", "benchmark_worker.py", "run_32k.py", "turboquant.py", "verify_runtime.py",
}
BENCHMARK_MODULES = {
    "inquant/__init__.py", "inquant/codec.py", "inquant/value_codec.py",
    "inquant/triton_attention.py", "inquant/triton_selection.py",
    "inquant/paged_kv/__init__.py", "inquant/paged_kv/_fused_key_codec.py",
    "inquant/paged_kv/_k_reconstruction.py", "inquant/paged_kv/kernels.py",
    "inquant/paged_kv/layout.py", "inquant/paged_kv/packing.py",
    "inquant_vllm_v2/__init__.py", "inquant_vllm_v2/backend.py",
    "inquant_vllm_v2/paged_attention.py", "inquant_vllm_v2/report.py",
}
SOURCES = {
    "inquant": EXTENSION.parents[1] / "src" / "inquant",
    "inquant_vllm_v2": EXTENSION / "src" / "inquant_vllm_v2",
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
        raise ValueError(f"Source file differs from runtime.json: {path}")
    return raw


def benchmark_identity(config):
    """Identify the frozen 32K program and settings separately from the installed build."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def verify_benchmark(config):
    modules = config.get("modules_sha256")
    if not isinstance(modules, dict) or modules.keys() != BENCHMARK_MODULES:
        raise ValueError("Expected the complete 32K benchmark module manifest in runtime.json")
    manifest = config.get("benchmark_scripts_sha256")
    if not isinstance(manifest, dict) or manifest.keys() != BENCHMARK_SCRIPTS:
        raise ValueError("Expected the complete 32K benchmark script manifest in runtime.json")
    for name, expected in manifest.items():
        source_bytes(HERE / name, expected)
    return benchmark_identity(config)


def verify_source(config, installed=False):
    benchmark = verify_benchmark(config)
    if set(config["scripts_sha256"]) != {"run_validation.py", "check_tensor_parallel.py", "compare_validation.py"}:
        raise ValueError("Expected the complete shared script manifest in runtime.json")
    for name, expected in config["scripts_sha256"].items():
        source_bytes(EXTENSION / "scripts" / name, expected)
    for name, expected in config["modules_sha256"].items():
        package, relative = name.split("/", 1)
        path = SOURCES[package] / relative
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
                if top == package:
                    source_bytes(Path(spec.origin).parent / relative, expected)
    print("InQuant_DCU benchmark sources verified", benchmark)
    return benchmark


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


def verify_prompts(model, weights, runtime, verifier):
    """Check the effective template and each passkey against the frozen 32K inputs."""
    family = "qwen3" if model.startswith("Qwen3-") else "qwen2"
    if verifier.config["model_type"] != family:
        raise ValueError(f"Wrong model family for {model}")
    if family == "qwen3":
        embedded = json.loads((weights / "tokenizer_config.json").read_bytes())["chat_template"]
        if verifier.tokenizer.get_chat_template() != embedded:
            raise ValueError("Effective chat template differs from the frozen Qwen3 template")
    for key, digest in runtime["prompt_sha256"][family].items():
        if verifier.prompt_hash(32640, int(key)) != digest:
            raise ValueError(f"Frozen prompt mismatch for {model}, passkey {key}")


def main():
    cfg = json.loads((HERE / "runtime.json").read_text(encoding="utf8"))
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--installed", action="store_true", help="check the installed vLLM plugin and all InQuant modules")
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
            sys.path.insert(0, str(EXTENSION / "scripts"))
            from compare_validation import PasskeyVerifier
            verify_prompts(model, args.weights, cfg, PasskeyVerifier(args.weights))
            print(f"Matched {len(lines)} checkpoint files for {model}")
    if args.dcu:
        verify_dcu(cfg)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError) as error:
        sys.exit(str(error))
