#!/usr/bin/env python3
"""Download a checkpoint and verify LFS SHA256 or the upstream Git blob ID.

The six benchmark repositories also require their pinned commits and local SHA-256 lists.
Useful on proxies which strip the Hub HEAD metadata used by snapshot_download.
Only public model files are fetched; credentials and signed redirect URLs are not logged.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

from huggingface_hub import HfApi
import requests


TURBOQUANT = Path(__file__).resolve().parents[1] / "extensions" / "vllm_v2" / "turboquant"
PINNED_REVISIONS = {
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
    "Qwen/Qwen2.5-32B-Instruct": "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd",
    "Qwen/Qwen2.5-72B-Instruct": "495f39366efef23836d0cfae4fbe635880d2be31",
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "Qwen/Qwen3-14B": "40c069824f4251a91eefaf281ebe4c544efd3e18",
    "Qwen/Qwen3-32B": "9216db5781bf21249d130ec9da846c4624c16137",
}


def frozen_checksums(repo):
    """Read the same list and validate its fingerprint exactly as verify_runtime.py does."""
    model = repo.split("/")[-1]
    config = json.loads((TURBOQUANT / "runtime.json").read_bytes())
    path = TURBOQUANT / "checksums" / f"{model}.sha256"
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != config["models"][model]["manifest_sha256"]:
        raise ValueError(f"Checksum list differs from runtime.json: {path}")
    expected = {}
    for line in data.decode("utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        if Path(name).name != name or name in expected:
            raise ValueError(f"Invalid or duplicate checkpoint filename: {name}")
        expected[name] = digest
    if not expected:
        raise ValueError(f"Empty checksum list: {path}")
    return expected


def select_files(info, expected):
    if not expected:
        return [f for f in info.siblings if f.rfilename.endswith((".safetensors", ".json", ".txt", ".model"))]
    files = {}
    for item in info.siblings:
        name = item.rfilename
        if name not in expected:
            continue
        if name in files:
            raise ValueError(f"Duplicate Hub file: {name}")
        if item.lfs and item.lfs.sha256 != expected[name]:
            raise ValueError(f"Frozen SHA-256 mismatch for {name} in LFS metadata")
        files[name] = item
    missing = expected.keys() - files.keys()
    if missing:
        raise ValueError("Missing required Hub files: " + ", ".join(sorted(missing)))
    return [files[name] for name in expected]


def verified_digest(path, item, expected=None):
    """Return the manifest SHA-256 only if the file matches this Hub object."""
    if not path.is_file() or path.stat().st_size != item.size:
        return None
    h = hashlib.sha256()
    if not item.lfs:
        blob = hashlib.sha1(usedforsecurity=False)
        blob.update(f"blob {item.size}\0".encode("ascii"))
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            h.update(chunk)
            if not item.lfs:
                blob.update(chunk)
    matches = h.hexdigest() == item.lfs.sha256 if item.lfs else blob.hexdigest() == item.blob_id
    if not matches:
        return None
    if expected is not None and h.hexdigest() != expected:
        raise RuntimeError(f"Frozen SHA-256 mismatch for {item.rfilename}")
    return h.hexdigest()


def partial_path(path, item):
    # Only resume transfers of the same content, including across revisions.
    identity = item.lfs.sha256 if item.lfs else getattr(item, "blob_id", None)
    if (not identity or len(identity) != (64 if item.lfs else 40)
            or any(c not in "0123456789abcdef" for c in identity)):
        raise ValueError(f"Missing or invalid Hub content ID for {item.rfilename}")
    # Bound the suffix on Windows. Promotion always verifies the full ID.
    return path.with_name(f"{path.name}.{identity[:24]}.partial")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--revision", help="Defaults to the pinned benchmark commit, or main for other repositories")
    p.add_argument("--destination", help="Defaults to models/<repository name>")
    p.add_argument("--manifest", default="results/model_manifest.json")
    p.add_argument("--aria2", action="store_true", help="Use installed aria2 for parallel ranged transfers")
    args = p.parse_args()
    args.repo = next((name for name in PINNED_REVISIONS if name.lower() == args.repo.lower()), args.repo)
    pinned = PINNED_REVISIONS.get(args.repo)
    if pinned and args.revision not in (None, pinned):
        p.error(f"{args.repo} requires --revision {pinned} or omit --revision")
    expected = frozen_checksums(args.repo) if pinned else {}
    info = HfApi().model_info(args.repo, revision=args.revision or pinned or "main", files_metadata=True)
    if pinned and (info.sha != pinned or info.id != args.repo):
        raise ValueError(f"Hub response differs from {args.repo}@{pinned}")
    selected = select_files(info, expected)
    if not selected:
        raise ValueError(f"No model files found for {args.repo}")
    root = Path(args.destination or f"models/{args.repo.split('/')[-1]}")
    if Path(args.manifest).resolve() in {(root / f.rfilename).resolve() for f in selected}:
        p.error("--manifest must not overwrite a checkpoint file")
    root.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"repo": args.repo, "revision": info.sha, "bytes": sum(f.size for f in selected), "files": len(selected)}), flush=True)
    if args.aria2:
        if not shutil.which("aria2c"):
            raise RuntimeError("aria2c is not installed")
        entries = []
        for item in selected:
            path = root / item.rfilename
            # Small Git objects go through the pinned Hub URL and blob check below.
            if not item.lfs or (path.exists() and path.stat().st_size == item.size):
                continue
            partial = partial_path(path, item)
            if partial.exists() and partial.stat().st_size >= item.size:
                continue
            urls = f"https://huggingface.co/{args.repo}/resolve/{info.sha}/{item.rfilename}?download=true"
            if not pinned:
                urls = f"https://modelscope.cn/models/{args.repo}/resolve/master/{item.rfilename}\t" + urls
            entries.append(urls + f"\n dir={path.parent}\n out={partial.name}\n checksum=sha-256={item.lfs.sha256}\n")
        transfers = Path(args.manifest).parent / "model_download.aria2.txt"
        transfers.parent.mkdir(parents=True, exist_ok=True)
        transfers.write_text("\n".join(entries), encoding="utf-8")
        if entries:
            subprocess.run(["aria2c", "--continue=true", "--max-connection-per-server=16", "--split=16",
                            "--min-split-size=16M", "--max-concurrent-downloads=4", "--file-allocation=none",
                            "--check-integrity=true", "--auto-file-renaming=false", "--allow-overwrite=false",
                            "--console-log-level=warn", "--summary-interval=30", "--download-result=hide",
                            "--input-file=" + str(transfers)], check=True)

    def download(item):
        path = root / item.rfilename
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = partial_path(path, item)
        required = expected.get(item.rfilename)
        digest = verified_digest(path, item, required)
        if digest:
            print("verified existing " + item.rfilename, flush=True)
            return {"file": item.rfilename, "bytes": item.size, "sha256": digest}
        digest = verified_digest(partial, item, required)
        if digest:
            partial.replace(path)
            print("verified " + item.rfilename, flush=True)
            return {"file": item.rfilename, "bytes": item.size, "sha256": digest}
        for attempt in range(5):
            offset = partial.stat().st_size if partial.exists() else 0
            if offset >= item.size:
                offset = 0  # An invalid complete file must be fetched again from byte zero.
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            try:
                url = f"https://huggingface.co/{args.repo}/resolve/{info.sha}/{item.rfilename}?download=true"
                with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
                    response.raise_for_status()
                    if response.status_code != 206:
                        offset = 0
                    else:
                        if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                            raise ValueError("Unexpected resume range")
                    last_report = offset
                    with partial.open("ab" if offset else "wb") as target:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                target.write(chunk)
                                offset += len(chunk)
                                if offset - last_report >= 512 * 1024 * 1024:
                                    print(f"{item.rfilename}: {offset}/{item.size}", flush=True)
                                    last_report = offset
                digest = verified_digest(partial, item, required)
                if not digest:
                    raise ValueError("Checkpoint size or content ID mismatch")
                partial.replace(path)
                print("verified " + item.rfilename, flush=True)
                return {"file": item.rfilename, "bytes": item.size, "sha256": digest}
            except (requests.RequestException, ValueError) as error:
                print(f"Retry {attempt + 1}: {item.rfilename}: {type(error).__name__}", flush=True)
                if attempt == 4:
                    raise RuntimeError(f"Cannot download/verify {item.rfilename}") from None
                time.sleep(min(2 ** attempt, 8))

    with ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(download, selected))
    manifest = {"repo": args.repo, "revision": info.sha, "local_path": str(root), "files": files}
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (root / "inquant_download_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("DOWNLOAD_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
