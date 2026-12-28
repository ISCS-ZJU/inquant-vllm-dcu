"""Exercise checkpoint identity checks with a local Hub substitute."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def downloader(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import download_model

    monkeypatch.setattr(sys, "argv", ["download_model.py", "--repo", "example/model", "--destination", str(tmp_path),
                                     "--manifest", str(tmp_path / "manifest.json")])
    monkeypatch.setattr(download_model.time, "sleep", lambda s: None)
    return download_model


def object_info(data, lfs=False):
    blob_id = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
    return SimpleNamespace(rfilename="config.json", size=len(data), blob_id=blob_id,
                           lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if lfs else None)


class Response:
    status_code = 200

    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield self.body


@pytest.mark.parametrize("stale", ["existing", "old_partial", "corrupt_partial", "lfs"])
def test_same_size_old_or_partial_checkpoint_is_not_reused(stale, tmp_path, downloader, monkeypatch):
    new, old = b'{"layers":24}', b'{"layers":12}'
    item = object_info(new, lfs=stale == "lfs")
    path = tmp_path / item.rfilename
    incoming = downloader.partial_path(path, item)
    previous = downloader.partial_path(path, object_info(old))
    assert previous != incoming
    {"existing": path, "old_partial": previous, "corrupt_partial": incoming, "lfs": path}[stale].write_bytes(old)
    info = SimpleNamespace(sha="d" * 40, siblings=[item])
    monkeypatch.setattr(downloader, "HfApi", lambda: SimpleNamespace(model_info=lambda *a, **kw: info))
    calls = []

    def get(url, headers, **kwargs):
        assert info.sha in url and not headers
        calls.append(url)
        return Response(new)

    monkeypatch.setattr(downloader.requests, "get", get)
    downloader.main()
    downloader.main()
    assert path.read_bytes() == new and len(calls) == 1
    manifest = json.loads((tmp_path / "manifest.json").read_bytes())
    assert manifest["revision"] == info.sha
    assert manifest["files"][0]["sha256"] == hashlib.sha256(new).hexdigest()


def test_wrong_blob_is_never_promoted_or_manifested(tmp_path, downloader, monkeypatch):
    item = object_info(b"new")
    info = SimpleNamespace(sha="d" * 40, siblings=[item])
    path = tmp_path / item.rfilename
    path.write_bytes(b"old")
    monkeypatch.setattr(downloader, "HfApi", lambda: SimpleNamespace(model_info=lambda *a, **kw: info))
    monkeypatch.setattr(downloader.requests, "get", lambda *a, **kw: Response(b"bad"))
    with pytest.raises(RuntimeError, match="Cannot download"):
        downloader.main()
    assert path.read_bytes() == b"old"
    assert not (tmp_path / "manifest.json").exists()


MODELS = {
    "Qwen/Qwen2.5-7B-Instruct": 8,
    "Qwen/Qwen2.5-32B-Instruct": 25,
    "Qwen/Qwen2.5-72B-Instruct": 45,
    "Qwen/Qwen3-8B": 13,
    "Qwen/Qwen3-14B": 16,
    "Qwen/Qwen3-32B": 25,
}


def fake_checkpoint(downloader, tmp_path, monkeypatch, repo="Qwen/Qwen3-8B"):
    # Keep the real filenames, replace only the large bodies and their checksums.
    assert downloader.PINNED_REVISIONS.keys() == MODELS.keys()
    names = downloader.frozen_checksums(repo)
    assert len(names) == MODELS[repo]
    assert ("LICENSE" in names) == (MODELS[repo] != 8)
    model = repo.split("/")[-1]
    pin = downloader.PINNED_REVISIONS[repo]
    bodies = {name: name.encode() for name in names}
    items = {}
    checks = []
    for name, body in bodies.items():
        item = object_info(body, lfs=name.endswith(".safetensors"))
        item.rfilename = name
        items[name] = item
        checks.append(f"{hashlib.sha256(body).hexdigest()}  {name}\n")
    data = "".join(checks).encode()
    runtime = {"models": {model: {"manifest_sha256": hashlib.sha256(data).hexdigest()}}}
    cfg = tmp_path / "turboquant"
    (cfg / "checksums").mkdir(parents=True)
    (cfg / "checksums" / f"{model}.sha256").write_bytes(data.replace(b"\n", b"\r\n"))
    (cfg / "runtime.json").write_text(json.dumps(runtime), encoding="utf-8")
    monkeypatch.setattr(downloader, "TURBOQUANT", cfg)
    destination = tmp_path / "weights"
    sys.argv[sys.argv.index("--repo") + 1] = repo
    sys.argv[sys.argv.index("--destination") + 1] = str(destination)
    info = SimpleNamespace(id=repo, sha=pin, siblings=[*items.values(), object_info(b"ignored")])
    info.siblings[-1].rfilename = "unrelated.json"

    def model_info(name, revision, files_metadata):
        assert name == repo and revision == pin and files_metadata
        return info

    calls = []

    def get(url, **kwargs):
        assert f"/{repo}/resolve/{pin}/" in url
        name = url.split("?")[0].rsplit("/", 1)[1]
        calls.append(name)
        return Response(bodies[name])

    monkeypatch.setattr(downloader, "HfApi", lambda: SimpleNamespace(model_info=model_info))
    monkeypatch.setattr(downloader.requests, "get", get)
    return SimpleNamespace(info=info, items=items, bodies=bodies, calls=calls, destination=destination)


@pytest.mark.parametrize("repo", MODELS)
def test_empty_then_cached_checkpoint(repo, tmp_path, downloader, monkeypatch, capsys):
    hub = fake_checkpoint(downloader, tmp_path, monkeypatch, repo)
    assert not hub.destination.exists()
    downloader.main()
    assert sorted(hub.calls) == sorted(hub.bodies)
    for name, body in hub.bodies.items():
        assert (hub.destination / name).read_bytes() == body
    hub.calls.clear()
    sys.argv.extend(["--revision", hub.info.sha])
    downloader.main()
    assert not hub.calls
    manifest = json.loads((tmp_path / "manifest.json").read_bytes())
    assert manifest == json.loads((hub.destination / "inquant_download_manifest.json").read_bytes())
    assert manifest["revision"] == hub.info.sha and manifest["repo"] == repo
    assert {f["file"]: f["sha256"] for f in manifest["files"]} == downloader.frozen_checksums(repo)
    assert capsys.readouterr().out.count("DOWNLOAD_COMPLETE") == 2


@pytest.mark.parametrize("problem, message", [
    ("missing", "Missing required Hub files: LICENSE"),
    ("duplicate", "Duplicate Hub file: LICENSE"),
    ("lfs", "Frozen SHA-256 mismatch"),
    ("manifest", "Checksum list differs"),
    ("revision", "Hub response differs"),
    ("repo", "Hub response differs"),
])
def test_frozen_metadata_failure_precedes_download(problem, message, tmp_path, downloader, monkeypatch, capsys):
    hub = fake_checkpoint(downloader, tmp_path, monkeypatch)
    if problem == "missing":
        hub.info.siblings.remove(hub.items["LICENSE"])
    elif problem == "duplicate":
        hub.info.siblings.append(hub.items["LICENSE"])
    elif problem == "lfs":
        next(f for f in hub.items.values() if f.lfs).lfs.sha256 = "0" * 64
    elif problem == "manifest":
        (downloader.TURBOQUANT / "checksums/Qwen3-8B.sha256").write_bytes(b"")
    elif problem == "revision":
        hub.info.sha = "0" * 40
    else:
        hub.info.id = "example/model"
    with pytest.raises(ValueError, match=message):
        downloader.main()
    assert not hub.calls and not hub.destination.exists()
    assert not (tmp_path / "manifest.json").exists()
    assert "DOWNLOAD_COMPLETE" not in capsys.readouterr().out


@pytest.mark.parametrize("source", ["fresh", "partial", "cached"])
def test_upstream_valid_wrong_license_never_passes(source, tmp_path, downloader, monkeypatch, capsys):
    hub = fake_checkpoint(downloader, tmp_path, monkeypatch)
    hub.bodies["LICENSE"] = b"changed"
    item = hub.items["LICENSE"]
    item.blob_id = object_info(b"changed").blob_id
    hub.destination.mkdir()
    path = hub.destination / "LICENSE"
    if source == "cached":
        path.write_bytes(b"changed")
    elif source == "partial":
        downloader.partial_path(path, item).write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="Frozen SHA-256 mismatch for LICENSE"):
        downloader.main()
    assert path.exists() == (source == "cached")
    assert ("LICENSE" in hub.calls) == (source == "fresh")
    assert not (tmp_path / "manifest.json").exists()
    assert not (hub.destination / "inquant_download_manifest.json").exists()
    assert "DOWNLOAD_COMPLETE" not in capsys.readouterr().out


def test_pinned_repo_rejects_moving_revision(tmp_path, downloader, monkeypatch, capsys):
    hub = fake_checkpoint(downloader, tmp_path, monkeypatch)
    sys.argv.extend(["--revision", "main"])
    with pytest.raises(SystemExit):
        downloader.main()
    assert hub.info.sha in capsys.readouterr().err
    assert not hub.calls


def test_manifest_cannot_overwrite_model(tmp_path, downloader, monkeypatch, capsys):
    hub = fake_checkpoint(downloader, tmp_path, monkeypatch)
    sys.argv.extend(["--manifest", str(hub.destination / "LICENSE")])
    with pytest.raises(SystemExit):
        downloader.main()
    assert "overwrite" in capsys.readouterr().err
    assert not hub.calls


def test_aria2_uses_pinned_lfs_and_fetches_git_license(tmp_path, downloader, monkeypatch):
    hub = fake_checkpoint(downloader, tmp_path, monkeypatch)
    sys.argv.append("--aria2")
    monkeypatch.setattr(downloader.shutil, "which", lambda name: name)

    def aria2(cmd, check):
        assert check
        transfers = Path(cmd[-1].removeprefix("--input-file=")).read_text(encoding="utf-8")
        assert "master" not in transfers
        for name, item in hub.items.items():
            if item.lfs:
                assert f"/{hub.info.id}/resolve/{hub.info.sha}/{name}?" in transfers
                assert f"checksum=sha-256={item.lfs.sha256}" in transfers
                downloader.partial_path(hub.destination / name, item).write_bytes(hub.bodies[name])

    monkeypatch.setattr(downloader.subprocess, "run", aria2)
    downloader.main()
    assert sorted(hub.calls) == sorted(n for n, f in hub.items.items() if not f.lfs)
    assert (hub.destination / "LICENSE").read_bytes() == hub.bodies["LICENSE"]
