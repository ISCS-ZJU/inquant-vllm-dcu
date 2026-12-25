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

    monkeypatch.setattr(sys, "argv", ["download_model.py", "--destination", str(tmp_path),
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
