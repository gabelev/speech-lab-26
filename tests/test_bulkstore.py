from pathlib import Path

import pytest

from speechlab.bulkstore import BulkStore, fetch_missing


class FakeStore:
    """Stands in for the GCS bucket: a local folder."""
    def __init__(self, root: Path):
        self.root = root
        self.calls = []

    def download(self, rel: str, local: Path) -> None:
        self.calls.append(rel)
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes((self.root / rel).read_bytes())


def test_uri_and_keys():
    b = BulkStore("gs://lab-bucket/daic-woz-embeddings/")
    assert (b.bucket, b.key("audio/sessions/650.flac")) == ("lab-bucket", "daic-woz-embeddings/audio/sessions/650.flac")
    with pytest.raises(ValueError):
        BulkStore("s3://lab-bucket/x")


def test_fetch_missing_respects_flags_and_existing(tmp_path):
    bucket, snap = tmp_path / "bucket", tmp_path / "snap"
    files = ["hubert_base/frames/650.safetensors", "audio/sessions/650.flac", "hubert_base/frames/303.safetensors"]
    for f in files:
        (bucket / f).parent.mkdir(parents=True, exist_ok=True)
        (bucket / f).write_bytes(f.encode())
    (snap / "hubert_base/frames").mkdir(parents=True)
    (snap / "hubert_base/frames/303.safetensors").write_bytes(b"already here")
    man = {"bulk_store": {"uri": "gs://lab-bucket/p", "files": files}}
    store = FakeStore(bucket)
    assert fetch_missing(snap, man, frames=True, audio=False, store=store) == 1
    assert store.calls == ["hubert_base/frames/650.safetensors"]
    assert (snap / "hubert_base/frames/650.safetensors").read_bytes() == files[0].encode()
    assert fetch_missing(snap, man, frames=True, audio=True, store=store) == 1   # now only the audio
    assert fetch_missing(snap, {}, frames=True, audio=True) == 0                  # v1/v2 manifests: no-op
