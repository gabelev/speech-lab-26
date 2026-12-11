"""Overflow storage for the bulky per-session files (frame embeddings and audio).

The HF repo holds the tables and the manifest. Since v3.0, frame and audio files that did not
fit in the org's HF storage live in a private Google Cloud Storage bucket instead, under the same relative
paths, e.g. ``gs://<bucket>/daic-woz-embeddings/hubert_base/frames/650.safetensors``.
``manifest.json`` lists them under ``bulk_store``::

    "bulk_store": {"uri": "gs://<bucket>/daic-woz-embeddings", "files": ["hubert_base/frames/650.safetensors", ...]}

Reading needs your own access to the bucket (``gcloud auth application-default login``, or
``GOOGLE_APPLICATION_CREDENTIALS`` pointing at a service-account key).
The bucket is private: the DAIC-WOZ and E-DAIC EULAs apply to it as to the HF repo.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse


class BulkStore:
    def __init__(self, uri: str):
        u = urlparse(uri)
        if u.scheme != "gs":
            raise ValueError(f"bulk_store must be a gs:// URI, got {uri!r}")
        self.uri = uri.rstrip("/")
        self.bucket, self.prefix = u.netloc, u.path.strip("/")
        self._client = None

    def key(self, rel: str) -> str:
        return f"{self.prefix}/{rel}" if self.prefix else rel

    @property
    def client(self):
        if self._client is None:
            from google.cloud import storage
            self._client = storage.Client().bucket(self.bucket)
        return self._client

    def upload(self, local: Path, rel: str) -> None:
        self.client.blob(self.key(rel)).upload_from_filename(str(local), timeout=600)

    def download(self, rel: str, local: Path) -> None:
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_name(local.name + ".part")
        self.client.blob(self.key(rel)).download_to_filename(str(tmp), timeout=600)
        tmp.rename(local)

    def exists(self, rel: str) -> bool:
        return self.client.blob(self.key(rel)).exists()


def wanted(rel: str, frames: bool, audio: bool) -> bool:
    """Whether a bulk file is part of a download with these ``frames``/``audio`` flags."""
    return (frames and "/frames/" in rel) or (audio and rel.startswith("audio/"))


def fetch_missing(root: Path, manifest: dict, frames: bool, audio: bool, store: BulkStore | None = None) -> int:
    """Download the bucket-held files a snapshot lacks into ``root``. Returns how many were fetched."""
    bs = manifest.get("bulk_store")
    if not bs:
        return 0
    todo = [r for r in bs["files"] if wanted(r, frames, audio) and not (root / r).exists()]
    if todo:
        store = store or BulkStore(bs["uri"])
        for r in todo:
            store.download(r, root / r)
    return len(todo)
