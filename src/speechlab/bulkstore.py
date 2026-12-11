"""Overflow storage for the bulky per-session files (frame embeddings and audio).

The HF repo holds the tables and the manifest. Since v3.0, frame and audio files that did not
fit in the org's HF storage live in a private Google Cloud Storage bucket instead, under the same relative
paths, e.g. ``gs://<bucket>/daic-woz-embeddings/hubert_base/frames/650.safetensors``.
``manifest.json`` lists them under ``bulk_store``::

    "bulk_store": {"uri": "gs://<bucket>/daic-woz-embeddings", "files": ["hubert_base/frames/650.safetensors", ...]}

Reading needs your own access to the bucket (``gcloud auth application-default login``; in Colab
``google.colab.auth.authenticate_user()``). The pipeline instead uses a service-account key given
as single-line base64 in ``GCS_SERVICE_ACCOUNT_JSON_B64``; it is decoded in memory, never written.
The bucket is private: the DAIC-WOZ and E-DAIC EULAs apply to it as to the HF repo.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from urllib.parse import urlparse

KEY_ENV = "GCS_SERVICE_ACCOUNT_JSON_B64"


def _gcs_client():
    from google.cloud import storage

    b64 = os.environ.get(KEY_ENV)
    if not b64:
        return storage.Client()  # application-default credentials
    from google.oauth2 import service_account

    info = json.loads(base64.b64decode(b64))
    creds = service_account.Credentials.from_service_account_info(info)
    return storage.Client(project=info.get("project_id"), credentials=creds)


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
            self._client = _gcs_client().bucket(self.bucket)
        return self._client

    def upload(self, local: Path, rel: str) -> None:
        self.client.blob(self.key(rel)).upload_from_filename(str(local), timeout=600)

    def download(self, rel: str, local: Path) -> None:
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_name(local.name + ".part")
        from google.api_core.exceptions import Forbidden, Unauthorized

        try:
            self.client.blob(self.key(rel)).download_to_filename(str(tmp), timeout=600)
        except (Forbidden, Unauthorized) as e:
            tmp.unlink(missing_ok=True)
            raise PermissionError(
                f"no read access to {self.uri}/{rel}. Ask the dataset owner to add your Google account to "
                "the bucket's viewer group, then run `gcloud auth application-default login`.") from e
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
