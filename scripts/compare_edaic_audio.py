"""Check whether E-DAIC session audio is the same recording as the DAIC-WOZ audio in a release.

    python scripts/compare_edaic_audio.py 300 303 [--revision v2.0]

For each session: download the E-DAIC WAV (streamed out of the tarball), download the
release's full-session FLAC, and report lengths, the best sample offset and whether the
overlapping samples are identical. Sessions without a release FLAC (e.g. 600+) only get
their E-DAIC format and duration printed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError

from speechlab import edaic

BASE = "https://dcapswoz.ict.usc.edu/wwwedaic/"


def best_offset(a: np.ndarray, b: np.ndarray, search: int = 16000 * 5) -> int:
    """Offset k (b[i] ~ a[i + k]) maximising correlation over the first 60 s, |k| <= search."""
    n = 16000 * 60
    x, y = a[: n + search].astype(np.float64), b[:n].astype(np.float64)
    f = np.fft.rfft
    L = 1 << int(np.ceil(np.log2(len(x) + len(y))))
    c = np.fft.irfft(f(x, L) * np.conj(f(y, L)), L)
    lags = np.r_[np.arange(0, search + 1), np.arange(-search, 0)]
    vals = np.r_[c[: search + 1], c[L - search:]]
    return int(lags[np.argmax(vals)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+", type=int)
    ap.add_argument("--repo", default="GenerationGenerative/daic-woz-embeddings")
    ap.add_argument("--revision", default="v2.0")
    ap.add_argument("--data-dir", default="data/edaic")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    for s in args.sessions:
        edaic.fetch_session(BASE, data_dir, s)
        e, sr_e = sf.read(edaic.audio_path(data_dir, s), dtype="int16")
        info = sf.info(edaic.audio_path(data_dir, s))
        print(f"{s}: E-DAIC {info.samplerate} Hz, {info.channels} ch, {info.subtype}, {len(e) / sr_e:.2f} s")
        try:
            p = hf_hub_download(args.repo, f"audio/sessions/{s}.flac", repo_type="dataset", revision=args.revision)
        except EntryNotFoundError:
            print(f"{s}: not in {args.revision}")
            continue
        d, sr_d = sf.read(p, dtype="int16")
        k = best_offset(e, d)
        if k >= 0:
            ee, dd = e[k:], d
        else:
            ee, dd = e, d[-k:]
        n = min(len(ee), len(dd))
        diff = np.abs(ee[:n].astype(np.int32) - dd[:n].astype(np.int32))
        print(f"{s}: release {len(d) / sr_d:.2f} s; offset {k} samples ({k / 16000:.4f} s); "
              f"identical {int((diff == 0).mean() * 10000) / 100}% of {n} overlapping samples, max |diff| {diff.max()}")


if __name__ == "__main__":
    main()
