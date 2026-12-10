"""Tell Ellie's voice from the participant's for transcript rows that have no speaker label.

E-DAIC transcripts are ASR output. They are mostly participant speech, but Ellie's lines
sometimes leak in (e.g. "so how are you doing today"), and short interjections can't be
caught from the text. Ellie's voice is the same pre-recorded voice in every session, so a
small linear classifier on eGeMAPS functionals, trained on DAIC-WOZ rows whose speaker
is known from the manual transcripts, separates the two. See
scripts/train_ellie_detector.py for training and evaluation.

The model is stored as plain JSON (scaler + logistic regression coefficients).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SR = 16000
MIN_ROW_S = 0.3  # shorter rows are too short for stable functionals; they keep their label


def row_features(smile, audio: np.ndarray, rows: pd.DataFrame) -> np.ndarray:
    """eGeMAPS functionals for each row's audio (rows: start_time, stop_time). NaN rows for too-short ones."""
    out = []
    for a, b in zip(rows["start_time"], rows["stop_time"]):
        x = audio[int(a * SR): int(b * SR)]
        if len(x) < MIN_ROW_S * SR:
            out.append(None)
            continue
        out.append(smile(x).to_numpy(dtype=np.float64))
    n = next((len(v) for v in out if v is not None), 88)
    return np.stack([v if v is not None else np.full(n, np.nan) for v in out]) if out else np.zeros((0, n))


class EllieDetector:
    def __init__(self, mean, scale, coef, intercept, threshold: float = 0.5, meta: dict | None = None,
                 threshold_short: float = 0.9, short_s: float = 1.0):
        self.mean, self.scale = np.asarray(mean), np.asarray(scale)
        self.coef, self.intercept = np.asarray(coef), float(intercept)
        # Rows shorter than short_s ("yes", "no", "mhm") give noisier functionals, so they need a
        # higher score: at 0.5 they flagged 16% of participant short answers, at 0.9 2%.
        self.threshold, self.threshold_short, self.short_s = threshold, threshold_short, short_s
        self.meta = meta or {}

    @classmethod
    def load(cls, path: str | Path) -> "EllieDetector":
        d = json.loads(Path(path).read_text())
        return cls(d["mean"], d["scale"], d["coef"], d["intercept"], d.get("threshold", 0.5), d.get("meta"),
                   d.get("threshold_short", 0.9), d.get("short_s", 1.0))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "mean": self.mean.tolist(), "scale": self.scale.tolist(), "coef": self.coef.tolist(),
            "intercept": self.intercept, "threshold": self.threshold,
            "threshold_short": self.threshold_short, "short_s": self.short_s, "meta": self.meta}, indent=1))

    def proba(self, X: np.ndarray) -> np.ndarray:
        """P(Ellie) per row; NaN where features are missing."""
        z = (np.nan_to_num(X, nan=0.0) - self.mean) / self.scale
        p = 1 / (1 + np.exp(-(z @ self.coef + self.intercept)))
        p[np.isnan(X).any(axis=1)] = np.nan
        return p

    def is_ellie(self, p: np.ndarray, dur_s: np.ndarray) -> np.ndarray:
        """Decision per row from P(Ellie) and the row's length (NaN scores are never Ellie)."""
        p, dur_s = np.asarray(p, dtype=float), np.asarray(dur_s, dtype=float)
        thr = np.where(dur_s < self.short_s, self.threshold_short, self.threshold)
        return np.nan_to_num(p, nan=0.0) > thr
