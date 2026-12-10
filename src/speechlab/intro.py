"""Find where the interview starts in a recording by locating Ellie's opening line.

ASR transcripts (E-DAIC) have no Ellie rows, so "rows before Ellie's first line" (the
setup chatter rule in segment.py) can't be read off the transcript. Ellie's opening
greeting is a pre-recorded clip (Wizard-of-Oz sessions) or a fixed synthesized line
(AI-agent sessions), so it can be found in the audio by matching a short reference clip
on a log-spectrogram, which is robust to room acoustics and level.

Reference clips are cut at run time from sessions named in the config, so no corpus
audio is stored in this repository.
"""

from __future__ import annotations

import numpy as np

SR = 16000
HOP = 160  # 10 ms
N_FFT = 512
N_BANDS = 64


def log_spec(x: np.ndarray) -> np.ndarray:
    """[N_BANDS, frames] log power, mean-removed per frame (removes overall level)."""
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    fr = np.lib.stride_tricks.sliding_window_view(x.astype(np.float32), N_FFT)[::HOP] * np.hanning(N_FFT)
    p = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    p = p[:, : N_BANDS * 4].reshape(len(p), N_BANDS, 4).mean(2)
    m = np.log(p + 1e-8)
    return (m - m.mean(1, keepdims=True)).T


def match(audio: np.ndarray, template: np.ndarray, max_s: float = 600.0) -> tuple[float, float, float]:
    """Best match of ``template`` within the first ``max_s`` seconds of ``audio``.

    Returns (start time in s, normalized correlation at the best match, margin), where margin is
    the best score minus the best score more than 5 s away from it (a measure of how distinct
    the match is).
    """
    X = log_spec(audio[: int(max_s * SR)])
    T = log_spec(template)
    T = T - T.mean()
    T /= np.linalg.norm(T) + 1e-9
    w = T.shape[1]
    if X.shape[1] <= w:
        return float("nan"), float("nan"), float("nan")
    W = np.lib.stride_tricks.sliding_window_view(X, w, axis=1)  # [bands, K, w]
    num = np.einsum("bkw,bw->k", W, T)
    s1 = W.sum(axis=(0, 2))
    s2 = np.einsum("bkw,bkw->k", W, W)
    n = W.shape[0] * w
    den = np.sqrt(np.maximum(s2 - s1 ** 2 / n, 1e-9))
    r = num / den  # T is zero-mean, so num already equals the centred dot product
    k = int(np.argmax(r))
    far = np.abs(np.arange(len(r)) - k) > 500
    margin = float(r[k] - r[far].max()) if far.any() else float("nan")
    return k * HOP / SR, float(r[k]), margin


def find_interview_start(audio: np.ndarray, templates: dict[str, np.ndarray], max_s: float = 600.0) -> dict:
    """Try every template; return the best {template, start_s, score, margin}."""
    best = None
    for name, t in templates.items():
        st, sc, mg = match(audio, t, max_s)
        if best is None or sc > best["score"]:
            best = {"template": name, "start_s": st, "score": sc, "margin": mg}
    return best
