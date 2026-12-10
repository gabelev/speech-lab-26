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


# ---- text-based detection (preferred) ----------------------------------------------------
# Ellie's opening differs between recording periods, and spectrogram matches of the two
# versions score too close to wrong matches to be trusted on their own. Her opening words
# are fixed, though, so the robust signal is ASR text: transcribe the start of the session
# in 30 s windows and take the first window segment that contains one of these phrases.
INTRO_PHRASES = ("i'm ellie", "im ellie", "i am ellie", "hi i'm ali", "hi i'm allie", "hi i'm elly",
                 "created to talk to people", "safe and secure environment", "thanks for coming in today",
                 "nice to have you here today", "think of me as a friend", "i'm not a therapist")


class WhisperTranscriber:
    """Whisper ASR with segment timestamps on <= 30 s windows (English)."""

    def __init__(self, model_id: str, revision: str):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.torch = torch
        self.proc = WhisperProcessor.from_pretrained(model_id, revision=revision)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_id, revision=revision).eval()

    def __call__(self, x: np.ndarray) -> list[tuple[float, float, str]]:
        feats = self.proc(x, sampling_rate=SR, return_tensors="pt").input_features
        with self.torch.inference_mode():
            ids = self.model.generate(feats, language="en", task="transcribe", return_timestamps=True)
        out = self.proc.decode(ids[0], output_offsets=True, skip_special_tokens=True)
        return [(o["timestamp"][0], o["timestamp"][1] or len(x) / SR, o["text"]) for o in out["offsets"]]


def find_intro_by_text(audio: np.ndarray, transcribe, max_s: float = 600.0, window_s: float = 30.0,
                       step_s: float = 10.0) -> dict | None:
    """Start time of the first ASR segment holding an intro phrase, or None if none is found.
    Windows overlap (``step_s`` < ``window_s``) so a phrase cut at one window's edge is whole in the next."""
    t = 0.0
    while t < min(max_s, len(audio) / SR):
        x = audio[int(t * SR): int((t + window_s) * SR)]
        for a, b, text in transcribe(x):
            low = " ".join(text.lower().replace(",", " ").replace(".", " ").split())
            hit = next((p for p in INTRO_PHRASES if p in low), None)
            if hit:
                return {"start_s": t + a, "phrase": hit, "method": "asr"}
        t += step_s
    return None


def interview_start(audio: np.ndarray, transcribe, templates: dict[str, np.ndarray], max_s: float = 600.0) -> dict:
    """Text detection first; spectrogram template match as the fallback. Returns
    {start_s, method ("asr" or "template"), detail (phrase or template name), score (template only)}."""
    r = find_intro_by_text(audio, transcribe, max_s) if transcribe is not None else None
    if r:
        return {"start_s": r["start_s"], "method": "asr", "detail": r["phrase"], "score": None}
    m = find_interview_start(audio, templates, max_s)
    return {"start_s": m["start_s"], "method": "template", "detail": m["template"], "score": m["score"]}
