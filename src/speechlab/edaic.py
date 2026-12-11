"""E-DAIC (Extended DAIC, AVEC 2019) download, file access and labels.

E-DAIC lives on the same USC server as DAIC-WOZ, under ``wwwedaic/``:
``data/<id>_P.tar.gz`` (audio, an ASR transcript of the participant, and precomputed
features we do not use) and ``labels/*.csv``. Sessions 300-492 are the DAIC-WOZ
Wizard-of-Oz interviews; 600-718 were run by the autonomous (AI) Ellie.

Transcripts are ASR output for the participant only (``Start_Time, End_Time, Text,
Confidence``): there are no Ellie rows and fillers such as "um" are missing.
"""

from __future__ import annotations

import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

import numpy as np
import soundfile as sf

from speechlab.daicwoz import _download

SPLIT_FILES = {"train": "labels/train_split.csv", "dev": "labels/dev_split.csv", "test": "labels/test_split.csv"}
DETAILED = "labels/detailed_lables.csv"  # sic: the file name on the server


def fetch_meta(base_url: str, data_dir: Path) -> None:
    for name in [*SPLIT_FILES.values(), DETAILED]:
        dest = data_dir / "meta" / Path(name).name
        if not dest.exists():
            _download(base_url + name, dest)


def _members(session: int) -> dict[str, str]:
    return {f"{session}_P/{session}_AUDIO.wav": f"{session}_AUDIO.wav",
            f"{session}_P/{session}_Transcript.csv": f"{session}_Transcript.csv"}


def fetch_session(base_url: str, data_dir: Path, session: int) -> Path:
    """Stream <id>_P.tar.gz and write only the audio and transcript; nothing else touches disk."""
    sdir = data_dir / "sessions" / str(session)
    wanted = _members(session)
    if all((sdir / w).exists() for w in wanted.values()):
        to_16k_mono(sdir / f"{session}_AUDIO.wav")
        return sdir
    sdir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(f"{base_url}data/{session}_P.tar.gz",
                                 headers={"User-Agent": "speechlab-pipeline/0.1"})
    found = set()
    with urllib.request.urlopen(req, timeout=120) as r, tarfile.open(fileobj=r, mode="r|gz") as tar:
        for m in tar:
            name = wanted.get(m.name.lstrip("./"))
            if name is None or not m.isfile():
                continue
            src = tar.extractfile(m)
            tmp = sdir / (name + ".part")
            with open(tmp, "wb") as f:
                shutil.copyfileobj(src, f, length=1 << 20)
            tmp.rename(sdir / name)
            found.add(name)
    missing = set(wanted.values()) - found
    if missing:
        raise RuntimeError(f"{session}_P.tar.gz has no {sorted(missing)}")
    to_16k_mono(sdir / f"{session}_AUDIO.wav")
    return sdir


def to_16k_mono(wav: Path) -> dict | None:
    """Most E-DAIC WAVs are 16 kHz mono, like DAIC-WOZ, but some AI-agent sessions are 48 kHz stereo
    with two identical channels. Rewrite those in place as 16 kHz mono PCM16 (channel 0, or the channel
    mean if the channels differ; soxr VHQ resampling) and record the original format in
    ``<wav>.source.json``. Idempotent."""
    side = wav.with_suffix(".source.json")
    info = sf.info(str(wav))
    if info.samplerate == 16000 and info.channels == 1:
        return json.loads(side.read_text()) if side.exists() else None
    import soxr

    x, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    identical = bool(all(np.array_equal(x[:, 0], x[:, c]) for c in range(1, x.shape[1])))
    mono = x[:, 0] if identical else x.mean(1)
    y = soxr.resample(mono, sr, 16000, quality="VHQ") if sr != 16000 else mono
    meta = {"samplerate": int(sr), "channels": int(x.shape[1]), "channels_identical": identical,
            "converted_to": "16000 Hz mono PCM_16, " + ("channel 0" if identical else "channel mean")}
    tmp = wav.with_suffix(".part.wav")
    sf.write(str(tmp), np.clip(y, -1, 1), 16000, subtype="PCM_16")
    side.write_text(json.dumps(meta))
    tmp.rename(wav)
    return meta


def source_audio(data_dir: Path, session: int) -> dict | None:
    """Original audio format if the WAV was converted by ``to_16k_mono``, else None."""
    side = audio_path(data_dir, session).with_suffix(".source.json")
    return json.loads(side.read_text()) if side.exists() else None


def audio_path(data_dir: Path, session: int) -> Path:
    return data_dir / "sessions" / str(session) / f"{session}_AUDIO.wav"


def load_transcript(data_dir: Path, session: int) -> pd.DataFrame:
    """Same columns as daicwoz.load_transcript, every row speaker 'Participant', plus confidence."""
    p = data_dir / "sessions" / str(session) / f"{session}_Transcript.csv"
    df = pd.read_csv(p)
    df.columns = [c.strip().lower() for c in df.columns]
    out = pd.DataFrame({
        "start_time": df["start_time"].astype(float),
        "stop_time": df["end_time"].astype(float),
        "speaker": "Participant",
        "value": df["text"].fillna("").astype(str).str.strip(),
        "confidence": pd.to_numeric(df.get("confidence"), errors="coerce"),
    })
    return out.sort_values("start_time", kind="stable").reset_index(drop=True)


GENDER = {"female": 0, "male": 1}  # matches the DAIC-WOZ 0/1 coding


def load_labels(data_dir: Path) -> pd.DataFrame:
    """One row per E-DAIC participant (index session_id)."""
    frames = []
    for split, name in SPLIT_FILES.items():
        df = pd.read_csv(data_dir / "meta" / Path(name).name)
        df.columns = [c.strip() for c in df.columns]
        df["edaic_split"] = split
        frames.append(df)
    s = pd.concat(frames, ignore_index=True)
    out = pd.DataFrame({
        "session_id": s["Participant_ID"].astype(int),
        "edaic_split": s["edaic_split"],
        "phq8_score": s["PHQ_Score"].astype(int),
        "edaic_phq8_binary": s["PHQ_Binary"].astype(int),
        "gender": s["Gender"].astype(str).str.strip().str.lower().map(GENDER).astype("Int64"),
        "ptsd_binary": s["PCL-C (PTSD)"].astype(int),
        "ptsd_severity": s["PTSD Severity"].astype(float),
    }).set_index("session_id")
    d = pd.read_csv(data_dir / "meta" / Path(DETAILED).name)
    d.columns = [c.strip() for c in d.columns]
    items = [c for c in d.columns if c.startswith("PHQ8_") and c[5].isdigit()]
    det = d.rename(columns={"Participant": "session_id"}).set_index("session_id")
    det = det[items + ["age"]].rename(columns={c: f"phq8_item_{c.split('_')[1]}" for c in items})
    return out.join(det, how="left")


def prepare_transcript(tr: pd.DataFrame, audio, detector, smile, templates: dict, cfg: dict,
                       transcribe=None) -> tuple[pd.DataFrame, dict]:
    """Turn an ASR transcript into the speaker-labelled form segment.py expects.

    1. Rows with broken timing (longer than ``asr_max_row_s`` at under ``asr_min_wps`` words/s,
       e.g. one word stamped across the whole session) are dropped. Rows that start inside the
       previous row are clipped to start where it ends.
    2. Rows whose audio the Ellie detector scores above its threshold are relabelled "Ellie",
       so they are left out of segments and separate the participant turns around them.
    3. A zero-length "Ellie" marker row is added where Ellie's opening line is found in the
       audio (Whisper text search, else a spectrogram template match: speechlab.intro), so the
       setup chatter before it is dropped like DAIC-WOZ's pre-interview rows.
    """
    from speechlab.intro import interview_start
    from speechlab.speaker import row_features

    t = tr.sort_values("start_time", kind="stable").reset_index(drop=True).copy()
    dur = t["stop_time"] - t["start_time"]
    wps = t["value"].str.split().str.len().fillna(0) / dur.clip(lower=1e-6)
    bad = (dur > cfg["asr_max_row_s"]) & (wps < cfg["asr_min_wps"])
    t = t[~bad].reset_index(drop=True)
    prev_end = t["stop_time"].cummax().shift(1).fillna(-1.0)
    t["start_time"] = t["start_time"].where(t["start_time"] >= prev_end, prev_end)
    p = detector.proba(row_features(smile, audio, t)) if len(t) else []
    t["p_ellie"] = p
    intro = interview_start(audio, transcribe, templates, cfg.get("intro_search_s", 600.0))
    # rows before the interview start stay "Participant" so the marker is the first Ellie row and
    # they are all counted as pre-interview (setup) rows, whoever is speaking
    ellie = detector.is_ellie(t["p_ellie"].to_numpy(), (t["stop_time"] - t["start_time"]).to_numpy()) if len(t) else []
    t.loc[ellie & (t["start_time"] >= intro["start_s"]), "speaker"] = "Ellie"
    marker = pd.DataFrame([{"start_time": intro["start_s"], "stop_time": intro["start_s"], "speaker": "Ellie",
                            "value": "", "confidence": float("nan"), "p_ellie": float("nan")}])
    t = pd.concat([marker, t], ignore_index=True).sort_values("start_time", kind="stable").reset_index(drop=True)
    info = {"interview_start_s": round(float(intro["start_s"]), 2), "intro_method": intro["method"],
            "intro_detail": intro["detail"],
            "intro_score": None if intro["score"] is None else round(float(intro["score"]), 3), "asr_rows": int(len(tr)),
            "asr_rows_bad_timing": int(bad.sum()), "asr_rows_ellie": int((t["speaker"] == "Ellie").sum() - 1)}
    return t, info
