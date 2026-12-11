import io
import tarfile

import numpy as np
import pandas as pd
import soundfile as sf

from speechlab import edaic
from speechlab.intro import SR, find_interview_start
from speechlab.segment import merge_short_turns, segment_session

CFG = {"min_dur_s": 1.0, "max_dur_s": 30.0, "split_search_s": 3.0, "span_max_gap_s": 0.3,
       "asr_max_row_s": 30.0, "asr_min_wps": 0.5}


def asr(rows):
    return pd.DataFrame([(a, b, "Participant", t) for a, b, t in rows],
                        columns=["start_time", "stop_time", "speaker", "value"])


def test_asr_gap_rule_span_vs_splice():
    t = asr([(10.0, 12.0, "first answer"), (12.2, 12.6, "yeah"),   # 0.2 s gap -> span
             (20.0, 22.0, "second answer"), (24.0, 24.5, "no")])   # 2 s gap -> splice
    turns, _ = merge_short_turns(t, 1.0, span_max_gap_s=0.3)
    assert [k.intervals for k in turns] == [[(10.0, 12.6)], [(20.0, 22.0), (24.0, 24.5)]]
    assert not turns[0].spliced and turns[1].spliced
    assert sorted(r for k in turns for r in k.rows) == [0, 1, 2, 3]


class StubDetector:
    threshold, threshold_short, short_s = 0.5, 0.9, 1.0

    def __init__(self, p):
        self.p = p

    def is_ellie(self, p, d):
        return np.asarray(p) > np.where(np.asarray(d) < self.short_s, self.threshold_short, self.threshold)

    def proba(self, X):
        return np.array(self.p[: len(X)], dtype=float)


def stub_smile(x):
    return pd.Series(np.ones(3))


def test_prepare_transcript_marks_intro_ellie_and_bad_rows():
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 0.01, 60 * SR).astype(np.float32)
    tone = np.sin(2 * np.pi * np.cumsum(rng.uniform(200, 900, 2 * SR)) / SR).astype(np.float32) * 0.5
    audio[20 * SR: 22 * SR] += tone  # "Ellie's intro" at 20 s
    tr = pd.DataFrame({"start_time": [2.0, 1.0, 25.0, 30.0, 40.0],
                       "stop_time": [4.0, 59.0, 27.0, 32.0, 43.0],
                       "speaker": "Participant",
                       "value": ["setup talk here", "word", "so how are you", "i'm fine thanks", "from new york"],
                       "confidence": 0.9})
    # after sorting and dropping the bad row: 2.0 setup, 25 ellie-like, 30, 40
    det = StubDetector([0.9, 0.9, 0.1, 0.2])
    t, info = edaic.prepare_transcript(tr, audio, det, stub_smile, {"intro": tone}, CFG)
    assert info["asr_rows_bad_timing"] == 1 and abs(info["interview_start_s"] - 20.0) < 0.05
    assert info["intro_method"] == "template"  # no transcriber given
    assert info["asr_rows_ellie"] == 1  # the 2.0 s setup row stays participant (pre-interview)
    segs, st = segment_session(600, t[["start_time", "stop_time", "speaker", "value"]], audio, CFG)
    assert len(st["rows_pre_interview"]) == 1
    assert [s.text for s in segs] == ["i'm fine thanks", "from new york"]


def test_find_interview_start_locates_template():
    rng = np.random.default_rng(1)
    clip = rng.normal(0, 0.3, 3 * SR).astype(np.float32)
    audio = rng.normal(0, 0.01, 120 * SR).astype(np.float32)
    audio[47 * SR: 50 * SR] += clip
    r = find_interview_start(audio, {"a": clip})
    assert abs(r["start_s"] - 47.0) < 0.02 and r["score"] > 0.9


def test_fetch_session_streams_only_audio_and_transcript(tmp_path, monkeypatch):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        wav = io.BytesIO()
        sf.write(wav, np.zeros(1600, dtype="float32"), 16000, format="WAV", subtype="PCM_16")
        for name, data in [("601_P/601_AUDIO.wav", wav.getvalue()), ("601_P/features/big.csv", b"x" * 1000),
                           ("601_P/601_Transcript.csv", b"Start_Time,End_Time,Text,Confidence\n1.0,2.0, hi,0.9\n")]:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tar.addfile(ti, io.BytesIO(data))
    buf.seek(0)

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(edaic.urllib.request, "urlopen", lambda req, timeout=0: Resp(buf.getvalue()))
    d = edaic.fetch_session("http://x/", tmp_path, 601)
    assert sorted(p.name for p in d.iterdir()) == ["601_AUDIO.wav", "601_Transcript.csv"]
    t = edaic.load_transcript(tmp_path, 601)
    assert t.iloc[0].to_dict()["value"] == "hi" and t.iloc[0]["speaker"] == "Participant"


def test_text_intro_detection_takes_first_phrase_and_overlaps_windows():
    from speechlab.intro import find_intro_by_text

    audio = np.zeros(120 * SR, np.float32)
    calls = []

    def fake(x, _n=[0]):
        k = len(calls)
        calls.append(k)
        # window starting at 20 s (k == 2 with 10 s steps) holds the greeting 3 s in
        return [(0.0, 2.0, "setting things up")] + ([(3.0, 6.0, " Hi, I'm Ellie. Thanks for coming in today.")] if k == 2 else [])

    r = find_intro_by_text(audio, fake)
    assert r["start_s"] == 23.0 and r["phrase"] == "i'm ellie" and len(calls) == 3


def test_to_16k_mono_converts_48k_stereo(tmp_path):
    import soundfile as sf
    from speechlab import edaic

    t = np.arange(48000 * 2) / 48000
    tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    wav = tmp_path / "1_AUDIO.wav"
    sf.write(str(wav), np.stack([tone, tone], 1), 48000, subtype="PCM_16")
    meta = edaic.to_16k_mono(wav)
    assert meta == {"samplerate": 48000, "channels": 2, "channels_identical": True,
                    "converted_to": "16000 Hz mono PCM_16, channel 0"}
    info = sf.info(str(wav))
    assert (info.samplerate, info.channels) == (16000, 1) and abs(info.duration - 2.0) < 1e-3
    y, _ = sf.read(str(wav), dtype="float32")
    assert abs(np.sqrt((y[1000:-1000] ** 2).mean()) - 0.3 / np.sqrt(2)) < 0.01
    assert edaic.to_16k_mono(wav) == meta  # idempotent
    mono = tmp_path / "2_AUDIO.wav"
    sf.write(str(mono), tone[:16000], 16000)
    assert edaic.to_16k_mono(mono) is None
