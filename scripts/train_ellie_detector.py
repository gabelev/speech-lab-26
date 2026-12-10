"""Train and evaluate the Ellie-voice detector used to clean E-DAIC ASR transcripts.

    python scripts/train_ellie_detector.py --out outputs/ellie_detector.json

Training data: DAIC-WOZ rows labelled Ellie / Participant in the manual transcripts, with
audio from the released full-session FLACs (identical to the E-DAIC WAVs).
Evaluation:
1. held-out DAIC-WOZ sessions (row-level accuracy);
2. E-DAIC ASR rows of held-out WoZ sessions, with the true speaker taken from how much of
   each ASR row's time overlaps Ellie vs participant rows in the manual transcript. This is
   the setting the detector is used in.
Prints accuracy numbers only (no transcript text) and writes the model as JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from huggingface_hub import hf_hub_download
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from speechlab import daicwoz, edaic
from speechlab.extract_other import EGeMAPS
from speechlab.speaker import EllieDetector, row_features

EDAIC = "https://dcapswoz.ict.usc.edu/wwwedaic/"


def session_audio(repo: str, rev: str, s: int) -> np.ndarray:
    p = hf_hub_download(repo, f"audio/sessions/{s}.flac", repo_type="dataset", revision=rev)
    x, _ = sf.read(p, dtype="float32")
    Path(p).unlink(missing_ok=True)  # keep the cache small
    return x


def labelled_rows(dw: Path, s: int) -> pd.DataFrame:
    t = daicwoz.load_transcript(dw, s)
    t = t[t["speaker"].str.lower().isin(["ellie", "participant"])]
    t = t[t["stop_time"] - t["start_time"] >= 0.3]
    return t.assign(y=(t["speaker"].str.lower() == "ellie").astype(int))


def overlap_truth(asr: pd.DataFrame, man: pd.DataFrame) -> np.ndarray:
    """1 if most of an ASR row's time overlaps Ellie rows, 0 if participant rows, -1 if neither."""
    out = []
    for a, b in zip(asr["start_time"], asr["stop_time"]):
        ov = {}
        for spk, g in man.groupby(man["speaker"].str.lower()):
            ov[spk] = float(np.clip(np.minimum(g["stop_time"], b) - np.maximum(g["start_time"], a), 0, None).sum())
        e, p = ov.get("ellie", 0.0), ov.get("participant", 0.0)
        out.append(-1 if max(e, p) < 0.5 * (b - a) * 0.5 else int(e > p))
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="GenerationGenerative/daic-woz-embeddings")
    ap.add_argument("--revision", default="v2.0")
    ap.add_argument("--daicwoz-dir", default="data/daicwoz")
    ap.add_argument("--edaic-dir", default="data/edaic")
    ap.add_argument("--n-train", type=int, default=60)
    ap.add_argument("--n-test", type=int, default=12)
    ap.add_argument("--out", default="outputs/ellie_detector.json")
    args = ap.parse_args()
    dw, ed = Path(args.daicwoz_dir), Path(args.edaic_dir)
    sessions = sorted(int(p.name) for p in (dw / "sessions").iterdir() if p.name.isdigit())
    rng = np.random.default_rng(0)
    order = rng.permutation(sessions)
    train, test = sorted(order[: args.n_train]), sorted(order[args.n_train: args.n_train + args.n_test])
    smile = EGeMAPS()

    def feats(ss):
        X, y = [], []
        for k, s in enumerate(ss):
            a = session_audio(args.repo, args.revision, s)
            r = labelled_rows(dw, s)
            X.append(row_features(smile, a, r))
            y.append(r["y"].to_numpy())
            print(f"  {k + 1}/{len(ss)} session {s}: {len(r)} rows", flush=True)
        return np.concatenate(X), np.concatenate(y)

    print("train features", flush=True)
    Xtr, ytr = feats(train)
    ok = ~np.isnan(Xtr).any(1)
    sc = StandardScaler().fit(Xtr[ok])
    clf = LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced").fit(sc.transform(Xtr[ok]), ytr[ok])
    det = EllieDetector(sc.mean_, sc.scale_, clf.coef_[0], clf.intercept_[0])

    print("held-out DAIC-WOZ rows", flush=True)
    Xte, yte = feats(test)
    ok = ~np.isnan(Xte).any(1)
    p = det.proba(Xte[ok])
    res = {"train_sessions": len(train), "train_rows": int(len(ytr)), "test_sessions": [int(s) for s in test],
           "daicwoz_rows": {"n": int(ok.sum()), "auc": roc_auc_score(yte[ok], p),
                            "balanced_acc": balanced_accuracy_score(yte[ok], p > 0.5)}}

    print("E-DAIC ASR rows of held-out WoZ sessions", flush=True)
    ys, ps = [], []
    for s in test:
        edaic.fetch_session(EDAIC, ed, s)
        a, _ = sf.read(edaic.audio_path(ed, s), dtype="float32")
        asr = edaic.load_transcript(ed, s)
        asr = asr[(asr["stop_time"] - asr["start_time"]).between(0.3, 30)]
        y = overlap_truth(asr, daicwoz.load_transcript(dw, s))
        pp = det.proba(row_features(smile, a, asr))
        keep = (y >= 0) & ~np.isnan(pp)
        ys.append(y[keep]); ps.append(pp[keep])
        edaic.audio_path(ed, s).unlink(missing_ok=True)
    y, pp = np.concatenate(ys), np.concatenate(ps)
    res["edaic_asr_rows"] = {"n": int(len(y)), "ellie_rows": int(y.sum()),
                             "auc": roc_auc_score(y, pp) if 0 < y.sum() < len(y) else None,
                             "balanced_acc": balanced_accuracy_score(y, pp > 0.5) if 0 < y.sum() < len(y) else None,
                             "participant_rows_flagged": float((pp[y == 0] > 0.5).mean()),
                             "ellie_rows_caught": float((pp[y == 1] > 0.5).mean()) if y.sum() else None}
    det.meta = {"features": "eGeMAPSv02 functionals", "model": "logistic regression C=0.1, balanced",
                "trained_on": f"{args.repo}@{args.revision} audio + DAIC-WOZ manual transcripts", "eval": res}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    det.save(args.out)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
