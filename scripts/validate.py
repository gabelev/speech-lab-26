"""Consistency checks on an output folder (local or a snapshot_download of the HF repo),
plus a smoke-test probe: leave-one-session-out logistic regression on PHQ8_Binary per
layer at segment level. With a handful of sessions the AUCs only show that the pipeline
works end to end, not that the results mean anything.

    python scripts/validate.py outputs/sample/hf
    python scripts/validate.py --hf GenerationGenerative/daic-woz-embeddings-sample
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from safetensors.numpy import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from speechlab.store import read_layer  # noqa: E402

LAYERED = ["whisper_small/pooled.parquet", "hubert_base/pooled.parquet", "text/roberta_base.parquet"]


def check(cond: bool, msg: str) -> None:
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        check.failed = True


check.failed = False


def loso_auc(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    """Session-grouped CV: leave-one-session-out for <= 10 sessions, else 5 grouped folds."""
    scores = np.zeros(len(y))
    uniq = np.unique(groups)
    if len(uniq) <= 10:
        folds = [(groups != g, groups == g) for g in uniq]
    else:
        from sklearn.model_selection import GroupKFold

        folds = [(np.isin(np.arange(len(y)), tr), np.isin(np.arange(len(y)), te))
                 for tr, te in GroupKFold(n_splits=5).split(X, y, groups)]
    for tr, te in folds:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
        clf.fit(X[tr], y[tr])
        scores[te] = clf.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, scores)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?")
    ap.add_argument("--hf")
    ap.add_argument("--revision", default=None, help="with --hf: branch or version tag, e.g. v2.0")
    ap.add_argument("--frame-sessions", type=int, default=3,
                    help="with --hf: download frame and audio files for only this many sessions (-1 = all)")
    args = ap.parse_args()
    if args.hf:
        from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download

        files = list_repo_files(args.hf, repo_type="dataset", revision=args.revision)
        per_session = lambda f: "/frames/" in f or f.startswith("audio/")  # noqa: E731
        sessions = sorted({Path(f).stem for f in files if "/frames/" in f})
        keep = sessions if args.frame_sessions < 0 else sessions[: args.frame_sessions]
        if args.frame_sessions >= 0:  # v3: also one recovered WoZ (ASR) session and one AI-agent session
            s0 = pd.read_parquet(hf_hub_download(args.hf, "segments.parquet", repo_type="dataset",
                                                 revision=args.revision))
            if "transcript_source" in s0:
                ses = s0.groupby("session_id")[["transcript_source"]].first()
                for m in [(ses.transcript_source == "asr") & (ses.index < 600), ses.index >= 600]:
                    if m.any() and str(ses.index[m][0]) in sessions:
                        keep.append(str(ses.index[m][0]))
        man0 = json.loads(Path(hf_hub_download(args.hf, "manifest.json", repo_type="dataset",
                                               revision=args.revision)).read_text())
        bulk = (man0.get("bulk_store") or {}).get("files", [])
        # every session has its frame and audio files, on HF or in the overflow bucket
        have = set(files) | set(bulk)
        kinds = ["whisper_small/frames/{}.safetensors", "hubert_base/frames/{}.safetensors"]
        if any(f.startswith("audio/") for f in have):
            kinds += ["audio/sessions/{}.flac", "audio/segments/{}.parquet"]
        lost = [k.format(s) for s in man0["sessions"] for k in kinds if k.format(s) not in have]
        check(not lost, f"frame/audio files present for all {len(man0['sessions'])} sessions "
                        f"({len(bulk)} in {man0['bulk_store']['uri'] if bulk else 'no bucket'})"
                        + (f"; missing e.g. {lost[:3]}" if lost else ""))
        overlap = set(files) & set(bulk)
        check(not overlap, f"no file both on HF and in the bucket ({len(overlap)})")
        bulk_sessions = sorted({Path(f).stem for f in bulk if "/frames/" in f})
        if args.frame_sessions >= 0 and bulk_sessions:
            keep.append(bulk_sessions[0])  # check one bucket-held session end to end
        allow = [f for f in files if not per_session(f) or Path(f).stem in keep]
        root = Path(snapshot_download(args.hf, repo_type="dataset", revision=args.revision, allow_patterns=allow))
        if bulk:
            from speechlab.bulkstore import BulkStore

            store = BulkStore(man0["bulk_store"]["uri"])
            for f in bulk:
                if (args.frame_sessions < 0 or Path(f).stem in keep) and not (root / f).exists():
                    store.download(f, root / f)
    else:
        root = Path(args.root)
    print(f"validating {root}")

    seg = pd.read_parquet(root / "segments.parquet")
    ids = seg.segment_id.tolist()
    check(seg.segment_id.is_unique, f"segments.parquet: {len(seg)} unique segment_ids")
    known = json.loads((root / "manifest.json").read_text()).get("known_issues", {}).get("short_segments", {})
    out = seg[(seg.dur_s < 1.0 - 1e-6) | (seg.dur_s > 30.0 + 1e-6)].segment_id
    check(set(out) <= set(known), f"segment durations in [1, 30] s (known exceptions: {sorted(known) or 'none'})"
          + (f"; unexplained: {sorted(set(out) - set(known))[:5]}" if set(out) - set(known) else ""))

    for rel in LAYERED:
        t = pq.read_table(root / rel)
        check(t.column("segment_id").to_pylist() == ids, f"{rel}: rows aligned with segments ({t.num_rows})")
        layer_cols = [c for c in t.column_names if c != "segment_id"]
        bad = 0
        for c in layer_cols:
            a = t.column(c).combine_chunks().flatten().to_numpy()
            bad += int((~np.isfinite(a)).any())
        check(bad == 0, f"{rel}: {len(layer_cols)} columns, all finite in float16")
    for rel in ["egemaps/functionals.parquet", "text/mpnet.parquet"]:
        t = pq.read_table(root / rel)
        check(t.column("segment_id").to_pylist() == ids, f"{rel}: rows aligned with segments")
    eg = pd.read_parquet(root / "egemaps/functionals.parquet")
    check(eg.shape[1] - 1 == 88 and bool(np.isfinite(eg.drop(columns="segment_id").values).all()),
          f"egemaps: {eg.shape[1] - 1} functionals, all finite")

    # frames vs pooled mean for one segment per session
    man = json.loads((root / "manifest.json").read_text())
    layers = man["config"]["models"]["frame_layers"]
    frame_sessions = {int(p.stem) for p in (root / "whisper_small" / "frames").glob("*.safetensors")}
    check(len(frame_sessions) > 0, f"frame files present locally for {len(frame_sessions)} sessions")
    for model in ["whisper_small", "hubert_base"]:
        worst = 0.0
        for sess, sid in seg.groupby("session_id").segment_id.first().items():
            if sess not in frame_sessions:
                continue
            fr = load_file(root / model / "frames" / f"{sess}.safetensors")
            n_expected = int((seg.session_id == sess).sum()) * len(layers)
            if len(fr) != n_expected:
                check(False, f"{model}/frames/{sess}: {len(fr)} arrays, expected {n_expected}")
            for k in layers:
                _, m = read_layer(root / model / "pooled.parquet", "mean", k)
                pooled = m[ids.index(sid)]
                frames = fr[f"{sid}/layer_{k:02d}"].astype(np.float32)
                worst = max(worst, float(np.abs(frames.mean(0) - pooled).max() / (np.abs(pooled).max() + 1e-6)))
        check(worst < 0.02, f"{model}: frame mean matches pooled mean (max rel err {worst:.4f})")

    # frame counts: whisper trims to ceil(dur*50); hubert ~ dur*50 (conv receptive field)
    first = seg[seg.session_id.isin(frame_sessions)].iloc[0]
    sid, d = first.segment_id, first.dur_s
    wf = load_file(root / "whisper_small/frames" / f"{first.session_id}.safetensors")[f"{sid}/layer_00"]
    hf = load_file(root / "hubert_base/frames" / f"{first.session_id}.safetensors")[f"{sid}/layer_00"]
    check(abs(wf.shape[0] - d * 50) <= 1 and abs(hf.shape[0] - d * 50) <= 1,
          f"frame counts for {d:.2f}s: whisper {wf.shape[0]}, hubert {hf.shape[0]}")

    # v2: every participant row after the interview starts is in exactly one segment
    if "intervals" in seg.columns:
        bad = []
        for sess, g in seg.groupby("session_id"):
            st = man["segmentation_stats"][str(sess)]
            rows = [r for turn in g.groupby("turn_idx").merged_from.first() for r in turn]
            if len(rows) != len(set(rows)) or len(rows) != st["participant_rows"] - len(st["rows_dropped"]):
                bad.append(sess)
        check(not bad, f"every participant row (after the interview starts) is in exactly one segment; bad: {bad[:5]}")
        dur = seg.intervals.map(lambda iv: sum(e - s for s, e in iv))
        check(bool(np.allclose(dur, seg.dur_s, atol=2e-3)), "dur_s equals the total length of the intervals")
        check(bool((seg.spliced == (seg.intervals.map(len) > 1)).all()), "spliced is set exactly when a segment has >1 interval")
        n_short = man["config"]["segmentation"]["min_dur_s"]
        print(f"  info {int((seg.dur_s < n_short).sum())} segments shorter than {n_short} s "
              f"(sessions whose only turn is short); {int(seg.spliced.sum())} spliced")

    # v3: E-DAIC columns and labels
    if "transcript_source" in seg.columns:
        ses = seg.groupby("session_id").first()
        need = ["daicwoz_split", "edaic_split", "agent", "phq8_score", "phq8_binary", "edaic_phq8_binary",
                "daicwoz_phq8_binary", "gender", "age", "ptsd_binary", "ptsd_severity", "asr_confidence"]
        check(all(c in seg for c in need), "v3 label columns present")
        check(bool((ses.phq8_binary == (ses.phq8_score >= 10).astype(int)).all()), "phq8_binary == (phq8_score >= 10)")
        check(bool((ses.agent == np.where(ses.index >= 600, "ai", "woz")).all()), "agent matches session id range")
        check(bool(ses.edaic_split.notna().all()) and bool(ses.loc[ses.index >= 600, "daicwoz_split"].isna().all()),
              "every session has an E-DAIC split; AI sessions have no DAIC-WOZ split")
        items = ses[[f"phq8_item_{k}" for k in range(1, 9)]]
        has = items.notna().all(axis=1)
        check(bool((items[has].sum(axis=1) == ses.loc[has, "phq8_score"]).all()),
              f"PHQ-8 items sum to the score ({int(has.sum())} sessions with items)")
        asr = seg.transcript_source == "asr"
        check(bool(seg.loc[asr, "asr_confidence"].notna().all() and seg.loc[~asr, "asr_confidence"].isna().all()),
              "asr_confidence set exactly for ASR-transcript segments")
        intro = man.get("edaic_intro", {})
        if intro:
            meth = pd.Series([v.get("intro_method", "template") for v in intro.values()]).value_counts().to_dict()
            print(f"  info E-DAIC interview start found in {len(intro)} sessions by: {meth}")
        print(f"  info sessions: {ses.agent.value_counts().to_dict()}; transcripts: "
              f"{ses.transcript_source.value_counts().to_dict()}")

    # audio: clip == model input length, and == the matching slice of the session FLAC
    clip_dir = root / "audio" / "segments"
    if clip_dir.exists():
        import io

        import soundfile as sf

        worst, n = 0, 0
        for p in sorted(clip_dir.glob("*.parquet")):
            sess = int(p.stem)
            full, sr = sf.read(root / "audio" / "sessions" / f"{sess}.flac", dtype="float32")
            t = pq.read_table(p)
            g = seg[seg.session_id == sess].set_index("segment_id")
            check(t.column("segment_id").to_pylist() == g.index.tolist(), f"audio/segments/{sess}: rows match segments")
            for sid, clip in zip(t.column("segment_id").to_pylist(), t.column("audio").to_pylist()):
                wav, _ = sf.read(io.BytesIO(clip["bytes"]), dtype="float32")
                ref = np.concatenate([full[int(round(a * sr)): int(round(b * sr))] for a, b in g.at[sid, "intervals"]])
                worst = max(worst, abs(len(wav) - len(ref)))
                if len(wav) == len(ref) and not np.array_equal(wav, ref):
                    worst = max(worst, 10 ** 6)
                n += 1
        check(worst == 0, f"audio: {n} clips identical to their intervals cut from the session FLAC")

    print("\nprobe: session-grouped CV segment-level AUC for PHQ8_Binary (n_sessions=%d)" % seg.session_id.nunique())
    y, g = seg.phq8_binary.values, seg.session_id.values
    for rel in LAYERED:
        aucs = []
        n_layers = len([c for c in pq.read_schema(root / rel).names if c.startswith("mean_")])
        for k in range(n_layers):
            _, X = read_layer(root / rel, "mean", k)
            aucs.append(loso_auc(X, y, g))
        print(f"  {rel:32s} " + " ".join(f"{a:.2f}" for a in aucs))
    X = eg.drop(columns="segment_id").values
    print(f"  {'egemaps':32s} {loso_auc(X, y, g):.2f}")

    print("\nFAILED" if check.failed else "\nall checks passed")
    sys.exit(1 if check.failed else 0)


if __name__ == "__main__":
    main()
