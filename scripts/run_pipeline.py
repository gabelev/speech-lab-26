"""End-to-end pipeline: download -> segment -> extract -> write (and optionally push) the HF dataset.

    python scripts/run_pipeline.py --config configs/sample.yaml [--push]
    python scripts/run_pipeline.py --config configs/full.yaml --push

Sessions are processed one at a time (the next download is prefetched in the background),
so memory and disk stay flat however many sessions there are. Every finished session
leaves a marker in <output.dir>/cache/done/, and a rerun skips those, so an interrupted
run resumes where it stopped.

With ``output.frames_upload_every: N`` and ``--push``, frame-level files and audio are
uploaded to the HF repo every N sessions and deleted locally. Otherwise they stay in the
output folder and are uploaded with everything else at the end.

``output.bulk_store: gs://<bucket>/<prefix>`` sends those frame and audio files to
a private bucket instead of the HF repo (for when the HF org's storage is full); the manifest
lists them and ``EmbeddingDataset.from_hub`` fetches them from there.

``output.hf_revision`` (e.g. ``v2``) sends every upload to that branch of the repo instead
of ``main``, so a release can be staged without touching what users load by default;
``scripts/promote_release.py`` then copies it onto ``main`` and tags it.

``--shard i/n`` processes only every n-th session (offset i), for parallel runs that share
an output repo; run once more without --shard (and with --assemble-only) to build the
final tables after all shards have finished and synced their caches.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import time
import urllib.error
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
import yaml
from huggingface_hub import HfApi
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from speechlab import daicwoz, edaic, store  # noqa: E402
from speechlab.segment import Segment, segment_session, slice_audio  # noqa: E402
from speechlab.bulkstore import BulkStore  # noqa: E402

SSL_KINDS = {"whisper_small": "whisper", "hubert_base": "hubert"}
# Per-segment columns written to the per-session cache. Session-level labels are joined in
# assemble(), so a relabelling never needs a session to be reprocessed.
SEG_COLS = ["segment_id", "session_id", "turn_idx", "sub_idx", "start_s", "end_s", "dur_s", "intervals", "text",
            "merged_from", "n_short_merged", "spliced", "text_split_approx", "transcript_source", "asr_confidence"]
LABEL_COLS = ["split", "daicwoz_split", "edaic_split", "agent", "phq8_score", "phq8_binary", "daicwoz_phq8_binary",
              "edaic_phq8_binary", "gender", "age", "ptsd_binary", "ptsd_severity",
              *[f"phq8_item_{k}" for k in range(1, 9)]]
FETCH_ERRORS = (zipfile.BadZipFile, tarfile.TarError, EOFError, zlib.error, urllib.error.HTTPError, RuntimeError)
SR = 16000
# HF `datasets` feature metadata so the hub viewer (and datasets.load_dataset) treat the
# column as playable audio.
CLIP_FEATURES = {"info": {"features": {
    "segment_id": {"dtype": "string", "_type": "Value"},
    "session_id": {"dtype": "int64", "_type": "Value"},
    "dur_s": {"dtype": "float64", "_type": "Value"},
    "spliced": {"dtype": "bool", "_type": "Value"},
    "text": {"dtype": "string", "_type": "Value"},
    "audio": {"sampling_rate": SR, "_type": "Audio"}}}}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def resolve_revisions(cfg: dict) -> dict:
    api = HfApi()
    out = {}
    for group in ("models", "text_models"):
        for key, m in cfg[group].items():
            if not isinstance(m, dict):
                continue
            rev = m["revision"]
            if not re.fullmatch(r"[0-9a-f]{40}", rev):
                rev = api.model_info(m["id"], revision=rev).sha
            out[key] = {"id": m["id"], "revision": rev}
    return out


def load_audio(path: Path) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    assert sr == 16000, f"{path}: expected 16 kHz, got {sr}"
    return wav


def flac_bytes(wav: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wav, SR, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def write_audio(s: int, audio: np.ndarray, segs: list[Segment], hf_dir: Path) -> None:
    """Full session as FLAC plus one FLAC clip per segment (participant speech only)."""
    sdir, cdir = hf_dir / "audio" / "sessions", hf_dir / "audio" / "segments"
    sdir.mkdir(parents=True, exist_ok=True)
    cdir.mkdir(parents=True, exist_ok=True)
    sf.write(sdir / f"{s}.flac", audio, SR, format="FLAC", subtype="PCM_16")
    clips = [{"bytes": flac_bytes(slice_audio(audio, seg)), "path": f"{seg.segment_id}.flac"} for seg in segs]
    table = pa.table({
        "segment_id": [seg.segment_id for seg in segs],
        "session_id": pa.array([s] * len(segs), pa.int64()),
        "dur_s": [round(seg.dur_s, 3) for seg in segs],
        "spliced": [seg.spliced for seg in segs],
        "text": [seg.text for seg in segs],
        "audio": pa.array(clips, pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
    }).replace_schema_metadata({"huggingface": json.dumps(CLIP_FEATURES)})
    pq.write_table(table, cdir / f"{s}.parquet")


class Source:
    """Where a session's audio and transcript come from: a DAIC-WOZ zip or an E-DAIC tarball."""

    def __init__(self, name: str, module, base_url: str, data_dir: Path):
        self.name, self.mod, self.base_url, self.data_dir = name, module, base_url, data_dir

    def fetch(self, s: int) -> None:
        self.mod.fetch_session(self.base_url, self.data_dir, s)

    def audio_path(self, s: int) -> Path:
        return self.mod.audio_path(self.data_dir, s)

    def transcript(self, s: int) -> pd.DataFrame:
        return self.mod.load_transcript(self.data_dir, s)


def fetch_with_retry(src: Source, s: int, tries: int = 4) -> None:
    for k in range(tries):
        try:
            src.fetch(s)
            return
        except Exception as e:  # network hiccups
            if k == tries - 1:
                raise
            log(f"download {s} failed ({e!r}); retrying")
            time.sleep(10 * (k + 1))


class AsrPrep:
    """What ASR (E-DAIC) transcripts need before segmentation: the Ellie-voice detector and
    reference clips of Ellie's opening line, cut from sessions named in the config."""

    def __init__(self, ecfg: dict, src: Source, smile, whisper_rev: dict):
        from speechlab.intro import WhisperTranscriber
        from speechlab.speaker import EllieDetector

        self.detector = EllieDetector.load(ROOT / ecfg["ellie_detector"])
        self.smile = smile
        self.transcribe = WhisperTranscriber(whisper_rev["id"], whisper_rev["revision"])
        self.templates = {}
        for name, (s, a, b) in ecfg["intro_templates"].items():
            fetch_with_retry(src, int(s))
            x = load_audio(src.audio_path(int(s)))
            self.templates[name] = x[int(a * SR): int(b * SR)].copy()


class Extractors:
    """All models loaded once."""

    def __init__(self, revs: dict):
        from speechlab.extract_other import EGeMAPS, RobertaLayers, SentenceEmb
        from speechlab.extract_ssl import SSLExtractor

        self.ssl = {k: SSLExtractor(kind, revs[k]["id"], revs[k]["revision"]) for k, kind in SSL_KINDS.items()}
        self.egemaps = EGeMAPS()
        self.roberta = RobertaLayers(revs["roberta_base"]["id"], revs["roberta_base"]["revision"])
        self.mpnet = SentenceEmb(revs["mpnet"]["id"], revs["mpnet"]["revision"])


def process_session(s: int, cfg: dict, ex: Extractors, src: Source, asr: "AsrPrep | None",
                    cache: Path, hf_dir: Path, revs: dict) -> int:
    audio = load_audio(src.audio_path(s))
    tr = src.transcript(s)
    scfg = dict(cfg["segmentation"])
    is_asr = src.name == "edaic"
    st_extra = {}
    if is_asr:
        tr, st_extra = edaic.prepare_transcript(tr, audio, asr.detector, asr.smile, asr.templates, scfg,
                                                asr.transcribe)
        scfg["span_max_gap_s"] = scfg["asr_span_gap_s"]
        conv = edaic.source_audio(src.data_dir, s)
        if conv:
            st_extra["source_audio"] = conv
    segs, st = segment_session(s, tr[["start_time", "stop_time", "speaker", "value"]], audio, scfg)
    st.update(st_extra, source=src.name)
    rows = []
    for seg in segs:
        d = asdict(seg)
        conf = float(tr.loc[seg.merged_from, "confidence"].mean()) if is_asr else None
        d.update(segment_id=seg.segment_id, start_s=seg.start_s, end_s=seg.end_s, dur_s=round(seg.dur_s, 3),
                 transcript_source="asr" if is_asr else "manual", asr_confidence=conf)
        rows.append(d)
    (cache / "segments").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=SEG_COLS).to_parquet(cache / "segments" / f"{s}.parquet", index=False)

    frame_layers = cfg["models"]["frame_layers"]
    timing = {}
    for key, ext in ex.ssl.items():
        t0 = time.time()
        means, stds, frames = [], [], {}
        for seg in segs:
            hs = ext.hidden_states(slice_audio(audio, seg))
            means.append(hs.mean(dim=1).numpy())
            stds.append(hs.std(dim=1, unbiased=False).numpy())
            for k in frame_layers:
                frames[f"{seg.segment_id}/layer_{k:02d}"] = hs[k].numpy().astype(np.float16)
        (cache / key).mkdir(parents=True, exist_ok=True)
        np.savez(cache / key / f"{s}_pooled.npz", mean=np.stack(means), std=np.stack(stds))
        fdir = hf_dir / key / "frames"
        fdir.mkdir(parents=True, exist_ok=True)
        save_file(frames, fdir / f"{s}.safetensors", metadata={
            "model": revs[key]["id"], "revision": revs[key]["revision"],
            "frame_rate_hz": "50", "layers": json.dumps(frame_layers)})
        timing[key] = round(time.time() - t0, 1)

    t0 = time.time()
    eg = pd.DataFrame([ex.egemaps(slice_audio(audio, seg)) for seg in segs])
    eg.insert(0, "segment_id", [seg.segment_id for seg in segs])
    (cache / "egemaps").mkdir(parents=True, exist_ok=True)
    eg.to_parquet(cache / "egemaps" / f"{s}.parquet", index=False)
    texts = [seg.text for seg in segs]
    (cache / "text").mkdir(parents=True, exist_ok=True)
    np.save(cache / "text" / f"{s}_roberta.npy", ex.roberta(texts))
    np.save(cache / "text" / f"{s}_mpnet.npy", ex.mpnet(texts))
    timing["egemaps_text"] = round(time.time() - t0, 1)

    t0 = time.time()
    write_audio(s, audio, segs, hf_dir)
    timing["audio"] = round(time.time() - t0, 1)

    st["timing_s"] = timing
    (cache / "done").mkdir(parents=True, exist_ok=True)
    (cache / "done" / f"{s}.json").write_text(json.dumps(st))  # written last = session complete
    return len(segs)


def ensure_private_repo(api: HfApi, repo: str, private: bool) -> None:
    api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
    assert api.repo_info(repo, repo_type="dataset").private, f"{repo} is not private; refusing to upload"


INCREMENTAL = ["*/frames/*.safetensors", "audio/sessions/*.flac", "audio/segments/*.parquet"]


def upload_frames(api: HfApi, repo: str, hf_dir: Path, ledger: Path, revision: str | None = None,
                  bulk: "BulkStore | None" = None) -> None:
    """Upload per-session frame and audio files, then delete them locally.

    With a bulk store (``output.bulk_store``) they go to that bucket instead of the HF repo and
    are listed in <cache>/bulk_files.txt, which ``assemble`` writes into the manifest."""
    files = sorted(p for pat in INCREMENTAL for p in hf_dir.glob(pat))
    if not files:
        return
    n_sessions = len({p.stem for p in files})
    if bulk:
        with (ledger.parent / "bulk_files.txt").open("a") as f:
            for p in files:
                rel = str(p.relative_to(hf_dir))
                bulk.upload(p, rel)
                f.write(rel + "\n")
                f.flush()
    else:
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(hf_dir), revision=revision,
                          allow_patterns=INCREMENTAL,
                          commit_message=f"Frame-level outputs and audio for {n_sessions} sessions")
    with ledger.open("a") as f:
        for p in files:
            f.write(str(p.relative_to(hf_dir)) + "\n")
            p.unlink()
    log(f"uploaded {len(files)} frame/audio files" + (f" to {bulk.uri}" if bulk else ""))


def reuse_release(rcfg: dict, sessions: list[int], cache: Path) -> list[int]:
    """Fill the per-session cache for ``sessions`` from an earlier release instead of reprocessing.

    Used when the audio and transcript of those sessions are unchanged (checked with
    scripts/compare_edaic_audio.py). Pooled vectors are copied exactly (float16 in, float16 out).
    Frame and audio files are not touched here: the staging branch is created from the
    release, so it already holds them."""
    from huggingface_hub import snapshot_download

    todo = [s for s in sessions if not (cache / "done" / f"{s}.json").exists()]
    if not todo:
        return []
    root = Path(snapshot_download(rcfg["repo"], repo_type="dataset", revision=rcfg["revision"],
                                  ignore_patterns=["*/frames/*", "audio/*"]))
    man = json.loads((root / "manifest.json").read_text())
    seg = pd.read_parquet(root / "segments.parquet")
    have = set(seg.session_id)
    missing = [s for s in todo if s not in have]
    if missing:
        raise SystemExit(f"reuse: sessions {missing} are not in {rcfg['repo']}@{rcfg['revision']}")
    seg["transcript_source"], seg["asr_confidence"] = "manual", None
    pos = {s: np.flatnonzero(seg.session_id.to_numpy() == s) for s in todo}

    def layered(path: Path, name: str) -> np.ndarray:
        t = pq.read_table(path)
        cols = sorted(c for c in t.column_names if c.startswith(f"{name}_l"))
        return np.stack([np.stack(t.column(c).to_numpy(zero_copy_only=False)) for c in cols], axis=1)

    for d in ["segments", "egemaps", "text", "done", *SSL_KINDS]:
        (cache / d).mkdir(parents=True, exist_ok=True)
    pooled = {k: (layered(root / k / "pooled.parquet", "mean"), layered(root / k / "pooled.parquet", "std"))
              for k in SSL_KINDS}
    eg = pd.read_parquet(root / "egemaps" / "functionals.parquet")
    rob = layered(root / "text" / "roberta_base.parquet", "mean")
    mp = pq.read_table(root / "text" / "mpnet.parquet").column("emb").to_numpy(zero_copy_only=False)
    for s in todo:
        i = pos[s]
        seg.iloc[i][SEG_COLS].to_parquet(cache / "segments" / f"{s}.parquet", index=False)
        for k, (m, sd) in pooled.items():
            np.savez(cache / k / f"{s}_pooled.npz", mean=m[i], std=sd[i])
        eg.iloc[i].to_parquet(cache / "egemaps" / f"{s}.parquet", index=False)
        np.save(cache / "text" / f"{s}_roberta.npy", rob[i])
        np.save(cache / "text" / f"{s}_mpnet.npy", np.stack(mp[i]).astype(np.float32))
        st = dict(man["segmentation_stats"][str(s)], source="daicwoz",
                  reused_from=f"{rcfg['repo']}@{rcfg['revision']}")
        (cache / "done" / f"{s}.json").write_text(json.dumps(st))
    return todo


def build_labels(cfg: dict, sources: dict[str, Source], session_source: dict[int, str]) -> pd.DataFrame:
    """One row per session with every label column, from DAIC-WOZ and (if configured) E-DAIC."""
    dl = daicwoz.load_labels(sources["daicwoz"].data_dir)
    out = pd.DataFrame(index=pd.Index(sorted(session_source), name="session_id"))
    out["daicwoz_split"] = dl["split"].reindex(out.index)
    out["daicwoz_phq8_binary"] = dl["phq8_binary"].reindex(out.index).astype("Int64")
    out["phq8_score"] = dl["phq8_score"].reindex(out.index)
    out["gender"] = dl["gender"].reindex(out.index)
    if "edaic" in sources:
        el = edaic.load_labels(sources["edaic"].data_dir).reindex(out.index)
        both = out["phq8_score"].notna() & el["phq8_score"].notna()
        if (out.loc[both, "phq8_score"] != el.loc[both, "phq8_score"]).any():
            raise SystemExit("DAIC-WOZ and E-DAIC PHQ-8 scores disagree")
        out["phq8_score"] = out["phq8_score"].fillna(el["phq8_score"])
        out["gender"] = out["gender"].fillna(el["gender"])
        for c in ["edaic_split", "edaic_phq8_binary", "age", "ptsd_binary", "ptsd_severity",
                  *[f"phq8_item_{k}" for k in range(1, 9)]]:
            out[c] = el[c]
    for c in LABEL_COLS:
        if c not in out:
            out[c] = None
    out["split"] = out["daicwoz_split"]  # v1/v2 name, kept so existing code keeps working
    out["agent"] = np.where(out.index >= 600, "ai", "woz")
    out["phq8_score"] = out["phq8_score"].astype("Int64")
    out["phq8_binary"] = (out["phq8_score"] >= 10).astype("Int64")  # one definition for every session
    out["gender"] = out["gender"].astype("Int64")
    return out[LABEL_COLS]


def assemble(cfg: dict, cfg_text: str, sessions: list[int], cache: Path, hf_dir: Path, revs: dict,
             labels: pd.DataFrame) -> int:
    seg = pd.concat([pd.read_parquet(cache / "segments" / f"{s}.parquet") for s in sessions], ignore_index=True)
    seg = seg[[c for c in SEG_COLS if c in seg]].join(labels, on="session_id")
    for c in SEG_COLS:  # caches written by older code lack the newest columns
        if c not in seg:
            seg[c] = "manual" if c == "transcript_source" else None
    ids = seg.segment_id.tolist()
    hf_dir.mkdir(parents=True, exist_ok=True)
    seg.to_parquet(hf_dir / "segments.parquet", index=False)
    for key in SSL_KINDS:
        npz = [np.load(cache / key / f"{s}_pooled.npz") for s in sessions]
        store.write_layered(hf_dir / key / "pooled.parquet", ids,
                            {"mean": np.concatenate([z["mean"] for z in npz]),
                             "std": np.concatenate([z["std"] for z in npz])})
    (hf_dir / "egemaps").mkdir(parents=True, exist_ok=True)
    pd.concat([pd.read_parquet(cache / "egemaps" / f"{s}.parquet") for s in sessions], ignore_index=True) \
        .to_parquet(hf_dir / "egemaps" / "functionals.parquet", index=False)
    store.write_layered(hf_dir / "text" / "roberta_base.parquet", ids,
                        {"mean": np.concatenate([np.load(cache / "text" / f"{s}_roberta.npy") for s in sessions])})
    store.write_vectors(hf_dir / "text" / "mpnet.parquet", ids, "emb",
                        np.concatenate([np.load(cache / "text" / f"{s}_mpnet.npy") for s in sessions]),
                        dtype=np.float32)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "scripts", "configs"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    stats = {str(s): json.loads((cache / "done" / f"{s}.json").read_text()) for s in sessions}
    manifest = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "code_commit": commit + ("-dirty" if dirty else ""),
        "config_sha256": hashlib.sha256(cfg_text.encode()).hexdigest(),
        "config": cfg,
        "models": revs,
        "libraries": {p: version(p) for p in ["torch", "transformers", "opensmile", "sentence-transformers",
                                              "librosa", "numpy", "pyarrow"]},
        "sessions": sessions,
        "segmentation_stats": stats,
        "n_segments": len(ids),
        "dataset_version": cfg["output"].get("dataset_version"),
    }
    if cfg.get("edaic"):  # ship the speaker detector used on the ASR transcripts with the data it shaped
        (hf_dir / "edaic").mkdir(parents=True, exist_ok=True)
        (hf_dir / "edaic" / "ellie_detector.json").write_text((ROOT / cfg["edaic"]["ellie_detector"]).read_text())
        manifest["edaic_intro"] = {s: {k: stats[str(s)].get(k) for k in ("interview_start_s", "intro_method",
                                                                         "intro_detail", "intro_score",
                                                                         "source_audio")}
                                   for s in sessions if stats[str(s)].get("source") == "edaic"}
    bulk_list = cache / "bulk_files.txt"
    if bulk_list.exists():  # frame/audio files that went to the overflow bucket instead of the HF repo
        manifest["bulk_store"] = {"uri": cfg["output"]["bulk_store"],
                                  "files": sorted(set(bulk_list.read_text().split()))}
    (hf_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    ses = seg.groupby("session_id").first()
    n_dep = int(ses.phq8_binary.sum())
    parts = []
    for scheme in ["daicwoz_split", "edaic_split"]:
        by = ses[scheme].value_counts().to_dict()
        if by:
            parts.append(f"{scheme.split('_')[0].replace('daicwoz', 'DAIC-WOZ').replace('edaic', 'E-DAIC')} splits: "
                         f"train {by.get('train', 0)}, dev {by.get('dev', 0)}, test {by.get('test', 0)}")
    summary = (f"It covers {len(ids)} participant segments from {len(sessions)} sessions "
               f"({n_dep} with PHQ-8 ≥ 10; {'; '.join(parts)}).")
    if len(sessions) <= 10:
        summary += (f" Sessions: {', '.join(map(str, sessions))}. This is a small test batch for exercising the "
                    "pipeline and probe code, far too small for meaningful results.")
    card = (ROOT / "scripts" / "dataset_card.md").read_text()
    for k, v in {"{{SUMMARY}}": summary, "{{REPO}}": cfg["output"]["hf_repo"],
                 "{{TITLE}}": ("DAIC-WOZ / E-DAIC segment embeddings" if "edaic" in cfg else "DAIC-WOZ segment embeddings")
                 + (" (sample)" if len(sessions) <= 10 else "")}.items():
        card = card.replace(k, v)
    (hf_dir / "README.md").write_text(card)
    return len(ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/sample.yaml"))
    ap.add_argument("--push", action="store_true", help="upload to the HF repo")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--shard", default=None, help="i/n: process only sessions[i::n]")
    ap.add_argument("--assemble-only", action="store_true")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    cfg_text = Path(args.config).read_text()
    cfg = yaml.safe_load(cfg_text)
    dcfg, ocfg, ecfg = cfg["dataset"], cfg["output"], cfg.get("edaic")
    out_dir = ROOT / ocfg["dir"]
    hf_dir, cache = out_dir / "hf", out_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    sources = {"daicwoz": Source("daicwoz", daicwoz, dcfg["base_url"], ROOT / dcfg["data_dir"])}
    daicwoz.fetch_meta(dcfg["base_url"], sources["daicwoz"].data_dir)
    dl = daicwoz.load_labels(sources["daicwoz"].data_dir)
    dsess = sorted(dl.index) if dcfg["sessions"] == "all" else list(dcfg["sessions"])
    session_source = {int(s): "daicwoz" for s in dsess if s not in set(dcfg["exclude"])}
    if ecfg:
        sources["edaic"] = Source("edaic", edaic, ecfg["base_url"], ROOT / ecfg["data_dir"])
        edaic.fetch_meta(ecfg["base_url"], sources["edaic"].data_dir)
        el = edaic.load_labels(sources["edaic"].data_dir)
        ai = sorted(s for s in el.index if s >= 600) if ecfg["ai_sessions"] == "all" else list(ecfg["ai_sessions"])
        for s in [*ecfg.get("asr_sessions", []), *ai]:
            if int(s) in session_source:
                raise SystemExit(f"session {s} is listed for both DAIC-WOZ and E-DAIC")
            session_source[int(s)] = "edaic"
    sessions = sorted(session_source)
    labels = build_labels(cfg, sources, session_source)
    todo = sessions
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        todo = sessions[i::n]
    revs = resolve_revisions(cfg)
    log(f"{len(sessions)} sessions in config, {len(todo)} in this run; revisions {json.dumps(revs)}")

    api = HfApi() if args.push else None
    repo = ocfg["hf_repo"]
    every = ocfg.get("frames_upload_every")
    ledger = cache / "uploaded_frames.txt"
    revision = ocfg.get("hf_revision")
    bulk = BulkStore(ocfg["bulk_store"]) if args.push and ocfg.get("bulk_store") else None
    if api:
        ensure_private_repo(api, repo, ocfg["private"])
        if revision:
            # start the staging branch from the reused release, so its frame and audio files are already there
            base = (cfg.get("reuse") or {}).get("revision")
            if base:  # the branch API wants a commit, not a tag
                base = api.dataset_info(repo, revision=base).sha
            api.create_branch(repo, branch=revision, repo_type="dataset", exist_ok=True, revision=base)

    if cfg.get("reuse") and not args.assemble_only:
        rs = [s for s in todo if session_source[s] == "daicwoz"]
        got = reuse_release(cfg["reuse"], rs, cache)
        if got:
            log(f"reused {len(got)} sessions from {cfg['reuse']['repo']}@{cfg['reuse']['revision']}")

    pending = [s for s in todo if not (cache / "done" / f"{s}.json").exists()]
    log(f"{len(todo) - len(pending)} already done, {len(pending)} to process")
    if pending and not args.assemble_only:
        ex = Extractors(revs)
        asr = AsrPrep(ecfg, sources["edaic"], ex.egemaps, revs["whisper_small"]) if any(session_source[s] == "edaic" for s in pending) else None
        pool = ThreadPoolExecutor(max_workers=1)
        src_of = {s: sources[session_source[s]] for s in pending}
        fut = pool.submit(fetch_with_retry, src_of[pending[0]], pending[0])
        t_start, n_segs = time.time(), 0
        for j, s in enumerate(pending):
            try:
                fut.result()
                fetch_err = None
            except FETCH_ERRORS as e:  # the server's copy is broken or missing: record it and move on
                fetch_err = e
            if j + 1 < len(pending):
                fut = pool.submit(fetch_with_retry, src_of[pending[j + 1]], pending[j + 1])
            if fetch_err is not None:
                (cache / "failed").mkdir(exist_ok=True)
                (cache / "failed" / f"{s}.json").write_text(json.dumps({"reason": f"download: {fetch_err!r}"}))
                log(f"session {s} skipped: source zip unreadable ({fetch_err!r})")
                continue
            t0 = time.time()
            n = process_session(s, cfg, ex, src_of[s], asr, cache, hf_dir, revs)
            n_segs += n
            if not dcfg.get("keep_wav", True):
                src_of[s].audio_path(s).unlink(missing_ok=True)
            el = time.time() - t_start
            eta = el / (j + 1) * (len(pending) - j - 1)
            log(f"session {s} ({j + 1}/{len(pending)}): {n} segments in {time.time() - t0:.0f}s; "
                f"elapsed {el / 3600:.2f}h, eta {eta / 3600:.2f}h")
            if api and every and (j + 1) % every == 0:
                upload_frames(api, repo, hf_dir, ledger, revision, bulk)
        pool.shutdown()
        if api and every:
            upload_frames(api, repo, hf_dir, ledger, revision, bulk)

    if args.shard:
        log("shard finished; run with --assemble-only once all shards are done")
        return
    failed = {int(p.stem): json.loads(p.read_text())["reason"] for p in sorted((cache / "failed").glob("*.json"))
              if not (cache / "done" / p.name).exists()}
    if failed:
        log(f"skipping {len(failed)} sessions whose source data is broken: {sorted(failed)}")
        sessions = [s for s in sessions if s not in failed]
        cfg["failed_sessions"] = {str(k): v for k, v in failed.items()}
    missing = [s for s in sessions if not (cache / "done" / f"{s}.json").exists()]
    if missing:
        log(f"not assembling: {len(missing)} sessions unfinished, e.g. {missing[:5]}")
        sys.exit(1)
    n = assemble(cfg, cfg_text, sessions, cache, hf_dir, revs, labels)
    log(f"assembled {hf_dir} ({n} segments, {len(sessions)} sessions)")
    if api:
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(hf_dir), revision=revision,
                          commit_message=f"Embeddings for {len(sessions)} sessions")
        log(f"pushed to https://huggingface.co/datasets/{repo}" + (f" (branch {revision})" if revision else ""))


if __name__ == "__main__":
    main()
