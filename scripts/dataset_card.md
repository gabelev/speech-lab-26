---
license: other
license_name: daic-woz-and-e-daic-eula
pretty_name: "{{TITLE}}"
tags: [speech, depression, embeddings, whisper, hubert, egemaps, audio]
configs:
  - config_name: segments
    default: true
    data_files: segments.parquet
  - config_name: audio_clips
    data_files: audio/segments/*.parquet
---

# {{TITLE}}

> **Restricted data.** These files are derived from the DAIC-WOZ corpus and, from v3.0, the Extended DAIC
> (E-DAIC) corpus, both from USC ICT. They include participant audio, transcripts and PHQ-8/PTSD labels. Access is
> limited to people who have signed the DAIC-WOZ EULA **and** the E-DAIC EULA. Do not redistribute these files,
> make this repo public, or copy them anywhere else.

Segment-level embeddings and audio for the RFC *"DAIC-WOZ Embedding Generation"*. {{SUMMARY}}

Code: https://github.com/gabelev/speech-lab-26. The easiest way to read these files is `speechlab.load.EmbeddingDataset`.

## Versions

Versions are git tags on this repo. Load one with `revision=`.

| tag | short turns (< 1 s) | audio | notes |
|---|---|---|---|
| `v3.0` (current `main`) | as v2.0 | as v2.0 | adds E-DAIC: 86 AI-interviewer sessions and 8 recovered WoZ sessions, from E-DAIC ASR transcripts (273 sessions). The 179 v2.0 sessions are unchanged. New label, split and source columns |
| `v2.0` | merged into the nearest participant turn (spliced across Ellie's lines when needed) | full sessions (FLAC) + one clip per segment | new columns: `intervals`, `n_short_merged`, `spliced` |
| `v1.0` | dropped (24% of transcript rows) | none | |

## Join key

Every table has `segment_id = "{session}_{turn_idx:04d}_{sub_idx}"`. All tables have the same rows in the same order.

## Files

| path | contents |
|---|---|
| `segments.parquet` | `segment_id, session_id, turn_idx, sub_idx, start_s, end_s, dur_s, intervals, text, merged_from, n_short_merged, spliced, text_split_approx, transcript_source, asr_confidence`, then the session labels (see below) |
| `whisper_small/pooled.parquet` | `mean_l00..mean_l12`, `std_l00..std_l12`: 768-d float16 per layer. Whisper-small **encoder** with padding frames trimmed |
| `hubert_base/pooled.parquet` | same layout, HuBERT Base (ls960), batch size 1 |
| `{whisper_small,hubert_base}/frames/<session>.safetensors` | frame-level float16 `[T, 768]` for layers 0, 6, 12, key `"<segment_id>/layer_XX"`, 50 frames/s |
| `egemaps/functionals.parquet` | 88 eGeMAPSv02 functionals (openSMILE) on the same segment audio |
| `text/roberta_base.parquet` | `mean_l00..mean_l12`: RoBERTa-base token-mean per hidden state over the segment transcript |
| `text/mpnet.parquet` | `emb`: all-mpnet-base-v2 sentence embedding (float32) |
| `audio/sessions/<session>.flac` | the whole interview (participant and Ellie), 16 kHz mono, lossless |
| `audio/segments/<session>.parquet` | one FLAC clip per segment (`audio`), exactly the audio the models saw, plus `segment_id, session_id, dur_s, spliced, text`. You can play these in the dataset viewer's `audio_clips` config |
| `edaic/ellie_detector.json` | the Ellie-voice detector used to clean E-DAIC ASR transcripts (scaler, coefficients, thresholds, evaluation) |
| `manifest.json` | dataset version, model ids and commit shas, code commit, full config, library versions, per-session segmentation stats, E-DAIC interview start times and source audio format (`edaic_intro`), the files held in the overflow bucket (`bulk_store`), known issues (`known_issues`) |

Layer 0 is the pre-transformer output and layers 1–12 are the transformer blocks. For the Whisper encoder, layer 12 comes after the final layer norm.

### Frame and audio files in the overflow bucket (v3.0)

This repo's organization ran out of Hugging Face storage during the v3 run, so the frame files of
**33 sessions** (the last E-DAIC AI sessions processed), and the audio of 23 of them, are in a private Google Cloud Storage bucket instead, under the
same relative paths. `manifest.json` lists them under `bulk_store` (`uri` and `files`). Every table is on Hugging Face.

- `EmbeddingDataset.from_hub(..., frames=True)` / `audio=True` (in the speech-lab-26 code) fetches those files
  automatically. It needs your own read access to the bucket: ask the dataset owner, then run
  `gcloud auth application-default login` (in Colab, `google.colab.auth.authenticate_user()`).
- `frames=False, audio=False` (pooled embeddings, eGeMAPS, text, labels) needs no bucket access.
- The bucket is covered by the same EULAs as this repo.

## Sessions and labels (v3)

| interviewer | transcript | sessions | source |
|---|---|---|---|
| `woz` (Ellie operated by a human) | `manual` | 179 | DAIC-WOZ (as in v2.0) |
| `woz` | `asr` | 8 | E-DAIC: 318, 321, 341, 362, 440, 451, 458, 480, which DAIC-WOZ could not provide usable transcripts or audio for |
| `ai` (autonomous Ellie) | `asr` | 86 | E-DAIC 600–718 |

Session-level columns in `segments.parquet`:
- `agent` (`woz` / `ai`), `transcript_source` (`manual` / `asr`), `asr_confidence` (mean ASR confidence over the segment's rows; null for manual transcripts).
- **Two split schemes.** `daicwoz_split` (AVEC 2017; WoZ sessions only, null for AI sessions) and `edaic_split` (AVEC 2019; every session). `split` is kept as an alias of `daicwoz_split` so v2 code still works. The E-DAIC test split is AI-interviewer sessions only, and E-DAIC moves the DAIC-WOZ test sessions into train and dev, so the two schemes must not be mixed.
- `phq8_score`, and `phq8_binary` **recomputed as `phq8_score >= 10` for every session**. The source codings are kept as `daicwoz_phq8_binary` and `edaic_phq8_binary`; E-DAIC's disagrees with the score for about 7% of sessions.
- `gender` (0 = female, 1 = male; E-DAIC's text labels are mapped to the DAIC-WOZ coding), `age`, `ptsd_binary`, `ptsd_severity` (PCL-C) and `phq8_item_1` … `phq8_item_8`, from E-DAIC's label files (null where E-DAIC has none).

## E-DAIC ASR transcripts

E-DAIC provides participant-only ASR transcripts (no Ellie rows, no fillers such as "um", occasional ASR errors). Before
segmentation each session is cleaned:
1. Rows longer than 30 s with fewer than 0.5 words/s (timestamp errors) are dropped.
2. **Interview start:** the first 10 minutes are transcribed with Whisper-small and searched for Ellie's introduction; a
   spectrogram template match is the fallback. Rows before it (setup talk with the research assistant) are dropped.
   Start times are in `manifest.json` under `edaic_intro`.
3. **Ellie leaks:** the ASR sometimes transcribes Ellie. An eGeMAPS logistic-regression voice detector
   (`edaic/ellie_detector.json`, trained on DAIC-WOZ rows with known speaker) relabels rows as Ellie. On held-out WoZ
   sessions it removes about 75% of the Ellie rows and wrongly removes about 0.7% of participant rows.
4. Segmentation then follows the v2 rules, except that with no Ellie rows to look at, a short turn is joined as a
   contiguous span only across a gap of at most 0.3 s; otherwise it is spliced.

The E-DAIC audio of the WoZ sessions is the same recording as in DAIC-WOZ (sample-identical in the sessions checked
with `scripts/compare_edaic_audio.py`), so the 179 v2.0 sessions were reused unchanged.

**Audio format.** 34 AI sessions are stored in E-DAIC as 48 kHz stereo. They are converted to 16 kHz mono PCM16
(soxr, very high quality) before any processing. In 12 of them the two channels are identical and channel 0 is used.
In the other 22 the channels are the same signal at a constant level offset (session 640: correlation 1.000, 1.7 dB),
and their mean is used. Each session's original format is in `manifest.json` under `edaic_intro.<session>.source_audio`.

## Segmentation (v2)

- Participant turns are taken from the transcript timestamps. Ellie's turns are dropped. The only participant rows dropped are setup chatter before Ellie's first line and empty rows.
- **No short turn is dropped.** A turn shorter than 1 s is merged into the participant turn nearest in time, repeating until the turn is at least 1 s long:
  - **No Ellie line between them:** the two become one contiguous span, including the pause between them.
  - **Ellie line between them:** the short turn's audio is **spliced** on as a separate interval, and Ellie's audio is left out.
  - `intervals` lists the pieces of each segment in session time, and `dur_s` is their total. `n_short_merged` counts the short transcript rows folded in, and `spliced` marks segments that contain a join.
- Segments with more than 30 s of speech are split at the quietest 10 ms frame in the 3 s before the limit, measured on the spliced audio. Transcript words are divided between the pieces in proportion to time (`text_split_approx = true`).
- Transcript rows that start after the recording ends are dropped and listed as `rows_past_audio` in the manifest's segmentation stats (one row, in session 632).

### Known issues (v3.0)

- **`628_0027_1` is 0.735 s long**, below the 1 s minimum: it is the tail of a 30.7 s turn split at the 30 s limit.
  The splitter now keeps every remainder at least 1 s long, so this won't recur in later versions. It is listed in
  `manifest.json` under `known_issues`.
- Audio is 16 kHz mono, with each model's own feature extractor and no extra amplitude normalization.
- Sessions excluded from DAIC-WOZ: 342, 394, 398 and 460 (excluded by the corpus), 373 and 444 (interrupted). 318, 321, 341, 362, 440, 451, 458 and 480 are excluded from DAIC-WOZ but, from v3.0, included from E-DAIC.

## Loading

```python
from huggingface_hub import snapshot_download
import pandas as pd, numpy as np, pyarrow.parquet as pq

root = snapshot_download("{{REPO}}", repo_type="dataset", revision="v3.0",
                         ignore_patterns=["*/frames/*", "audio/*"])  # drop patterns to get frames / audio
seg = pd.read_parquet(f"{root}/segments.parquet")
t = pq.read_table(f"{root}/hubert_base/pooled.parquet", columns=["segment_id", "mean_l09"])
X = np.stack(t.column("mean_l09").to_numpy(zero_copy_only=False)).astype(np.float32)  # [N, 768]
```

Audio clips also load with `datasets`: `load_dataset("{{REPO}}", "audio_clips", revision="v3.0")`. That reads only the clips on Hugging Face, which excludes the 23 sessions whose audio is in the bucket.

To pick a split scheme: `seg[seg.daicwoz_split == "train"]` or `seg[seg.edaic_split == "train"]`; with the package, `ds.split_mask("train", scheme="edaic")`. `ds.sessions()` gives one row of labels per session.
