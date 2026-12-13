# speech-lab-26

Code for work with the Speech Lab at Columbia: segment-level speech and text embeddings, plus the matching audio, for the
**DAIC-WOZ** and **Extended DAIC (E-DAIC)** depression interview corpora. They support layer-wise probing, interpretability
and qualitative work on Whisper, HuBERT, eGeMAPS and text representations.

The design follows the RFC *"DAIC-WOZ Embedding Generation"*. The current release is **v3.0**:
- **Full corpus:** 273 sessions and 29,180 segments (34.3 h of participant speech), in `GenerationGenerative/daic-woz-embeddings`:
  - the 179 DAIC-WOZ sessions of v2.0, unchanged
  - 8 more Wizard-of-Oz sessions recovered from E-DAIC
  - 86 sessions with the autonomous AI interviewer, from E-DAIC
- **Sample:** 6 sessions and 514 segments, for quick tests of the pipeline and probe code, in `gabelev/daic-woz-embeddings-sample`.

> **Data access.** DAIC-WOZ and E-DAIC are released under separate EULAs from USC ICT. Raw audio, transcripts and every
> derived file (audio clips, embeddings, transcripts, PHQ-8 and PTSD labels) must stay with people who have signed
> **both**. This repo holds **code and aggregate statistics only**: `data/` and `outputs/` are git-ignored. The dataset
> lives in **private** Hugging Face dataset repos, plus a private Google Cloud Storage bucket for some frame and audio
> files (see [Access](#access)).

---

## Versions

Versions are git tags on the Hugging Face repos. `main` is the latest one. Pass `revision=` to pin a version.

| tag | sessions | short turns (< 1 s) | audio | segments (full) | notes |
|---|---|---|---|---|---|
| **`v3.0`** (current) | 273 | kept | full sessions + clips | 29,180 | adds E-DAIC (see below); new label, split and source columns |
| `v2.0` | 179 | **kept**: merged into the nearest participant turn, spliced across Ellie's line when needed | full sessions (FLAC) + one clip per segment | 23,088 | new columns `intervals`, `n_short_merged`, `spliced` |
| `v1.0` | 179 | dropped (24% of transcript rows) | none | 22,083 | |

v2.0 was made because v1.0 dropped every turn under 1 s, which removed most hedges and fillers ("um", "yeah", "mhm", "no").
In v2.0 and later every participant row from Ellie's first line onward ends up in exactly one segment. See [Segmentation](#2-segmentation-srcspeechlabsegmentpy).

**v3.0 adds E-DAIC** (AVEC 2019):

| interviewer | transcript | sessions | from |
|---|---|---|---|
| `woz` (Ellie operated by a person) | `manual` | 179 | DAIC-WOZ, exactly as in v2.0 |
| `woz` | `asr` | 8 | E-DAIC: 318, 321, 341, 362, 440, 451, 458, 480, which DAIC-WOZ couldn't provide usable transcripts or audio for |
| `ai` (autonomous Ellie) | `asr` | 86 | E-DAIC 600–718 |

- **ASR transcripts:** E-DAIC only has participant-only ASR transcripts, which have no fillers ("um", "uh"). The v2 hedge and filler work applies to the `manual` sessions; filter on `transcript_source`.
- **Two split schemes:** `daicwoz_split` (AVEC 2017) and `edaic_split` (AVEC 2019). Don't mix them: E-DAIC's test split is all AI-interviewer sessions, and it moves the DAIC-WOZ test sessions into train and dev.
- **PHQ-8 binary:** `phq8_binary` is recomputed as PHQ-8 ≥ 10 for every session. E-DAIC's own binary label disagrees with the score for about 7% of sessions; both source codings are kept as columns.

## Descriptive statistics

The full report, with all tables and figures, is [`reports/v3/STATS.md`](reports/v3/STATS.md). The v2.0 report stays in [`reports/v2/`](reports/v2/STATS.md).
- Every number is also in `reports/v3/stats.json` and `reports/v3/data/*.json`.
- An interactive version is the private dashboard described [below](#dashboard).
- Everything is computed with `scripts/analyze.py`.
- It holds aggregates only: no transcript text and no per-session labels.

### Corpus and segments (v3.0)

| interviewer | transcript | sessions | segments | segments / session | speech min / session | segment s (median) | spliced |
|---|---|---|---|---|---|---|---|
| woz | manual | 179 | 23,088 | 117 | 7.5 | 3.18 | 8% |
| woz | asr | 8 | 541 | 64 | 6.3 | 4.20 | 20% |
| ai | asr | 86 | 5,551 | 60 | 5.3 | 3.40 | 20% |

| E-DAIC split | sessions | PHQ-8 ≥ 10 | AI-interviewer sessions | | DAIC-WOZ split | sessions | PHQ-8 ≥ 10 |
|---|---|---|---|---|---|---|---|
| train | 162 | 50 | 20 | | train | 106 | 31 |
| dev | 55 | 15 | 10 | | dev | 35 | 12 |
| test | 56 | 21 | 56 | | test | 46 | 14 |

The DAIC-WOZ splits now include the 8 recovered WoZ sessions (v2.0: 102 / 32 / 45).

**Segments:** median 3.22 s, mean 4.24 s, 95th percentile 10.5 s. All 10,143 short participant rows are kept.

**E-DAIC ASR cleaning** (94 sessions, 9,402 ASR rows):
- 27 rows dropped as timestamp errors.
- 1,394 rows (15%) relabelled as Ellie by the voice detector.
- 526 setup-talk rows before the interview start dropped.
- The interview start was found by Whisper in 93 sessions and by the template fallback in 1; median 51 s into the recording.

**Audio:**
- **Speech level:** AI-interviewer sessions are quieter than WoZ: participant speech −43.9 vs −40.9 dBFS.
- **SNR:** similar (29.5 vs 31.2 dB).
- **Clipping:** 1 of 273 sessions.

| | |
|---|---|
| ![segment lengths](reports/v3/figures/segment_lengths.png) | ![PHQ-8](reports/v3/figures/phq8_hist.png) |

### Key observations

1. **AI-interviewer sessions have about half as much participant speech per session** as manual-transcript WoZ sessions (60 vs 117 segments, 5.3 vs 7.5 min), and twice the share of spliced segments (20% vs 8%).
   - The spliced share is high partly because, with no Ellie rows in ASR transcripts, the pipeline only joins turns across a gap of at most 0.3 s.
2. **On E-DAIC's AI-only test split, speech probes do better than on DAIC-WOZ test** (session level, train + dev → test, bootstrap 95% CI):
   - **HuBERT:** L10 reaches 0.79 (0.67–0.90). On DAIC-WOZ test the best HuBERT layer is 0.65.
   - **Whisper:** L10 and L12 reach 0.70.
   - **Text** stays ahead: RoBERTa L10 0.85, mpnet 0.81. eGeMAPS is at chance (0.52).
   - These are the best layers picked on test, so they're optimistic. The dev AUCs are lower (HuBERT L10: 0.60).
3. **The DAIC-WOZ baselines are unchanged** with the 8 recovered sessions: mpnet test AUC 0.88 (v2.0: 0.87), RoBERTa L8 0.88, best speech layer about 0.65.
4. **The v2.0 findings still hold** (details in [`reports/v2/STATS.md`](reports/v2/STATS.md)):
   - Segment length is almost perfectly decodable from mean-pooled Whisper vectors (R² ≈ 1.00) and from HuBERT (0.93–0.99), so control for length.
   - Session identity dominates the early speech layers: a between-session share of 41% at HuBERT L0.
   - Gender is perfectly decodable from every speech layer.
5. **Linear CKA:** Whisper L6 ~ HuBERT L3 (0.73) and Whisper L12 ~ RoBERTa L3 (0.55), as in v2.0.

| | |
|---|---|
| ![probes, DAIC-WOZ splits](reports/v3/figures/probes.png) | ![probes, E-DAIC splits](reports/v3/figures/probes_edaic.png) |

Comparisons by depression status are descriptive associations on 273 sessions, not findings.

To regenerate the report:

```bash
python scripts/analyze.py --hf GenerationGenerative/daic-woz-embeddings --revision v3.0 --root outputs/full_v3/hf --out reports/v3
```

### Dashboard

The interactive dashboard is https://claude.ai/artifact/6466Um6xqGoDz5Vfo92PeB. It is private: ask the repo owner for access, under the same agreement rule as the data. It has hover values and downloadable tables for each section of the report:
- the corpus by interviewer, transcript source and both split schemes
- segments, and the cleaning of the E-DAIC ASR transcripts
- raw transcripts and audio, by group and by interviewer
- embedding geometry by layer
- PHQ-8 probes on the DAIC-WOZ splits and on the E-DAIC splits
- CKA between layers, eGeMAPS and frame-level outputs

Its source is in the repo:
- [`reports/v3/dashboard/index.html`](reports/v3/dashboard/index.html) is the page.
- [`reports/v3/dashboard/datasets.json`](reports/v3/dashboard/datasets.json) lists its 17 tables, with the title, description and `reports/v3/data/` file of each. The page reads those same JSON files, as written by `scripts/analyze.py`.
- The v2.0 page is kept in [`reports/v2/dashboard/`](reports/v2/dashboard/index.html).

To refresh the dashboard after a new report, upload the new `reports/v3/data/*.json` files to the artifact and point each table at its new file.

---

## Reading the data

### Access

Everyone who reads the data must have signed **both** the DAIC-WOZ and the E-DAIC EULA.

**Hugging Face (private):**
- **Full corpus:** https://huggingface.co/datasets/GenerationGenerative/daic-woz-embeddings
  - **Tables** (segments, pooled embeddings, eGeMAPS, text): about 2.5 GB.
  - **Audio:** full-session FLAC and per-segment clips.
  - **Frame-level hidden states:** layers 0, 6 and 12, the bulk of the size.
- Access goes through the `GenerationGenerative` organization: ask an org admin to add you. If you use a fine-grained token, give it read access to `GenerationGenerative` repos.
- **Sample:** https://huggingface.co/datasets/gabelev/daic-woz-embeddings-sample (6 sessions). It moved to the maintainer's account to free org storage, so only the maintainer can read it.

**Google Cloud Storage (private), v3.0 only:**
- The org ran out of Hugging Face storage during the v3 run. So the **frame files of 33 E-DAIC AI sessions, and the audio of 23 of them,** are in `gs://speech-lab-shared/daic-woz-embeddings`, under the same paths.
- Every table is on Hugging Face, and `manifest.json` lists the bucket files under `bulk_store`.
- **What needs the bucket:** only `frames=True` or `audio=True` in v3.0. Pooled embeddings, eGeMAPS, text and labels need no bucket access.
- **To get access:** ask the dataset owner to add your Google account to the bucket's viewer group (Storage Object Viewer). Then authenticate once:
  ```bash
  gcloud auth application-default login
  ```
  In Colab, run `from google.colab import auth; auth.authenticate_user()` instead.
- `EmbeddingDataset.from_hub` then fetches the bucket files by itself. Without access it stops with an error saying whom to ask.

### 1. Install and authenticate

```bash
git clone https://github.com/gabelev/speech-lab-26 && cd speech-lab-26
```

```bash
pip install -e .
```

```bash
huggingface-cli login   # or: export HF_TOKEN=hf_...  (a token with read access to the repo)
```

### 2. Load with `EmbeddingDataset`

`src/speechlab/load.py` wraps every table. On first use it downloads the repo into the Hugging Face cache. By default it skips frames and audio, so add `frames=True` or `audio=True` when you need them.

```python
from speechlab.load import EmbeddingDataset

ds = EmbeddingDataset.from_hub(revision="v3.0")            # full corpus, tables only (~2.5 GB)
# ds = EmbeddingDataset.from_hub(revision="v3.0", audio=True, frames=True)   # also reads the GCS bucket
# ds = EmbeddingDataset.from_hub(revision="v2.0")           # previous release (DAIC-WOZ only)
# sample: EmbeddingDataset.from_hub("gabelev/daic-woz-embeddings-sample"); local: EmbeddingDataset("outputs/full_v3/hf")

seg = ds.segments()                                    # one row per segment: intervals, text, splits, labels, source
ses = ds.sessions()                                    # one row of labels per session
X   = ds.pooled("hubert_base", layer=9)                # [N, 768] float32, mean over frames
S   = ds.pooled("whisper_small", layer=4, stat="std")  # [N, 768], std over frames
A   = ds.pooled_all_layers("whisper_small")            # [N, 13, 768]
F   = ds.frames("hubert_base", "303_0000_0", layer=6)  # [T, 768] at 50 frames/s (layers 0, 6, 12 only; frames=True)
E   = ds.egemaps()                                     # DataFrame [N, 88], indexed by segment_id
T   = ds.text("roberta_base", layer=12)                # [N, 768]
M   = ds.text("mpnet")                                 # [N, 768]
wav, sr = ds.audio("303_0000_0")                       # the exact audio the models saw (audio=True)
full, sr = ds.session_audio(303)                       # the whole interview, Ellie included (audio=True)

# segment -> session (optionally weighted by segment duration)
Xs, y, sessions = ds.session_pool(X, weight_by_duration=True)
train = ds.split_mask("train", scheme="edaic")         # or scheme="daicwoz" (the default)
```

Every array's rows are in the same order as `ds.segments()`, so they line up by position.
`segment_id` is the shared key if you'd rather join DataFrames.

**Audio clips** can also be played in the Hugging Face dataset viewer (`audio_clips` config) or loaded with `datasets`:

```python
from datasets import load_dataset
clips = load_dataset("GenerationGenerative/daic-woz-embeddings", "audio_clips", revision="v3.0", split="train")
```

This reads Hugging Face only. For v3.0 it is missing the clips of the 23 sessions whose audio is in the bucket, so use `ds.audio()` for those.

### 3. Example: a layer-wise probe

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

seg = ds.segments()
y, groups = seg.phq8_binary.values, seg.session_id.values
for layer in range(13):
    X = ds.pooled("hubert_base", layer)
    scores = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):  # never split a session across train and test
        clf = LogisticRegression(C=0.01, max_iter=2000).fit(X[tr], y[tr])
        scores[te] = clf.predict_proba(X[te])[:, 1]
    print(layer, round(roc_auc_score(y, scores), 3))
```

Some caveats:
- Segment-level AUCs pool many segments per speaker. For depression results, report session-level scores on the official train/dev/test splits (`ds.session_pool`), and say which split scheme you used.
- To compare interviewers or transcript sources, filter on `seg.agent` and `seg.transcript_source`. Word-based features are not comparable between manual and ASR transcripts.
- Control for segment length and gender (see the statistics above).
- To compare spliced and contiguous segments, filter on `seg.spliced`.

### Quick look and sanity checks

```bash
python examples/read_embeddings.py                       # summary of the HF repo
```

```bash
python scripts/validate.py --hf GenerationGenerative/daic-woz-embeddings --revision v3.0   # consistency checks + probe (frames/audio for a few sessions, one from the bucket)
```

### Without this package

All files are plain parquet, safetensors and FLAC:

```python
import pandas as pd, numpy as np, pyarrow.parquet as pq
from huggingface_hub import snapshot_download

root = snapshot_download("GenerationGenerative/daic-woz-embeddings", repo_type="dataset", revision="v3.0",
                         ignore_patterns=["*/frames/*", "audio/*"])
seg = pd.read_parquet(f"{root}/segments.parquet")
col = pq.read_table(f"{root}/hubert_base/pooled.parquet", columns=["mean_l09"]).column(0).combine_chunks()
X = col.flatten().to_numpy().reshape(len(col), 768).astype(np.float32)
```

---

## Dataset layout

| file | contents |
|---|---|
| `segments.parquet` | `segment_id, session_id, turn_idx, sub_idx, start_s, end_s, dur_s, intervals, text, merged_from, n_short_merged, spliced, text_split_approx`; v3.0 adds `corpus, agent, transcript_source, asr_confidence`; then the labels: `split, daicwoz_split, edaic_split, phq8_score, phq8_binary, daicwoz_phq8_binary, edaic_phq8_binary, gender, age, ptsd_binary, ptsd_severity, phq8_item_1 … phq8_item_8` |
| `whisper_small/pooled.parquet` | `mean_l00 … mean_l12`, `std_l00 … std_l12`: one 768-d float16 vector per layer |
| `hubert_base/pooled.parquet` | same layout |
| `{model}/frames/<session>.safetensors` | float16 `[T, 768]` per segment for layers 0, 6, 12. Key `"<segment_id>/layer_XX"`, 50 frames/s |
| `egemaps/functionals.parquet` | `segment_id` + 88 eGeMAPSv02 functionals |
| `text/roberta_base.parquet` | `mean_l00 … mean_l12`: RoBERTa-base token-mean per hidden state |
| `text/mpnet.parquet` | `emb`: all-mpnet-base-v2 sentence embedding (float32) |
| `audio/sessions/<session>.flac` | the whole interview (participant and Ellie), 16 kHz mono, lossless |
| `audio/segments/<session>.parquet` | one FLAC clip per segment (`audio`), exactly the audio the models saw, plus `segment_id, session_id, dur_s, spliced, text` |
| `edaic/ellie_detector.json` | v3.0: the Ellie-voice detector used to clean the E-DAIC ASR transcripts (scaler, coefficients, thresholds, evaluation) |
| `manifest.json` | dataset version, model ids and commit shas, code commit, full config, library versions, per-session segmentation stats; v3.0 adds `edaic_intro` (interview start, original audio format), `bulk_store` (files in the GCS bucket) and `known_issues` |

Notes on the columns:
- `segment_id = "{session}_{turn_idx:04d}_{sub_idx}"`.
- `intervals` lists the pieces of a segment in session time, and `dur_s` is their total length. `start_s` and `end_s` are the first start and the last end.
- `spliced` marks a segment whose audio joins pieces with an Ellie line cut out between them.
- `n_short_merged` counts the transcript rows under 1 s folded into the segment.
- Layer 0 is the pre-transformer output and layers 1–12 are the transformer blocks. For the Whisper encoder, layer 12 comes after the final layer norm.
- `gender` keeps the 0/1 coding of the DAIC-WOZ split files (0 = female, 1 = male); E-DAIC's text labels are mapped to it.
- `split` is an alias of `daicwoz_split`, kept so v2 code still works. It is null for AI-interviewer sessions.
- `asr_confidence` is the mean ASR confidence over a segment's rows, and is null for manual transcripts.
- `age`, `ptsd_*` and the PHQ-8 items come from E-DAIC's label files.
- **Session 440** was missing in v1.0 and v2.0 (the DAIC-WOZ server's zip is truncated). From v3.0 it comes from E-DAIC.
- **Known issue in v3.0:** segment `628_0027_1` is 0.735 s, under the 1 s minimum. It is the tail of a 30.7 s turn split at the 30 s limit, and is listed in `manifest.json` under `known_issues`. The splitter has since been fixed.

### Sample (6 sessions, 514 segments)

| split | session | PHQ-8 | depressed | gender | segments | speech (s) |
|---|---|---|---|---|---|---|
| train | 303 | 0 | 0 | 0 | 89 | 653 |
| train | 319 | 13 | 1 | 1 | 77 | 252 |
| dev | 302 | 4 | 0 | 1 | 68 | 232 |
| dev | 335 | 12 | 1 | 0 | 115 | 460 |
| test | 306 | 0 | 0 | 0 | 96 | 513 |
| test | 309 | 15 | 1 | 1 | 69 | 196 |

The dev pair's genders are flipped relative to train and test, so gender isn't confounded with the label across the sample.

---

## How the data is processed

Run end to end with `scripts/run_pipeline.py --config configs/{sample,full,edaic}.yaml [--push]`. All parameters are in the config. `configs/edaic.yaml` builds v3.0.

### 1. Source data
- Each session comes from the DAIC-WOZ server as `<id>_P.zip`. Only `<id>_AUDIO.wav` (16 kHz mono) and `<id>_TRANSCRIPT.csv` are kept, and the zip is deleted.
- Labels come from `train_split_Depression_AVEC2017.csv`, `dev_split_Depression_AVEC2017.csv` and `full_test_split.csv`. The last is the labelled test split.
- **Excluded sessions:**
  - 342, 394, 398 and 460 are excluded by the corpus itself.
  - 373 and 444 have interruptions mid-interview.
  - 451, 458 and 480 have no Ellie transcript.
  - 318, 321, 341 and 362 have documented transcript timing offsets.
  - 440's zip on the server is truncated. The pipeline skips any session whose zip can't be read and records it in the manifest.
  - From v3.0, 318, 321, 341, 362, 440, 451, 458 and 480 are taken from E-DAIC instead. 373 and 444 stay excluded.
- **E-DAIC** (v3.0) comes from the same server (`wwwedaic/`) as `<id>_P.tar.gz`.
  - The archive is streamed, and only `<id>_AUDIO.wav` and `<id>_Transcript.csv` are extracted. The archives' large precomputed features are never written to disk.
  - Labels come from `labels/{train,dev,test}_split.csv` and `labels/detailed_lables.csv`.
  - The E-DAIC audio of the WoZ sessions is the same recording as DAIC-WOZ's (sample-identical in the sessions checked with `scripts/compare_edaic_audio.py`). So the 179 v2.0 sessions were reused, not reprocessed.
  - 34 AI sessions are stored as 48 kHz stereo. They are converted to 16 kHz mono first: channel 0 where the channels are identical (12 sessions), otherwise their mean. In the other 22 the channels are the same signal at a constant level offset. The original format is recorded in the manifest.

### 2. Segmentation (`src/speechlab/segment.py`)
Every feature type uses the same segments, so all tables join one to one.
1. **Participant turns only.**
   - Ellie's lines are dropped.
   - The only participant rows dropped are setup chatter before Ellie's first line (127 rows in the DAIC-WOZ sessions), empty rows, and rows that start after the recording ends (one row, in E-DAIC session 632).
2. **Short turns (< 1 s) are kept.** A short turn is merged into the participant turn nearest in time, previous or next (ties go to the previous one), and this repeats until the turn is at least 1 s long.
   - **No Ellie line between them:** the two become one contiguous span, including the pause between them.
   - **Ellie line between them:** the short turn's audio is **spliced** on as a separate interval, and Ellie's audio is left out.
   - `merged_from` lists the source transcript rows of each segment.
3. **Long segments (> 30 s of speech)** are split at the quietest 10 ms frame (lowest RMS) in the 3 s before the 30 s mark, measured on the spliced audio. The window stops early enough that the remainder is at least 1 s (fixed after v3.0). This repeats until every piece is ≤ 30 s. Transcript words are divided between the pieces in proportion to time (`text_split_approx = true`).

**E-DAIC ASR transcripts** (v3.0, `src/speechlab/edaic.py`, `intro.py`, `speaker.py`) have participant-only rows and no fillers. They are cleaned before the steps above:
1. **Timestamp errors:** rows longer than 30 s with fewer than 0.5 words/s are dropped.
2. **Interview start:** the first 10 minutes are transcribed with Whisper-small and searched for Ellie's introduction ("hi I'm Ellie"). A spectrogram template match is the fallback. Rows before it (setup talk) are dropped like DAIC-WOZ's pre-interview rows.
3. **Ellie leaks:** an eGeMAPS logistic-regression voice detector, trained on DAIC-WOZ rows with a known speaker (`scripts/train_ellie_detector.py`), relabels rows where the ASR transcribed Ellie. The threshold is 0.5 for rows ≥ 1 s and 0.9 for shorter ones. On held-out sessions it catches about 75% of Ellie rows and wrongly flags about 0.7% of participant rows.
4. **Joining turns:** with no Ellie rows to look at, a short turn joins its neighbour as one contiguous span only across a gap of at most 0.3 s. Otherwise it is spliced.

### 3. Speech models (`src/speechlab/extract_ssl.py`)
- **Input:** 16 kHz mono, with each model's own feature extractor and no extra amplitude normalization. A segment's audio is the concatenation of its intervals.
- **Whisper-small (`openai/whisper-small`), encoder only.**
  - Whisper pads every input to 30 s, giving 1500 frames.
  - Only the first `ceil(n_samples / 320)` frames are kept, the ones covering real audio, before pooling.
- **HuBERT Base (`facebook/hubert-base-ls960`)** runs at batch size 1, so there's no padding.
- **Layers:** all 13 hidden states are kept for both models. Each layer is pooled to its **mean and population std** over frames and stored as float16.
- **Frame level:** frame-level hidden states are stored for layers **0, 6, 12** (float16), for lexical-erasure work.
- **Pinned versions:** model versions are pinned to commit shas in `configs/full.yaml` and recorded in `manifest.json`.

### 4. eGeMAPS (`src/speechlab/extract_other.py`)
openSMILE `eGeMAPSv02` functionals (88 features) on exactly the same segment audio.

### 5. Text (`src/speechlab/extract_other.py`)
- **RoBERTa-base:** all 13 hidden states, mean-pooled over non-special tokens. This mirrors the speech models' layer structure, so layer-wise probe curves can be compared.
- **all-mpnet-base-v2:** a sentence embedding, as a strong text baseline.

### 6. Audio
- **Full sessions:** each full session is saved as 16 kHz FLAC.
- **Segment clips:** each segment's clip is the concatenation of its intervals, which is the input the models saw. Clips are stored as FLAC bytes in a parquet file per session, with Hugging Face `Audio` feature metadata.

### 7. Publishing and versioning
- **Push (`scripts/run_pipeline.py --push`):**
  - Writes the dataset folder, `manifest.json` and a dataset card.
  - Uploads to the branch named by `output.hf_revision` (`v3` for this release).
  - Refuses to upload unless the repo is private.
  - With `output.bulk_store: gs://...` set, frame and audio files go to that private bucket instead (`src/speechlab/bulkstore.py`), and the manifest lists them. The pipeline reads its service-account key from `GCS_SERVICE_ACCOUNT_JSON_B64` (base64, single line); readers use their own Google login.
- **Promote (`scripts/promote_release.py`):** turns that branch into a release with `scripts/promote_release.py <repo> --branch v3 --tag v3.0`.
  - It makes a single commit on `main` that copies every file server-side, so nothing is re-uploaded, and removes stale paths.
  - It then tags the commit.
  - Older versions stay available by tag.

---

## Repository layout

```
configs/sample.yaml           6-session sample: sessions, segmentation rules, model ids, frame layers, HF repo + branch
configs/full.yaml             v2.0 full corpus: all DAIC-WOZ sessions, pinned model revisions, incremental upload
configs/edaic.yaml            v3.0: v2.0 sessions reused + E-DAIC sessions, ASR cleaning settings, GCS overflow bucket
configs/edaic_sample.yaml     v3 sample run (2 AI sessions + 1 recovered WoZ session)
src/speechlab/
  daicwoz.py                  DAIC-WOZ download, transcript and label loading
  edaic.py                    E-DAIC streaming download, ASR transcript cleaning, labels, 48 kHz -> 16 kHz conversion
  intro.py                    interview-start detection (Whisper text search, template fallback)
  speaker.py                  eGeMAPS Ellie-voice detector
  segment.py                  participant-turn segmentation with short-turn merging and splicing
  extract_ssl.py              Whisper-small encoder and HuBERT Base hidden states + pooling
  extract_other.py            eGeMAPS, RoBERTa, mpnet
  store.py                    parquet writers (one column per layer)
  bulkstore.py                GCS overflow store for frame/audio files
  load.py                     EmbeddingDataset reader (tables, frames, audio; fetches bucket files)
scripts/run_pipeline.py       end-to-end pipeline (cached per session, resumable)
scripts/validate.py           consistency checks + smoke probe
scripts/promote_release.py    promote a staging branch to main and tag the version
scripts/analyze.py            descriptive statistics report (reports/v3)
scripts/train_ellie_detector.py   fit the Ellie-voice detector on DAIC-WOZ rows with known speaker
scripts/compare_edaic_audio.py    check that E-DAIC and DAIC-WOZ audio are the same recordings
scripts/dataset_card.md       README template for the HF repo
reports/v2/, reports/v3/      STATS.md, stats.json, figures/, data/*.json (aggregates)
reports/v3/dashboard/          dashboard page source (index.html) and its table list (datasets.json)
examples/read_embeddings.py   loading example
tests/                        segmentation, E-DAIC loading and cleaning, bucket store, reader + audio round-trip
```

## Reproducing

```bash
pip install -e ".[dev]"
```

```bash
pytest
```

```bash
python scripts/run_pipeline.py --config configs/sample.yaml           # about 15 min on 4 CPU cores
```

```bash
python scripts/validate.py outputs/sample_v2/hf
```

```bash
python scripts/run_pipeline.py --config configs/edaic.yaml --threads 4 --push    # v3.0, resumable; needs an HF write token and the GCS key
```

```bash
python scripts/validate.py --hf GenerationGenerative/daic-woz-embeddings --revision v3
```

```bash
python scripts/promote_release.py GenerationGenerative/daic-woz-embeddings --branch v3 --tag v3.0 --dry-run
```

**Full runs on 4 CPU cores:** v2.0 took about 8 h. v3.0 reused the 179 v2.0 sessions and processed 94 E-DAIC sessions in about 4.5 h, at 1–4 min per session including the Whisper interview-start search.
- Each session is processed separately and marked done in the cache, so a rerun resumes after the last finished session.
- Frame and audio files are uploaded every 10 sessions (to Hugging Face, or to the bucket with `bulk_store`) and then deleted locally.
- `--shard i/n` splits the sessions across machines; once all shards are done, run `--assemble-only`.

**Run cost on 4 CPU cores:**
- Whisper-small takes about 1 s per segment, because it pads every input to 30 s.
- HuBERT takes about 0.25 s per segment.
- eGeMAPS and the text models take under a minute in total.

## Open decisions
- How to handle the segment-length confound in speech probes: residualize, length-matched sampling, or frame-level models.
- Whether spliced segments (8% of manual-transcript segments, 20% of ASR ones) should be excluded from some analyses.
- How to compare manual-transcript and ASR-transcript sessions: word-based features differ by construction.
- Which split scheme to report on. E-DAIC test is AI-interviewer only, which is a domain shift from the mostly-WoZ training data.
- Duration weighting when pooling segments to sessions (`session_pool(weight_by_duration=...)` supports both).
- Which layers to keep at frame level.
- Hugging Face org storage is full. Future versions need either more HF storage or the GCS bucket for frame and audio files.

Resolved: small vs. extended DAIC — v3.0 adds E-DAIC.
