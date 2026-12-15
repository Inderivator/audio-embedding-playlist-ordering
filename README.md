# Audio Embedding Evaluation for Fine-Grained Playlist Ordering

> Evaluating pretrained audio embedding models for their ability to preserve
> fine-grained musical "vibe" similarity — beyond coarse genre separation.

**Status:** Work in progress — currently in the experimentation phase.

**todo:** confirm title and tagline (the current version is a proposal).

---

## TL;DR

- **Problem:** ordering a music playlist by "vibe"/"mood" is a *fine-grained*
  similarity task that standard genre labels do not capture.
- **Approach:** benchmark pretrained audio embedding models under two
  complementary evaluation regimes: **genre-labeled** and **human-ordered**.
- **Headline result:** `clap` (`laion/clap-htsat-unfused`) is the current
  reference on the genre-labeled playlist — kNN@1=0.967, kNN@5=0.800,
  AUC=0.934 (raw), and kNN@5=0.823, AUC=0.942 after centering.
- **Case study:** `laion/larger_clap_music` was rejected after a structured
  diagnostic eliminating 7 hypotheses — the collapse is intrinsic to the
  checkpoint, not a bug in our pipeline.
- **Long-term goal:** a vibe-based playlist reorderer. The work presented here
  is what determines which embedding model to build it on.

---

## Motivation

**todo:** expand a few sentences on — why "vibe" ordering is hard, why genre
labels are misleading proxies for this task, and why a personally-ordered
playlist is a defendable (if limited) human reference.

---

## Datasets

| Playlist | Size | Reference labels | Role |
|---|---|---|---|
| `Playlist_Test` | 60 tracks (6 genres × 10) | Genre (subfolder) | Coarse-grained benchmark. Contains several tracks from the same artist across subfolders to probe "artist signature" similarity. |
| `Party House` | 382 tracks | **Human ordering** (numbering in filenames) | Fine-grained benchmark. Manually ordered by "vibe"; numbering acts as a human reference. |

The audio files are not distributed with this repository (copyright + size).
**todo:** explain how to reconstitute a compatible dataset via `data_prep`.

---

## Method

**todo:** add a small pipeline diagram and a paragraph describing the phases
(audio → WAV → embedding → similarity matrix → metrics).

### Embedding extraction

**todo:** list models evaluated, preprocessing, embedding cache strategy.

### Evaluation regimes

**Regime A — Genre-labeled (`Playlist_Test`)**

- `kNN@1`, `kNN@5` — same-genre retrieval
- `AUC` — same-genre area under the curve
- **todo:** remaining metrics and any per-artist analysis.

**Regime B — Human-ordered (`Party House`)**

- `mean_consecutive_cost` — average similarity between consecutive tracks
- `knn_preservation` — how well the model preserves kNN structure relative
  to the human ordering
- `permutation_null` — statistical baseline for consecutive-cost significance
- **todo:** listening-based evaluation protocol (if formalized) and its role
  as a complement to quantitative proxies.

---

## Results

### `Playlist_Test` — genre-labeled regime

| Model | Centering | kNN@1 | kNN@5 | AUC |
|---|---|---|---|---|
| `clap` (`laion/clap-htsat-unfused`) | no | 0.967 | 0.800 | 0.934 |
| `clap` (`laion/clap-htsat-unfused`) | yes | **todo** | 0.823 | 0.942 |
| **todo:** other models | | | | |

### `Party House` — human-ordered regime

**todo:** results for `clap` — the only model evaluated on this playlist
(CPU-only compute, playlist too long for the other models; extension planned
via Colab T4).

---

## Case study — rejecting `larger_clap_music`

`laion/larger_clap_music` produced near-collinear embeddings (mean cosine
similarity ≈ 0.95) on `Playlist_Test`, making the representation unusable for
this task. A structured diagnostic eliminated all plausible bug hypotheses:

| Hypothesis | Test | Outcome |
|---|---|---|
| Preprocessing differs from `clap` | Config diff | Ruled out — identical |
| Pooling choice | `pooler` vs `mean_hidden` | Ruled out — 0.953 vs 0.961, no gain |
| Loading bug in `model_zoo` | Forward probe on 9 tracks | Ruled out — `clap` min=0.532/mean=0.717 vs `larger` min=0.920/mean=0.980 |
| Anisotropy recoverable by centering | Centering ablation | Ruled out — kNN@1 +0.017 only; kNN@5 max 0.310 vs 0.800 for `clap` |
| Loading / caching bug outside `model_zoo` | Vanilla HF pipeline | Ruled out — collapse confirmed (min=0.819, mean=0.936, 193.9M params) |

**Verdict:** the checkpoint itself is flat. This is not a bug in our pipeline
and it is not recoverable without retraining, so the model is unusable for
this task. `clap` (`laion/clap-htsat-unfused`) remains the reference CLAP
checkpoint.

---

## Toward an application — playlist reorderer

The end goal is a **vibe-based playlist reorderer**: given an unsorted
playlist, produce an ordering that follows fine-grained musical proximity.
The benchmark presented here is what decides which embedding model this
application should be built on.

**todo:** describe the current state of the reorderer (optimization objective,
cost function, whether it is usable today) and link to it.

---

## Repository structure

**todo:** confirm actual layout (`notebooks/` vs project root) and final
module responsibilities.

