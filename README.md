# Audio Embedding Evaluation for Fine-Grained Playlist Ordering

> Evaluating pretrained audio embedding models for their ability to preserve
> fine-grained musical "vibe" similarity — beyond coarse genre separation.

**Status:** Work in progress — currently in the experimentation phase.

> **Owner:** this document is the entry point and high-level summary. Dataset
> descriptions and reconstruction → `docs/datasets.md`; pipeline, similarity
> matrix (`center_l2`), model registry and metric formulas →
> `docs/methodology.md`; human-reference protocol and its limits →
> `docs/evaluation_protocol.md`; scores, model table, layer sweep and
> interpretation → `docs/results.md`.

---

## TL;DR

- **Problem:** ordering a music playlist by "vibe"/"mood" is a *fine-grained*
  similarity task that neither standard genre labels nor DJ-oriented cues
  (BPM, key/harmonic compatibility) capture.
- **Approach:** benchmark pretrained audio embedding models under two
  complementary evaluation regimes: **genre-labeled** and **listening-based**
  (supported by a human-ordered playlist).
- **Headline result:** `clap` (`laion/clap-htsat-unfused`) leads on the
  genre-labeled playlist — kNN@1=0.967, kNN@5=0.800, AUC=0.934 (raw), and
  kNN@1=0.933, kNN@5=0.823, AUC=0.942 after centering. These scores are a
  **genre-separability proxy**; **no model is selected yet** — the
  listening-based comparison remains required (see `docs/results.md`).
- **Case study:** `laion/larger_clap_music` was rejected after a structured
  diagnostic eliminating 5 hypotheses — the collapse is intrinsic to the
  checkpoint, not a bug in our pipeline.
- **Long-term goal:** a vibe-based playlist reorderer. The work presented here
  is what determines which embedding model to build it on.

---

## Motivation

### The end goal: a vibe-based playlist reorderer

The long-term goal of this project is a **playlist reorderer** that produces
smooth transitions between consecutive tracks. It deliberately differs from
DJ-style playlist ordering: a DJ orders tracks under hard timing and harmonic
constraints — two tracks cannot be mixed if their tempos are too far apart,
or if their keys clash — *even when they share the same mood*. The objective
here is different: only the mood/"vibe" of the tracks matters. Two tracks
should follow each other when their vibe is close, regardless of tempo or key
compatibility.

### Why the embedding model has to be evaluated before anything else

A reorderer is only as good as the similarity it optimizes. The ordering
system itself — cost function, search procedure, whatever it is — can be
perfect: if the underlying representation does not judge "vibe" similarity
the way a human listener does, the resulting order will be wrong. The first
phase of the project is therefore *not* building the reorderer, but
evaluating which pretrained audio embedding model is capable of fine-grained
musical similarity judgments. The benchmarks in this repository are that
evaluation, and they are what decides which model the application should be
built on.

### Why genre labels are not enough

A genre classifier is not a solution: the task requires discriminating
*between tracks of the same genre*. Two techno tracks can sit at opposite
ends of a mood spectrum, and a coarse label cannot tell them apart. What is
needed is a representation sensitive to the music's "vibe" at a granularity
finer than any existing genre taxonomy — which is exactly what the benchmarks
here probe.

### Small errors compound

The task is hard because errors are not isolated: an incorrect similarity
judgment has a direct effect on the ordering, and a wrong link between two
tracks can propagate along the sequence. My working intuition is that these
errors compound and can snowball — a hypothesis, not a demonstrated result —
which makes the quality of the underlying similarity metric the critical
bottleneck of the whole project.

### On the human reference and its limits

For the second benchmark (`Party House`) I do have a manually ordered
playlist. It is useful as a *qualitative* reference, but it is not ground
truth: my way of ordering is not an absolute answer, and better orderings
very likely exist. I therefore do not treat my ordering as a measurable
target to be reproduced. The only reliable judge of "same vibe" is a human
one — listening to the transitions and comparing how each candidate model
orders a playlist. The quantitative indicators computed against my ordering
are used only as a relative signal *between* models, in support of the
ear-based comparison, never as a verdict on their own.

---

## Datasets

| Playlist | Size | Reference labels | Role |
|---|---|---|---|
| `Playlist_Test` | 60 tracks (6 genres × 10) | Genre (subfolder) | Coarse-grained benchmark. Built with six distinct genres to measure genre discrimination; some subfolders contain several tracks by the **same artist**, to probe "artist signature" similarity. |
| `Party House` | 382 tracks | **None** (no ground truth) | Fine-grained benchmark. A manually ordered playlist (at most 3-4 house subgenres); the ordering survives only in the file names and is used as a *qualitative aid*, never as ground truth nor as the basis of any metric. |

The audio files are not distributed with this repository (copyright + size).
The reconstruction recipe via `data_prep` is owned by `docs/datasets.md` —
"Reconstruction via `data_prep`".

---

## Method

The pipeline has four phases: audio preparation (ffmpeg → mono WAV), embedding
extraction (disk-cached), similarity matrix (raw cosine, optional
`center_l2`), evaluation (Regime A metrics + listening). The diagram, the
`data_prep` API, the model registry, the embedding cache layout and the metric
formulas are all owned by `docs/methodology.md` — this section only summarises
them.

### Embedding extraction

Model registry (`MODELS`), chunking, pooling and the disk cache strategy are
owned by `docs/methodology.md` — "Embedding extraction". The models actually
evaluated (and their status) are in `docs/results.md` — "Models evaluated";
their scores are in "Comparative results (raw vs centered + L2)".

### Evaluation regimes

**Regime A — Genre-labeled (`Playlist_Test`)**

- `kNN@1`, `kNN@5` — same-genre retrieval
- `AUC` — same-genre separability over all pairs
- **Similarity heatmap** (tracks ordered by genre) and **same-genre confusion
  matrix** — visual diagnostics showing which pairs of genres the embedding
  conflates, i.e. where the errors concentrate.
- Metric formulas → `docs/methodology.md`; scores → `docs/results.md`
  (figures: `plot_heatmap`, `confusion_matrix` in
  `src/playlist_similarity/benchmark_metrics.py`).

**Regime B — Human-reference (`Party House`)**

The reference is a human judgment, so the primary evaluation is
**listening-based**: the orderings produced with each model are auditioned
transition by transition, and the models' ability to order by "vibe" is
compared by ear. This is the only measurement of the target notion that I
consider trustworthy.

To support this comparison with a reproducible, *relative* signal, the
following indicators are computed against my manual ordering. They measure
*agreement with one particular ordering*, which is not ground truth; their
role is to rank models against each other prior to — and alongside — the
listening comparison:

- `mean_consecutive_cost` — average similarity between consecutive tracks
- `knn_preservation` — how well the model preserves kNN structure relative
  to the human ordering
- `permutation_null` — statistical baseline for consecutive-cost significance

The protocol, its limits and the "small errors compound" discussion are owned
by `docs/evaluation_protocol.md` — including the listening protocol actually
used (which models, in which order, blind or AB comparison) and the
qualitative conclusions it led to.

---

## Results

Full tables, layer sweep, sample-size discussion and interpretation →
`docs/results.md`.

### `Playlist_Test` — genre-labeled regime

| Model | Centering | kNN@1 | kNN@5 | AUC |
|---|---|---|---|---|
| `clap` (`laion/clap-htsat-unfused`) | no | 0.967 | 0.800 | 0.934 |
| `clap` (`laion/clap-htsat-unfused`) | yes | 0.933 | 0.823 | 0.942 |

The other models (`mert_95m` layer 7, `mert_330m` layer 10, `muq_large`,
`musicfm`), plus `larger_clap_music` (rejected) and the suspended `musicfm`
layer sweep, are covered in `docs/results.md` — "Comparative results (raw vs
centered + L2)", "Models evaluated", "Excluded / suspended models".

### `Party House` — listening-based regime

**todo:** qualitative comparison of `clap` — the only model evaluated on this
playlist (CPU-only compute, playlist too long for the other models; extension
planned via Colab T4), plus the order-agreement indicators as a relative
signal. Tracked in `docs/results.md`.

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
this task. Within the CLAP family, `clap` (`laion/clap-htsat-unfused`) is the
checkpoint retained — this does **not** make it the model selected for the
project; model selection is still pending the listening-based comparison
(see TL;DR and "What these metrics do and do not measure" in
`docs/results.md`).

---

## Toward an application — playlist reorderer

The end goal is a **vibe-based playlist reorderer**: given an unsorted
playlist, produce an ordering that follows fine-grained musical proximity.
The benchmark presented here is what decides which embedding model this
application should be built on.

A first experimental draft lives in `experiments/ordering_experiment.py`
(`order_tracks_between`): given an embedding matrix and two fixed endpoint
tracks (start/end indices), it orders the intermediate tracks between them so
that consecutive similarities are as high as possible. This is an early
prototype — an exploration of the ordering procedure, not the finished
application, and not yet a validated deliverable.

---

## Repository structure

    audio-embedding-playlist-ordering/
    ├── README.md                    # entry point — this document
    ├── LICENSE
    ├── pyproject.toml               # packaging + dependencies (installable package)
    ├── .gitignore                   # excludes audio, caches, local context
    │
    ├── docs/                        # design notes — each owns one topic
    │   ├── datasets.md              #   datasets + reconstruction via data_prep
    │   ├── methodology.md           #   pipeline, model registry, center_l2, metrics
    │   ├── evaluation_protocol.md   #   human-reference protocol + its limits
    │   ├── results.md               #   scores, layer sweep, interpretation
    │   └── case_study_larger_clap.md#   rejection of larger_clap_music
    │
    ├── notebooks/
    │   └── benchmark_models.py      # orchestrates the benchmark (does not implement)
    │
    ├── experiments/                 # throwaway / exploratory scripts, not deliverables
    │   ├── diagnose_larger_clap.py  #   diagnostic behind the case study
    │   └── ordering_experiment.py   #   first ordering prototype (order_tracks_between)
    │
    ├── data/
    │   └── .gitkeep                 # datasets live here locally, never committed
    │
    └── src/playlist_similarity/     # the installable package
        ├── __init__.py              #   public API surface (lazy __getattr__)
        ├── data_prep.py             #   audio prep: ffmpeg → WAV, track listing, WAV cache
        ├── model_zoo.py             #   model registry (MODELS), loading, embedding cache
        ├── benchmark_metrics.py     #   kNN@k, AUC, confusion matrix, centering/whitening, figures
        ├── clap_diagnostics.py      #   hubness, degeneracy, genre-separation diagnostics
        └── graph_postprocess.py     #   kNN graph construction (reorderer brick, not benchmark)

### Where to look

| Topic | Document |
|---|---|
| Datasets, reconstruction steps | `docs/datasets.md` |
| Pipeline, model registry, metric formulas, cache layout | `docs/methodology.md` |
| Human-reference evaluation protocol and its limits | `docs/evaluation_protocol.md` |
| Scores, model table, layer sweep, interpretation | `docs/results.md` |
| Why `larger_clap_music` was rejected | `docs/case_study_larger_clap.md` |

### Not committed (see `.gitignore`)

Everything heavy or local is deliberately excluded from the repository:
the raw playlists (`data/` holds only a `.gitkeep`), any `*.wav` / `*.mp3` /
`*.flac`, embedding caches and figures generated under `notebooks/data/`,
local context files (`AGENTS.md`, `Contributing.md`), virtual environments
and third-party clones. The repository therefore contains **code and
documentation only** — every artefact is regenerated by the
`notebooks/benchmark_models.py` pipeline.
