# Audio Embedding Evaluation for Fine-Grained Playlist Ordering

> Evaluating pretrained audio embedding models for their ability to preserve
> fine-grained musical "vibe" similarity — beyond coarse genre separation.

**Status:** Work in progress — currently in the experimentation phase.

**todo:** confirm title and tagline (the current version is a proposal).

---

## TL;DR

- **Problem:** ordering a music playlist by "vibe"/"mood" is a *fine-grained*
  similarity task that neither standard genre labels nor DJ-oriented cues
  (BPM, key/harmonic compatibility) capture.
- **Approach:** benchmark pretrained audio embedding models under two
  complementary evaluation regimes: **genre-labeled** and **listening-based**
  (supported by a human-ordered playlist).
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
| `Playlist_Test` | 60 tracks (6 genres × 10) | Genre (subfolder) | Coarse-grained benchmark. Contains several tracks from the same artist across subfolders to probe "artist signature" similarity. |
| `Party House` | 382 tracks | **Human ordering** (numbering in filenames) | Fine-grained benchmark. Manually ordered by "vibe"; used as a *qualitative reference point and relative comparison baseline*, not as ground truth (see Motivation → *On the human reference and its limits*). |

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

**todo:** write down the listening protocol actually used (which models, in
which order, blind or AB comparison) and report the qualitative conclusions
it led to.

---

## Results

### `Playlist_Test` — genre-labeled regime

| Model | Centering | kNN@1 | kNN@5 | AUC |
|---|---|---|---|---|
| `clap` (`laion/clap-htsat-unfused`) | no | 0.967 | 0.800 | 0.934 |
| `clap` (`laion/clap-htsat-unfused`) | yes | **todo** | 0.823 | 0.942 |
| **todo:** other models | | | | |

### `Party House` — listening-based regime

**todo:** qualitative comparison of `clap` — the only model evaluated on this
playlist (CPU-only compute, playlist too long for the other models; extension
planned via Colab T4), plus the order-agreement indicators as a relative
signal.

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
