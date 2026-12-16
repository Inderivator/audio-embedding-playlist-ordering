# Results — embedding model benchmarks

> **Status:** ongoing. `Playlist_Test` (60 tracks, 6 genres) is complete on the
> **genre-separability proxy**. The 382-track fine-grained playlist has been
> evaluated on `clap` only, **by ear**, and is not conclusive.
>
> **Scope warning — no model selected.** Two playlists have been probed:
>
> - **`Playlist_Test`** (60 tracks, 6 genres): all models scored on
>   **genre-separability** proxies. This measures genre separation, not the
>   target (vibe / mood ordering).
> - **382-track fine-grained playlist** (same-genre, mood-driven): no genre
>   labels, so no automatic metric could be computed. `clap` orderings were
>   auditioned **by ear** and the result is **not convincing**: only ~1 track
>   in 4 had a satisfactory kNN@1, and kNN@2–5 showed inconsistencies. The
>   other models have not been run on it yet.
>
> **No model has been selected.** The genre-separability tables below only
> describe genre separation; see "What these metrics do and do not measure".
> Listening-based comparison of the orderings (primary criterion per
> `docs/evaluation_protocol.md`) is still required.
>
> **Next step (see `README.md`):** the other models (`mert_95m`, `mert_330m`,
> `muq_large`, `musicfm`) are more expensive than `clap`; the local machine has
> only a CPU, so the next benchmark run is planned on a Google Colab **T4**.
>
> **Missing information (to be completed later):**
> - Reconcile the gap: `README.md` marks `clap` centered kNN@1 = **todo**,
>   while this document reports 0.933.
> - Add a Regime B (`Party House`) section with the order-agreement indicators
>   (`mean_consecutive_cost`, `knn_preservation`, `permutation_null`) — not
>   present here.
> - Complete the `Playlist_Test` per-model observations in the README.

## Purpose

Compare several pre-trained embedding models on the same playlist
(`Playlist_Test`: 60 tracks, 6 genres) and measure the quality of the geometry
of their latent space. Three metrics are used, all of them relative to the
ability to bring same-genre tracks closer together:

- **kNN@1** / **kNN@5**: proportion of the 1 / 5 nearest neighbours that share
  the genre of the query track.
- **AUC**: global separability (class "same genre" vs "different genre") over
  all cosine pairs.

## What these metrics do and do not measure

This is the most important caveat of the whole document.

- The three metrics measure **genre separability** only. They are a cheap,
  automatic **proxy** for the quantity we actually care about: ordering a
  playlist by **vibe / mood**.
- Genre and vibe are distinct targets. A model that clusters genres perfectly
  can still produce a poor vibe ordering *within* a genre; conversely, a model
  that is mediocre at genre separation on this playlist (e.g. `musicfm`) can
  still be a good candidate on the **same-genre, fine-grained** playlist.
- In particular, **AUC is *not* a vibe metric**: it is computed on genre
  labels, and only tells how well genre pairs are separated. A better AUC does
  not imply a better vibe ordering.
- Per `docs/evaluation_protocol.md`, the **primary** evaluation is
  **listening-based**: the orderings produced by each model are auditioned
  transition by transition, and the models' ability to order by vibe is
  compared by ear. Per `README.md`, this is the only reliable measure of the
  target concept.

Practical consequences:

- The tables below must **not** be read as a model ranking. They only report
  genre separability, on a single 60-track playlist.
- Any conclusion on centering, layer choice, or model choice is provisional
  until it has been auditioned by ear on a playlist that reflects the actual
  task.

## Models evaluated

| model               | layer          | status on `Playlist_Test`                |
| ------------------- | -------------- | ---------------------------------------- |
| `clap`              | default (512)  | compared                                 |
| `mert_95m`          | **7**          | compared (best layer of the sweep)       |
| `mert_330m`         | **10**         | compared (best layer of the sweep)       |
| `muq_large`         | default (1024) | compared                                 |
| `larger_clap_music` | —              | excluded (collapsed embeddings)          |
| `musicfm`           | default (1024) | investigation suspended (sweep errors)   |

## Comparative results (raw vs centered + L2)

All values below come from `Benchmark_Modèles.py`, cells 5 and 6. The disk
cache stays raw: centering is recomputed at read time, never stored, which
makes the `USE_CENTERED_SIM` toggle non-invalidating.

Methodological note: MERT headers are evaluated **at the same layer in raw and
centered mode** (`mert_95m` layer 7, `mert_330m` layer 10), so the centering
delta is directly comparable on both sides.

### Raw cosine

| model       | layer | n  | dim  | kNN@1 | kNN@5 | AUC   |
| ----------- | ----- | -- | ---- | ----- | ----- | ----- |
| `clap`      | def.  | 60 | 512  | 0.967 | 0.800 | 0.934 |
| `mert_95m`  | 7     | 60 | 768  | 0.800 | 0.727 | 0.890 |
| `mert_330m` | 10    | 60 | 1024 | 0.817 | 0.727 | 0.861 |
| `muq_large` | def.  | 60 | 1024 | 0.817 | 0.783 | 0.901 |
| `musicfm`   | def.  | 60 | 1024 | 0.733 | 0.563 | 0.826 |

### Cosine on centered + L2 embeddings

| model       | layer | n  | dim  | kNN@1 | kNN@5 | AUC   |
| ----------- | ----- | -- | ---- | ----- | ----- | ----- |
| `clap`      | def.  | 60 | 512  | 0.933 | 0.823 | 0.942 |
| `mert_95m`  | 7     | 60 | 768  | 0.867 | 0.720 | 0.901 |
| `mert_330m` | 10    | 60 | 1024 | 0.817 | 0.773 | 0.888 |
| `muq_large` | def.  | 60 | 1024 | 0.850 | 0.797 | 0.921 |
| `musicfm`   | def.  | 60 | 1024 | 0.767 | 0.607 | 0.857 |

### Delta (centered − raw)

| model       | layer | Δ kNN@1 | Δ kNN@5 | Δ AUC  |
| ----------- | ----- | ------- | ------- | ------ |
| `clap`      | def.  | −0.033  | +0.023  | +0.008 |
| `mert_95m`  | 7     | +0.067  | −0.007  | +0.011 |
| `mert_330m` | 10    | +0.000  | +0.047  | +0.028 |
| `muq_large` | def.  | +0.033  | +0.013  | +0.020 |
| `musicfm`   | def.  | +0.033  | +0.043  | +0.030 |

## Normalization `center_l2`

`center_l2` = subtract the embedding mean then L2-renormalize. It is a
post-processing applied **on top of** raw cosine, never instead of it: the
disk cache stays raw, centering is computed at read time.

Rationale: pre-trained embeddings are often **anisotropic** (all concentrated
in a cone of the unit sphere), which makes the cosine between any two tracks
artificially high. Removing the mean then renormalizing re-spreads the vectors
around the origin and gives cosine back some discriminating power along the
playlist's own direction.

### What the deltas show

The deltas are **modest** (+0.008 to +0.030 AUC):

- AUC improves for all 5 retained models; kNN@5 improves for 4 of 5.
- `clap` loses on kNN@1 (−0.033) — a saturation artefact, the raw side being
  nearly perfect at 1-NN, not an information loss.
- These gains are **within what a 60-track playlist can resolve** (see the
  next section) and, above all, AUC is a **genre-based** proxy. A better AUC
  therefore does not guarantee a better vibe ordering.

### Sample size: how much can these deltas be trusted?

All numbers come from a single 60-track playlist. Two different sample sizes
apply:

- **AUC** is computed over all **unordered pairs**: 60 × 59 / 2 = **1770
  pairs**. At first sight that seems comfortable.
- **kNN@1 / kNN@5** are averages over the 60 tracks.

The catch: pairs are **not independent** — each track appears in 59 pairs.
The effective sample size is therefore close to the **number of tracks (60)**,
not the number of pairs. Concretely:

- on kNN@1/kNN@5, a delta of 0.017 = **one single track** out of 60;
- the observed kNN@1 deltas (max ±0.033) correspond to ~2 tracks;
- the AUC deltas (+0.008 to +0.030) are within what a playlist of that size
  can resolve: the sign is consistent across models, but the magnitude is not
  decisive.

So: centering is **encouraging**, but it is **not a settled conclusion**. It
has to be re-validated on a larger playlist (e.g. the 382-track fine-grained
one) and, above all, by ear, before treating these gains as real. A different
60-track playlist could well flip the smaller deltas.

### Current state

`USE_CENTERED_SIM = True` is kept as a **toggle** in the pipeline, and the
layer sweep is run on centered + L2 embeddings. But **no decision has been
made** on whether to keep centering permanently: the deltas are small, AUC is
a genre-based proxy, and there is no guarantee that a higher AUC means better
similarities. **Listening-based observations with and without
`centered_sim`, per model, on a playlist that reflects the target task, are
required before deciding.**

## Per-model observations (`Playlist_Test` only — not a ranking)

On centered + L2 cosine, the metrics do **not** support a ranking: the models
are close on some axes and far on others, and when **listening** to the
similarities on `Playlist_Test` each model was better in some regions and
worse in others, with no clear winner. The values are reported as observed
data:

- **`clap`** — 0.933 / 0.823 / 0.942. Highest on all three metrics for this
  test. Raw kNN@1 is 0.967 → 0.933 centered: a saturation artefact, not an
  information loss. Being strong at genre separation does **not** imply it
  will be the best at same-genre fine-grained discrimination — untested here,
  and the by-ear evaluation of `clap` on the 382-track playlist was not
  conclusive.
- **`muq_large`** — 0.850 / 0.797 / 0.921. Gains little from centering: the
  space is already structured.
- **`mert_95m`** — 0.867 / 0.720 / 0.901. Sensitive to the layer choice (see
  layer sweep).
- **`mert_330m`** — 0.817 / 0.773 / 0.888. Sensitive to the layer choice (see
  layer sweep).
- **`musicfm`** — 0.767 / 0.607 / 0.857. Poor at genre separation here, but
  the layer sweep was unreliable; the investigation is suspended. Still a lead
  to try on the same-genre fine-grained playlist.

## Layer sweep

Run on centered + L2 for `mert_95m` and `mert_330m`. A single forward per track
(`get_embeddings_all_layers`), so the cost stays controlled.

### `mert_95m`

| layer | kNN@1 | kNN@5 | AUC   |
| ----- | ----- | ----- | ----- |
| 4     | 0.800 | 0.690 | 0.891 |
| 5     | 0.850 | 0.703 | 0.899 |
| 6     | 0.833 | 0.740 | 0.904 |
| 7     | 0.867 | 0.720 | 0.901 |
| 8     | 0.800 | 0.700 | 0.899 |
| 9     | 0.833 | 0.690 | 0.888 |
| 11    | 0.667 | 0.570 | 0.812 |
| 12    | 0.700 | 0.563 | 0.800 |

No single winning layer: **6** leads on kNN@5 and AUC, **7** on kNN@1 (which
the report highlights because it takes an `argmax` on kNN@1 alone). **Layer
7** is retained (best kNN@1, AUC ~0.003 below layer 6); it is the layer that
feeds `MODEL_LAYERS` in cell 5. Layers 0–3 and 10 are deliberately omitted here
(intermediate values, same trend). Low layers (0–3) and high layers (11–12)
are clearly worse.

### `mert_330m`

| layer | kNN@1 | kNN@5 | AUC   |
| ----- | ----- | ----- | ----- |
| 4     | 0.800 | 0.737 | 0.882 |
| 6     | 0.783 | 0.767 | 0.886 |
| 8     | 0.817 | 0.767 | 0.888 |
| 9     | 0.817 | 0.770 | 0.890 |
| 10    | 0.817 | 0.773 | 0.888 |
| 12    | 0.783 | 0.727 | 0.877 |
| 16    | 0.733 | 0.673 | 0.858 |
| 20    | 0.733 | 0.630 | 0.854 |
| 24    | 0.767 | 0.607 | 0.849 |

Layers 0–3 and 5 / 7 / 11–23 are omitted (intermediate values, same profile: a
broad optimum around 6–10, clear degradation beyond 14).

8, 9 and 10 are tied on kNN@1 (0.817): the report prints **8** by a simple
tie-break (`argmax` keeps the first index), not because it is better. On the
other two metrics, **10** leads on kNN@5 and **9** on AUC; the 9 vs 10 gap is
negligible (~0.002). **Layer 10** is retained (best kNN@5); it is the layer
that feeds `MODEL_LAYERS`.

## Excluded / suspended models

### `larger_clap_music` — rejected

Collapsed embeddings (mean cosine ≈ 0.95, nearly collinear). Diagnosed from
every angle (preprocessing, pooling, forward probe, centering, vanilla HF
pipeline): the checkpoint itself is flat and cannot be recovered without
retraining. Removed from `MODELS_TO_TEST`. See `case_study_larger_clap.md`.

### `musicfm` — investigation suspended

The layer-sweep attempt **hit errors**: the metrics came back strictly
identical on layers 3, 6, 9 and 12 (0.767 / 0.607 / 0.857), and the log
reported `[musicfm] fallback per-layer: 4 forwards/track`. In other words,
layer selection did not produce distinct embeddings on that clone: the sweep
output is an artefact, not a measurement.

Decision: **the investigation is suspended, not abandoned.** The track was not
pushed further because `musicfm` trails `clap` and `muq_large` on this
genre-separability test, and fixing it would require modifying the model
facade for no gain on this test. It remains an interesting lead, though: the
poor numbers here are a **genre-separation** score, and the fine-grained
(same-genre) task is untested. It may well be worth trying on the 382-track
fine-grained playlist despite the mediocre `Playlist_Test` result. The
investigation will probably be resumed later.

Note: the `musicfm` numbers in the comparative table (raw and centered) come
from **cell 6**, not from the sweep — they are plausible, but since the model
does not allow choosing a layer, we do not know which representation they were
measured on. They are kept only to position `musicfm`.

## Open questions / next steps

- **Other models on Colab T4**: the non-`clap` models are more expensive than
  `clap`; the local machine only has a CPU, so the next benchmark run is
  planned on a Google Colab **T4** (see `README.md`).
- **Fine-grained test (382-track playlist)**: `clap` was auditioned by ear and
  the result was not convincing (only ~1/4 of tracks had a satisfactory
  kNN@1, kNN@2–5 showed inconsistencies). The other models still have to be
  tried on it. This is the only test that can actually discriminate between
  models for the target task.
- **Listening-based evaluation**: audition the orderings transition by
  transition, per `docs/evaluation_protocol.md`. This is the primary criterion
  and the only reliable measure of the target concept.
- **Centering**: listening-based comparison with and without `centered_sim`,
  per model, on a playlist that reflects the target task, before deciding
  whether to keep it.
- **Model combination** (concatenating or averaging the embeddings, centered or
  not) is an interesting lead and one of the improvement axes, but **nothing
  has been tested yet**.
- **`musicfm`**: resume later; test it on the same-genre fine-grained playlist
  despite the poor `Playlist_Test` score.
