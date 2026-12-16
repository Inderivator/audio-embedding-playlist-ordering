# Results — embedding model benchmarks

> **Status:** **complete** for `Playlist_Test` — migrated from
> `notebooks/Documentation.md`.
>
> **Scope warning — single-playlist results.** All six evaluated models were
> scored on **one** playlist, `Playlist_Test` (60 tracks, 6 genres), and on
> that playlist only. None of them has been evaluated on the **382-track
> fine-grained playlist** yet, so **no model has been selected** for the
> ordering task. The tables and the ranking below only describe **genre
> separability**; see "What these metrics do and do not measure".
>
> **Missing information (to be completed later):**
> - Reconcile the gap: `README.md` marks `clap` centered kNN@1 = **todo**,
>   while this document reports 0.933.
> - Add a Regime B (`Party House`) section with the order-agreement indicators
>   (`mean_consecutive_cost`, `knn_preservation`, `permutation_null`) — not
>   present here.
> - Complete the `Playlist_Test` ranking in the README (the README only shows
>   `clap`).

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
  still be a good candidate on a **same-genre, fine-grained** playlist.
- Per `docs/evaluation_protocol.md`, the **primary** evaluation is
  **listening-based**: the orderings produced by each model are auditioned
  transition by transition, and the models' ability to order by vibe is
  compared by ear. Per `README.md`, this is the only reliable measure of the
  target concept.

Practical consequences:

- The ranking below must **not** be read as "the best model". It only ranks
  models on the genre-separability proxy, on a single 60-track playlist.
- The 382-track fine-grained playlist (same-genre, mood-driven) is the
  relevant test for the fine-grained task. It has not been run yet.
- Any conclusion on centering, layer choice, or model choice is provisional
  until it has been auditioned by ear on a playlist that reflects the actual
  task.

## Models evaluated

| model               | layer          | status on `Playlist_Test`                |
| ------------------- | -------------- | ---------------------------------------- |
| `clap`              | default (512)  | best on genre separation (see ranking)   |
| `mert_95m`          | **7**          | compared (best layer of the sweep)       |
| `mert_330m`         | **10**         | compared (best layer of the sweep)       |
| `muq_large`         | default (1024) | compared (2nd behind `clap`)             |
| `larger_clap_music` | —              | excluded (collapsed embeddings)          |
| `musicfm`           | default (1024) | investigation suspended (sweep errors)   |

## Comparative results (raw vs centered + L2)

All values below come from `Benchmark_Modèles.py`, cells 5 and 6. The disk
cache stays raw: centering is recomputed at read time, never stored, which
makes the `USE_CENTERED_SIM` toggle non-invalidating.

Methodological note: MERT headers are now evaluated **at the same layer in raw
and centered mode** (`mert_95m` layer 7, `mert_330m` layer 10), which makes the
centering delta directly comparable. In the previous run, the raw side was
measured at the default layer (12 / 24), very anisotropic, which artificially
inflated the centering effect.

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

Intuition: pre-trained embeddings are often **anisotropic** (all concentrated
in a cone of the unit sphere), which makes the cosine between any two tracks
artificially high. Removing the mean then renormalizing re-spreads the vectors
around the origin and gives cosine back some discriminating power along the
playlist's own direction.

### What the deltas show

Centering still helps, but the gains are now **modest** (+0.008 to +0.030 AUC),
now that MERT checkpoints are evaluated at their optimal layer rather than at
the last one:

- **AUC positive for all models** (+0.008 to +0.030). This is the most robust
  metric for a "vibe" ordering at the scale of the whole playlist: every model
  gains in same→different-genre separability, but only slightly.
- **The spectacular gains previously observed on MERT are gone**
  (`mert_95m` +0.131 → +0.011, `mert_330m` +0.082 → +0.028). They came from
  measuring raw at the default layer (12 / 24), very anisotropic. **Changing
  layer already fixes most of MERT anisotropy; centering only adds a small
  extra.** In other words, for MERT the "unfolding" happens first at the layer
  choice, not at centering.
- **`muq_large` and `musicfm`** gain little (AUC +0.020 / +0.030): their raw
  spaces are already well structured.
- **`clap`** is the only one to lose on kNN@1 (−0.033, 0.967 → 0.933): a
  saturation artefact, the raw side being nearly perfect on 1-NN. On the other
  hand, kNN@5 (+0.023) and AUC (+0.008) improve, which is the actual use case
  (one always looks at more than a single neighbour when ordering).
- **`mert_95m`** is the only one to regress on kNN@5 (−0.007): its raw space at
  layer 7 is already close to the centered behaviour. Its AUC still improves
  (+0.011).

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

So: centering is **encouraging** (AUC improves for all 5 retained models, and
kNN@5 improves for 4 of 5), but it is **not a settled conclusion**. It has to
be re-validated on a larger playlist (e.g. the 382-track fine-grained one)
before treating these gains as real. A different 60-track playlist could well
flip the smaller deltas.

### Decision

Centering kept in the pipeline: `USE_CENTERED_SIM = True`, and the layer sweep
is run on centered + L2 embeddings. The gain is no longer spectacular, but AUC
improves for **all** models and kNN@5 improves for 4 of 5 — the two metrics
that matter for ordering. With the caveat above: this is a **pipeline toggle**,
not a definitive result; the small deltas are to be re-checked on a larger
playlist. The apparent loss on `clap` kNN@1 is cosmetic saturation, not an
information loss.

The `larger_clap_music` case (unchanged) confirms the limit of the approach:
centering only brings a marginal gain there (+0.017 on kNN@1) because the
problem is upstream (flat embeddings), not in anisotropy.

## Ranking (genre-separability proxy, `Playlist_Test` only)

On centered + L2 cosine (the view retained for the ordering pipeline), **as a
genre-separation proxy only**:

1. **`clap`** — 0.933 / 0.823 / 0.942. Best on all three metrics **for this
   test**. Its only caveat is unchanged: its centered kNN@1 (0.933) is below
   its raw value (0.967), but remains far above all the others. Being the best
   at genre separation does **not** imply it will be the best at same-genre
   fine-grained discrimination — that is untested.

2. **`muq_large`** — 0.850 / 0.797 / 0.921. Second on kNN@5 and AUC. Its kNN@1
   (0.850) is now overtaken by `mert_95m` (0.867), but it keeps a clear lead on
   kNN@5 (0.797 vs 0.720) and AUC (0.921 vs 0.901), so it stays the #1
   challenger on the retained metrics. Gains little from centering: the space
   is already structured.

3. **`mert_95m`** — 0.867 / 0.720 / 0.901. The layer change (7 instead of 12)
   takes it from 0.700 / 0.563 / 0.800 to 0.867 / 0.720 / 0.901 — a much
   larger jump than centering. It even overtakes `mert_330m` on kNN@1 and AUC.
   Its weak point: kNN@5 (0.720), the lowest of the four retained.

4. **`mert_330m`** — 0.817 / 0.773 / 0.888. Better than `mert_95m` on kNN@5
   (0.773 vs 0.720) but lower on kNN@1 and AUC. Moving to layer 10 (instead of
   24) also improves every metric compared to the previous run.

5. **`musicfm`** — 0.767 / 0.607 / 0.857. Plausible numbers, but the sweep
   output is unreliable (see the `musicfm` section) → investigation suspended.
   Poor at genre separation here, but still a lead worth trying on the
   same-genre fine-grained playlist.

**Provisional reading:** on the `Playlist_Test` genre-separability proxy,
`clap` leads, `muq_large` follows, `mert_*` are usable as backup or for
ensembling, and `musicfm` is on hold. This does **not** decide which model to
keep: the fine-grained task is untested, and the primary criterion (listening)
has not been applied yet.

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
pushed further because `musicfm` already trails `clap` and `muq_large`
here, and fixing it would require modifying the model facade for no gain on
this test. It remains an interesting lead, though: `musicfm`'s poor numbers
here are a **genre-separation** score, and the fine-grained (same-genre) task
is untested. It may well be worth trying on the 382-track fine-grained
playlist despite the mediocre `Playlist_Test` result. The investigation will
probably be resumed later.

Note: the `musicfm` numbers in the comparative table (raw and centered) come
from **cell 6**, not from the sweep — they are plausible, but since the model
does not allow choosing a layer, we do not know which representation they were
measured on. They are kept only to position `musicfm`, not to select it.

## Open questions / next steps

- **Fine-grained test**: run the retained models on the 382-track
  same-genre playlist. This is the only test that can actually discriminate
  between models for the target task.
- **Listening-based evaluation**: audition the orderings transition by
  transition, per `docs/evaluation_protocol.md`. This is the primary criterion
  and the only reliable measure of the target concept.
- **Model combination** (concatenating or averaging the embeddings, centered or
  not) is an interesting lead and one of the improvement axes, but **nothing
  has been tested yet**.
- **`musicfm`**: investigation resumed later; test it on the same-genre
  fine-grained playlist despite the poor `Playlist_Test` score.
- **Centering on a larger playlist**: the gains above are within what a
  60-track playlist can resolve; confirm them before treating them as settled.
