# Methodology

> **Status:** partial — metric definitions are settled; the pipeline diagram
> and the step-by-step details still need to be illustrated.
>
> **Missing information (to be completed later):**
> - Pipeline diagram (SVG or ASCII).
> - Mathematical formulas of the metrics.
> - Retained hyperparameters (confirmed in the code, to be frozen here).
> - Actual status of the `whiten_pca` / `whiten_zca` whitening.

## Pipeline overview

The pipeline has four phases:

1. **Audio preparation** — convert tracks to WAV (48 kHz by default in the
   code) and structure them into genre subfolders
   (`data_prep.build_wavs`). *Genre subfolder structuring is only performed
   for `playlist_test`* (see below).
2. **Embedding extraction** — run the WAVs through a pre-trained model, with
   a disk cache (`model_zoo` and the `embed_clap` / `compute_embeddings`
   helpers of `Traitement_Playlist.py`).
3. **Similarity matrix** — cosine similarity on raw embeddings
   (`benchmark_metrics.compute_sim`), with an optional centering + L2 step
   (`benchmark_metrics.center_l2`).
4. **Evaluation** — genre-retrieval metrics (Regime A), meaningful only on
   the genre-labelled `playlist_test` set, plus **human listening on
   similarities**, which is the only fully coherent test of the tool's
   actual purpose (see `docs/evaluation_protocol.md`).

> **To be completed:** add a pipeline diagram and a paragraph describing each
> phase (inputs, outputs, disk artifacts).

## Data preparation

The `notebooks/data_prep.py` module covers data preparation:

- `find_project_dir`, `selection_tag`, `parse_name`, `track_id` — project
  location and canonical track naming.
- `list_tracks`, `find_track` — inventory of the available tracks.
- `convert_to_wav` — conversion (default `sr=48000` in the signature).
- `build_wavs` — builds the WAVs structured by genre.

### Genre subfolders — scope and purpose

Structuring the WAVs into genre subfolders is **only done for
`playlist_test`**. It is not a general property of the pipeline: real
playlists are not organized by genre, so the genre subfolders exist
specifically to build a **labelled evaluation set**.

The purpose of this labelling is to measure the ability of the tested models
to **discriminate between musical genres**. Consequently, every metric that
relies on the genre label is only meaningful on a playlist sorted by
genre subfolders — see “Metrics — Regime A (genre-labeled)” below.

> **To be completed:** detail the naming format (`track_id`), the convention
> for genre subfolders (only for `playlist_test`), and the supported input
> formats.

## Embedding extraction

The `notebooks/model_zoo.py` module exposes a common facade:

- `available_models` — list of available models.
- `load_model` / `unload_model` — memory management (load / release).
- `_iter_chunks`, `_select_hidden`, `_musicfm_to_tensor`, `_extract_all_layers`
  — internal helpers (audio chunking, layer selection).
- `cache_dir`, `cache_dir_all_layers`, `cache_dir_chunks` — disk cache
  locations (raw, all-layers, chunks).

**Cache strategy:** the disk cache stays **raw** — centering is recomputed at
read time and never stored, which makes the `USE_CENTERED_SIM` toggle
non-invalidating (cf. `notebooks/Documentation.md`).

> **To be completed:** detailed table of the evaluated models and their
> preprocessing (audio window, sample rate, max length, pooling). See also
> the “Evaluated models” table in `results.md`.

## Similarity matrix

- **Raw cosine** — `benchmark_metrics.compute_sim(embeddings)`.
- **Centering + L2** — `benchmark_metrics.center_l2(embeddings)`: subtracts
  the mean of the embeddings, then renormalizes with L2. Applied **in
  addition to** raw cosine, never instead of it.
- **Whitening (available in the code, not used as a reference)** —
  `benchmark_metrics.whiten_pca` and `benchmark_metrics.whiten_zca`.

> **To be completed:** state whether `whiten_pca` / `whiten_zca` were
> evaluated and with what results.

## Metrics — Regime A (genre-labeled)

> **Applicability:** these metrics require a playlist sorted by genre
> subfolders, i.e. **`playlist_test`** only. They are meaningless on real
> playlists (which have no genre labels). In particular, the confusion
> matrix, the AUC and the similarity heatmap are only relevant in this
> setting.

Implemented in `notebooks/benchmark_metrics.py`:

- **`kNN@1`, `kNN@5`** — `knn_same_genre(labels, sim, k)`: proportion of
  the k nearest neighbours that share the query track’s genre.
- **`AUC`** — `auc_same_genre(labels, sim)`: global separability
  (“same genre” class vs “different genre”) over all cosine pairs.
- **`confusion_matrix(labels, sim)`** — per-genre pair counts (same-genre
  vs cross-genre); only meaningful with genre subfolders.
- **`plot_heatmap(names, sim)`** — similarity heatmap; readable only when
  tracks are ordered by genre subfolders (blocks reveal genre structure).
- Associated helpers: `neighbors_widget` (neighbour inspection),
  `sequential_report`, `sequential_auc`.

## Evaluation — human listening (reference)

There is **no order-based metric reference** in this project.
`notebooks/Traitement_Playlist.py` is the **first prototype** written to get
an idea of what a playlist sorter could produce; only CLAP was evaluated with
it. The orderings it produced (e.g. the “party house” playlist) are **one
person's listening preferences**, not a general ground truth, so the
order-comparison helpers kept in that file — `mean_consecutive_cost`,
`knn_preservation`, `permutation_null` — are **deprecated** and must not be
used as evaluation metrics: they measure agreement with an arbitrary
reference ordering rather than the quality of the similarity model itself.

The most coherent test is **human listening on pairwise similarities**: a
listener judges whether the retrieved neighbours (and the proposed ordering)
are relevant, with no reference order involved. This is the evaluation that
matters for the actual use case, and its protocol is described in
`docs/evaluation_protocol.md`.

## `center_l2` normalization — intuition

> Pre-trained embeddings are often **anisotropic** (all concentrated in a
> cone of the unit sphere), so the cosine between two arbitrary tracks
> remains artificially high. Subtracting the mean and then renormalizing
> re-spreads the vectors around the origin and “gives back” to the cosine
> its discriminating power on the playlist’s own direction.

(Cf. `notebooks/Documentation.md` — section “Normalisation `center_l2`”.)
