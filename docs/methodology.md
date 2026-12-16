# Methodology

> **Status:** partial — metric definitions are settled; the pipeline diagram
> and the step-by-step details still need to be illustrated.
>
> **Missing information (to be completed later):**
> - Pipeline diagram (SVG or ASCII).
> - Mathematical formulas of the metrics.
> - Retained hyperparameters (confirmed in the code, to be frozen here).

## Pipeline overview

The pipeline has four phases:

1. **Audio preparation** — convert tracks to WAV (48 kHz by default in the
   code) and derive a genre label from the source subfolder name
   (`data_prep.build_wavs`). *Genre-labelled source subfolders are only
   present for `playlist_test`* (see below).
2. **Embedding extraction** — run the WAVs through a pre-trained model, with
   a disk cache (`model_zoo.get_embeddings`, driven by the model facade
   `available_models` / `load_model` / `unload_model`).
3. **Similarity matrix** — cosine similarity on raw embeddings
   (`benchmark_metrics.compute_sim`), with an optional centering + L2 step
   (`benchmark_metrics.center_l2`).
4. **Evaluation** — genre-retrieval metrics (Regime A), meaningful only on
   the genre-labelled `playlist_test` set, plus **human listening on
   similarities**, the reference evaluation of the tool's actual purpose
   (see `docs/evaluation_protocol.md`).

> **To be completed:** add a pipeline diagram and a paragraph describing each
> phase (inputs, outputs, disk artifacts).

## Data preparation

The `notebooks/data_prep.py` module covers data preparation:

- `find_project_dir`, `selection_tag`, `parse_name`, `track_id` — project
  location and canonical track naming.
- `list_tracks`, `find_track` — inventory of the available tracks.
- `convert_to_wav` — conversion (default `sr=48000` in the signature).
- `build_wavs` — builds the WAVs, labelled by genre.
- `ensure_wavs` — high-level entry point: locates the playlist folder,
  converts the selection, and returns `(wav_dir, tag)`.

### Genre labels — scope and purpose

The genre label comes from the **source subfolder name**: `list_tracks`
enumerates the subfolders of the playlist directory and pairs each audio
file with the name of its parent subfolder. That label is carried into the
output WAV filename (`<genre>__<stem>.wav`); the output directory itself is
flat (`data/wav/<tag>/`).

Organizing the source playlist into genre subfolders is **only done for
`playlist_test`**. It is not a general property of the pipeline: real
playlists are not organized by genre, so the genre subfolders exist
specifically to build a **labelled evaluation set**.

The purpose of this labelling is to measure the ability of the tested models
to **discriminate between musical genres**. Consequently, every metric that
relies on the genre label is only meaningful on a playlist sorted by
genre subfolders — see “Metrics — Regime A (genre-labeled)” below.

### Naming, selection and input formats

- **Selection tag** — `selection_tag(playlist_name, subdirs)` returns
  `<playlist>__all` when no subfolder is restricted, otherwise
  `<playlist>__<sub1>-<sub2>-...` (subfolders sorted). The tag names the
  output directory `data/wav/<tag>/` (`WAV_ROOT = Path("data/wav")`) and
  acts as the cache key shared with `model_zoo.get_embeddings`.
- **Track id** — `track_id(genre, stem)` returns `<genre>__<stem>`; the WAV
  is written to `data/wav/<tag>/<genre>__<stem>.wav`. `parse_name` is the
  inverse: it splits on the first `__` into `(genre, title)`.
- **Track lookup** — `find_track(query, names)` accepts an exact track id or
  a case-insensitive fragment, and raises `ValueError` on ambiguity or no
  match.
- **Supported input formats** — `.mp3`, `.m4a`, `.wav`, `.flac`, `.aac`
  (`AUDIO_EXTS`, matched case-insensitively on the suffix).
- **Conversion** — `convert_to_wav` runs `ffmpeg` to mono 48 kHz
  (`-ac 1 -ar 48000 -vn`). It is idempotent: an existing destination is
  returned untouched, so re-running `build_wavs` on an already converted
  selection is a no-op.
- **Failure modes** — `list_tracks` raises `ValueError` if a requested
  subfolder does not exist; `ensure_wavs` raises `FileNotFoundError` if the
  playlist folder cannot be located; `build_wavs` prints a message and
  returns an empty list when no audio file matches the selection.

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
- **Whitening (available in the code, out of the reference protocol)** —
  `benchmark_metrics.whiten_pca` and `benchmark_metrics.whiten_zca` exist
  in the codebase but are **not** part of the reference similarity protocol,
  which relies on raw cosine (`compute_sim`) and the optional `center_l2`
  normalization only. No reference comparison involves whitening.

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
- Associated helper: `neighbors_widget` (interactive neighbour inspection).

## Evaluation — human listening (reference)

Genre metrics (Regime A) quantify one specific property — the ability of a
model to separate genres — on a purpose-built labelled set. They are **not**
the evaluation of the tool's actual purpose, which is playlist ordering.
A track ordering is subjective by nature: there is no general ground truth
to compare a proposed ordering against, and any metric based on agreement
with a reference ordering would measure one listener's preferences rather
than the quality of the similarity model. Such metrics are therefore
deliberately excluded from the evaluation protocol.

The reference evaluation is **human listening on pairwise similarities**:
a listener judges whether the retrieved neighbours — and the ordering built
from them — are relevant, with no reference order involved. This is the
criterion that matters for the real use case; its protocol is described in
`docs/evaluation_protocol.md`.

## `center_l2` normalization — intuition

> Pre-trained embeddings are often **anisotropic** (all concentrated in a
> cone of the unit sphere), so the cosine between two arbitrary tracks
> remains artificially high. Subtracting the mean and then renormalizing
> re-spreads the vectors around the origin and “gives back” to the cosine
> its discriminating power on the playlist’s own direction.

(Cf. `notebooks/Documentation.md` — section “Normalisation `center_l2`”.)
