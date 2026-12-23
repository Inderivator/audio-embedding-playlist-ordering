# Methodology

> **Status:** complete for the current scope — data preparation, embedding
> extraction, similarity matrix, Regime A metric formulas, and retained
> evaluation hyperparameters.
>
> **Single-owner map:** dataset descriptions and reconstruction →
> `docs/datasets.md`; evaluation protocol (human reference) →
> `docs/evaluation_protocol.md`; scores, the evaluated-model table and the
> **interpretation** of the genre metrics → `docs/results.md`. This document
> owns the pipeline, the similarity matrix (`center_l2`) definition and
> rationale, and the metric formulas.

## Scope — why evaluate embedding models rather than train

### A reorderer is only as good as the similarity it optimizes

A reorderer is only as good as the similarity it optimizes. The ordering
system itself — cost function, search procedure, whatever it is — can be
perfect: if the underlying representation does not judge "vibe" similarity
the way a human listener does, the resulting order will be wrong. The first
phase of the project is therefore *not* building the reorderer, but
evaluating which pretrained audio embedding model is capable of fine-grained
musical similarity judgments. The benchmarks in this repository are that
evaluation, and they are what decides which model the application should be
built on.

### Why benchmark rather than train

The long-term goal of the project is a playlist reorderer, but its target task
— "vibe similarity" — is not specified enough to be learned directly. It has
no canonical labels, no reference dataset, and no accepted metric beyond human
listening (cf. `docs/evaluation_protocol.md`). Building such a dataset is a
project in itself: it would require defining an annotation protocol for
fine-grained "vibe closeness", collecting pairwise judgments at scale, and
validating inter-annotator agreement — all before any training could start.
Independently of the data question, training (or even fine-tuning) a music
foundation model is out of the compute budget this project was developed
under: CPU-only personal compute, with free Colab T4 sessions planned for the
later listening-based stages.

Benchmarking existing pretrained audio embedding models is therefore the
rational first step: this repository holds that evaluation — it is a benchmark
project, not a training project, and the absence of model training is a
deliberate scoping decision rather than an oversight. The ordering step itself
(still an early prototype — see `experiments/ordering_experiment.py`) is
designed to be built on top of the selected model's embeddings.

## Pipeline overview

The pipeline has four phases; the disk artifacts of each phase are shown in
the diagram below.

    playlist source folder (organised in genre subfolders for Playlist_Test)
            │
            ▼  data_prep.ensure_wavs / build_wavs  (ffmpeg, mono, 48 kHz)
    data/wav/<playlist>__<selection>/<genre>__<stem>.wav
            │
            ▼  model_zoo.get_embeddings(model, wav_dir, tag)   [disk-cached]
    data/embeddings/<model>/<tag>/<embed_cfg>/embeddings.npy   (n_tracks × dim, L2-normalised)
                             …/names.npy, …/meta.json
            │
            ▼  benchmark_metrics.compute_sim(embeddings)
    cosine similarity matrix (n_tracks × n_tracks)
            │
            ├─ optional: benchmark_metrics.center_l2 (recomputed at read time, never cached)
            ▼
    evaluation
      • Regime A (genre-labelled, Playlist_Test only): kNN@1/5, AUC, confusion, heatmap
      • reference: human listening on pairwise similarities

Each phase in detail:

1. **Audio preparation** — `data_prep.ensure_wavs` / `build_wavs` converts
   each selected audio file to mono WAV (ffmpeg, 48 kHz default in the
   signature). The genre label comes from the source subfolder name and is
   carried into the output filename (`<genre>__<stem>.wav`); the output
   directory is flat. *Genre-labelled source subfolders are only present
   for `Playlist_Test`* (see `docs/datasets.md`). Input: playlist folder
   (optionally a subselection of subfolders); output:
   `data/wav/<tag>/<genre>__<stem>.wav`, where `tag` is produced by
   `selection_tag`.
2. **Embedding extraction** — `model_zoo.get_embeddings(model, wav_dir,
   tag)` runs the WAVs through a pre-trained model and writes a disk cache.
   Input: the WAV directory + `playlist_tag`. Output:
   `data/embeddings/<model>/<tag>/<embed_cfg>/embeddings.npy`
   (L2-normalised `(n_tracks, dim)`), plus `names.npy` and `meta.json`.
   Multi-layer sweep and per-chunk variants live in separate caches (see
   “Embedding extraction”).
3. **Similarity matrix** — `benchmark_metrics.compute_sim(embeddings)` (raw
   cosine), with an optional `center_l2` step that is recomputed at read
   time and never cached.
4. **Evaluation** — genre-retrieval metrics (Regime A), meaningful only on
   the genre-labelled `Playlist_Test` set, plus **human listening on
   similarities**, the reference evaluation of the tool's actual purpose
   (see `docs/evaluation_protocol.md`).

## Data preparation

The `notebooks/data_prep.py` module covers data preparation; this section is
the single reference for its API and conventions (dataset inputs and the
reconstruction recipe live in `docs/datasets.md`).

- `find_project_dir`, `selection_tag`, `parse_name`, `track_id` — project
  location and canonical track naming.
- `list_tracks`, `find_track` — inventory of the available tracks.
- `convert_to_wav` — conversion (default `sr=48000` in the signature).
- `build_wavs` — builds the WAVs, labelled by genre.
- `ensure_wavs` — high-level entry point: locates the playlist folder,
  converts the selection, and returns `(wav_dir, tag)`. It is exactly the
  composition of:
  1. `input_dir = find_project_dir(playlist_name)`
  2. `tag = selection_tag(playlist_name, subdirs)`
  3. `build_wavs(input_dir, WAV_ROOT / tag, subdirs)` which itself:
     - calls `list_tracks(input_dir, subdirs)` → `[(path, genre), ...]`
     - derives `tid = track_id(genre, src.stem)` for each track
     - calls `convert_to_wav(src, wav_dir / f"{tid}.wav")`
  4. returns `(WAV_ROOT / tag, tag)`.

### Genre labels — scope and purpose

The genre label comes from the **source subfolder name**: `list_tracks`
enumerates the subfolders of the playlist directory and pairs each audio
file with the name of its parent subfolder. That label is carried into the
output WAV filename (`<genre>__<stem>.wav`); the output directory itself is
flat (`data/wav/<tag>/`).

Organizing the source playlist into genre subfolders is **only done for
`Playlist_Test`**. It is not a general property of the pipeline: real
playlists are not organized by genre, so the genre subfolders exist
specifically to build a **labelled evaluation set** (cf.
`docs/datasets.md`).

The purpose of this labelling is to measure the ability of the tested models
to **discriminate between musical genres**. Consequently, every metric that
relies on the genre label is only meaningful on a playlist sorted by
genre subfolders — see “Metrics — Regime A (genre-labeled)” below.

### Naming, selection and input formats

- **Selection tag** — `selection_tag(playlist_name, subdirs)` returns
  `<playlist>__all` when no subfolder is restricted, otherwise
  `<playlist>__<sub1>-<sub2>-...` (subfolders sorted). The tag names the
  output directory `data/wav/<tag>/` (`WAV_ROOT = Path("data/wav")`,
  **relative to the working directory**) and acts as the cache key shared
  with `model_zoo.get_embeddings`.
- **Track id** — `track_id(genre, stem)` returns `<genre>__<stem>`; the WAV
  is written to `data/wav/<tag>/<genre>__<stem>.wav` (one file per track).
  `parse_name` is the inverse: it splits on the first `__` into
  `(genre, title)`, so a title containing `__` is still decoded correctly.
  The `stem` is copied **verbatim** into the id: `data_prep` never interprets
  it (no numbering parsing, no validation).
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

### Ordering and reproducibility

`list_tracks` iterates subfolders in `sorted()` (alphabetical) order and files
in `sorted()` order on the `Path` objects, i.e. **lexicographic on the file
name**. This ordering serves **reproducibility only**: it freezes the
track-index ↔ file correspondence so that names, cached embeddings and
similarity matrices stay aligned from one run (or machine) to the next. It
carries **no semantic meaning** and is not an attempt to reproduce any
author's personal ordering (dataset-specific consequences in
`docs/datasets.md`).

Downstream code that needs a different presentation order may re-sort the
names for readability (e.g. `natural_key` / `sorted_index` in
`notebooks/benchmark_metrics.py`). That is a display choice: the permutation
must never feed a metric, only a plot.

## Embedding extraction

The `notebooks/model_zoo.py` module is the single “model” dependency of the
benchmark. Public facade:

- `available_models()` — list the registered model names.
- `load_model(name)` / `unload_model(name)` — lazy load (auto-download of
  weights from HuggingFace on first call) and explicit release (RAM + VRAM).
  Loads are cached (`_LOADED`) for the lifetime of the process.
- `get_embeddings(model_name, wav_dir, playlist_tag, force=False)` — main
  entry point. Returns `(embeddings, names)` where `embeddings` is the
  L2-normalised `(n_tracks, dim)` matrix. Uses the disk cache unless
  `force=True`.
- `get_embeddings_all_layers(model_name, wav_dir, playlist_tag, force=False,
  layers=None)` — multi-layer sweep (MERT / MusicFM). One forward per chunk
  yields every hidden state; returns `({layer_idx: (n_tracks, dim)}, names,
  layers)` and lives in a cache that is **independent of `embed_cfg["layer"]`**,
  so switching the mono-layer index never invalidates a sweep and vice versa.
- `get_embeddings_with_chunks(model_name, wav_dir, playlist_tag, force=False)`
  — chunk-level variant (CLAP family only, per `_EMBED_CHUNKERS`). Returns
  `(chunks, embeddings, names)`; chunks are L2-normalised per line. Stored in
  a dedicated `chunks/` sub-folder, independent of the mean cache.
- `cache_dir`, `cache_dir_all_layers`, `cache_dir_chunks` — disk cache
  locations.

Internal helpers (not part of the contract): `_iter_chunks`, `_select_hidden`,
`_musicfm_to_tensor`, `_extract_all_layers`, per-family embedders
(`_embed_clap`, `_embed_hidden_states`, `_embed_muq`, `_embed_musicfm`).

### Evaluated models

`MODELS` in `model_zoo` registers six models. Each entry fixes `model_id`,
`dim` and `embed_cfg`. `embed_cfg` encodes only what changes the embeddings:
`sr`, `chunk_sec`, `pool` (part of the cache key, descriptive — see the
`clap_pool` note below) and `layer` when the model exposes hidden states.

| Name | `model_id` | sr | window (`chunk_sec`) | per-chunk pooling | layer | dim |
|------|------------|----|----------------------|-------------------|-------|-----|
| `clap` | `laion/clap-htsat-unfused` | 48 kHz | 10 s | `pooler_output` (default) / `mean_hidden` opt-in | – | 512 |
| `larger_clap_music` | `laion/larger_clap_music` | 48 kHz | 10 s | `pooler_output` (default) / `mean_hidden` opt-in | – | 512 |
| `mert_95m` | `m-a-p/MERT-v1-95M` | 24 kHz | 10 s | mean over T of hidden states | -1 (last) | 768 |
| `mert_330m` | `m-a-p/MERT-v1-330M` | 24 kHz | 10 s | mean over T of hidden states | -1 (last) | 1024 |
| `muq_large` | `OpenMuQ/MuQ-large-msd-iter` | 24 kHz | 30 s | mean over T of hidden states | -1 (last) | 1024 |
| `musicfm` | `minzwon/MusicFM` | 24 kHz | 30 s | mean over T of layer-10 hidden states | 10 | 1024 |

Chunking and aggregation (per track):

- The WAV is loaded with librosa at the model’s `sr`.
- It is split into `chunk_sec`-second windows.
- CLAP: last chunk is kept as-is (no padding). MERT / MuQ / MusicFM: chunks
  are zero-padded to `chunk_sec` and a trailing chunk shorter than **1 s** is
  dropped.
- Per-chunk embeddings are **arithmetic-averaged**, then the mean is
  L2-normalised per track — so downstream cosine similarity is a plain dot
  product.

CLAP pooling option: `model_kwargs["clap_pool"]` (per-model inference option,
not part of `embed_cfg`) selects `"pooler"` (default, historical behaviour)
or `"mean_hidden"` (mean-pool of the last hidden states, then
`audio_projection`). Because `model_kwargs` is part of the cache key,
switching the option creates a dedicated cache sub-folder (`_model_kwargs_slug`)
without invalidating the default one; only the pooling changes, the weights
are shared. Note that the `pool` key of `embed_cfg` is retained for cache-key
clarity but is not read by any embedder — the actual CLAP pooling is
`clap_pool` in `model_kwargs`.

See also the “Evaluated models” table in `docs/results.md` for the models
actually evaluated with their final scores.

**Cache strategy:** the disk cache stays **raw** — centering is recomputed at
read time and never stored, which makes the `USE_CENTERED_SIM` toggle
non-invalidating (cf. `notebooks/Documentation.md`). Folder layout:

- mono-layer: `data/embeddings/<model>/<tag>/<embed_cfg>/[<model_kwargs>]/`
  → `embeddings.npy`, `names.npy`, `meta.json` (validated against `model_id`,
  `embed_cfg`, `model_kwargs`, `EMBED_VERSION`).
- multi-layer: same folder scheme but `embed_cfg` **without** `layer`; files
  `embeddings_all_layers.npz` and `meta_all_layers.json`.
- chunks: `…/chunks/` with `chunks.npy`, `chunk_offsets.npy`, `names.npy`,
  `embeddings.npy`, `meta.json` (`CHUNKS_VERSION`).

`embed_cfg` never contains metric parameters (`k`, AUC setup, threshold):
changing an evaluation parameter never invalidates an embedding cache.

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
> subfolders, i.e. **`Playlist_Test`** only. They are meaningless on real
> playlists (which have no genre labels). In particular, the confusion
> matrix, the AUC and the similarity heatmap are only relevant in this
> setting.
>
> **Guard:** all three metrics share the same applicability check,
> `benchmark_metrics.has_genre_labels(names)`, which requires **at least
> two distinct non-empty genres**. On an unlabeled playlist (e.g.
> `Party House`) or a single-genre playlist, the metric functions return
> `NaN`/`{}` and the report skips them; evaluation then falls back to
> human listening (see `docs/evaluation_protocol.md`).

Implemented in `notebooks/benchmark_metrics.py`. Notations used below:

- `N`: number of tracks in the playlist.
- `sim ∈ [-1, 1]^{N × N}`: symmetric cosine similarity matrix
  (`compute_sim(embeddings)`, or after `center_l2` when
  `USE_CENTERED_SIM = True`). Diagonal `sim[i, i] = 1.0` since the rows
  are L2-normalised (raw or after `center_l2`).
- `g_i`: genre label of track `i`, `G = unique({g_i})`, `|G| ≥ 2`.
- `N_k(i)`: the k nearest neighbours of `i` under cosine, **excluding `i`
  itself** — obtained by sorting `-sim[i, :]` descending and dropping the
  first entry (which is `sim[i, i] = 1.0`; exact whenever self-similarity
  is unique, which holds unless two tracks share identical embeddings).

### kNN@k

For each query `i`, the fraction of its k nearest neighbours that share
its genre, averaged over all `N` tracks:

    kNN@k = (1 / N) · Σ_{i=1..N} (1 / k) · Σ_{j ∈ N_k(i)} 1[ g_j = g_i ]

- `k` is clamped to `min(k, N - 1)` for very small playlists
  (`knn_same_genre` guards `N < 2` and returns `NaN`).
- Reported for `k = 1` (`kNN@1`) and `k = 5` (`kNN@5`).
- Range `[0, 1]`; chance baseline `≈ 1 / |G|` (printed as
  `Baseline hasard` in `geometry_report`).

### AUC (Mann-Whitney)

Over all **unordered pairs** `P = {(i, j) : i < j}`, `|P| = N(N-1)/2`:

    P⁺ = {(i, j) ∈ P : g_i = g_j}      n⁺ = |P⁺|   (same-genre pairs)
    P⁻ = P \ P⁺                        n⁻ = |P⁻|   (cross-genre pairs)

Let `rank(s_ij)` be the **ascending** rank of the pair similarity `s_ij`
among all pairs (`scipy.stats.rankdata`; ties get average ranks). Then:

    R⁺  = Σ_{(i, j) ∈ P⁺} rank(s_ij)
    AUC = ( R⁺ − n⁺ (n⁺ + 1) / 2 ) / ( n⁺ · n⁻ )

- Standard Mann-Whitney U formulation with `n_pos = n⁺` and
  `n_neg = n⁻`.
- Range `[0, 1]`; `0.5` = chance, `1.0` = perfect separation of
  same-genre vs cross-genre pairs. `NaN` if `n⁺ = 0` or `n⁻ = 0`
  (degenerate label distribution).
- No sampling / no stratification: every unordered pair is used.
- **AUC is a *genre*-separability proxy, not a vibe metric** — see
  `docs/results.md` (“What these metrics do and do not measure”).

### Confusion matrix

Square `|G| × |G|` matrix, rows = **true genre**, columns = **genre of
the top-1 nearest neighbour** (under cosine, excluding self):

    CM[r, c] = #{ i : g_i = r  and  g_{ argmax_{j ≠ i} sim[i, j] } = c }

- Diagonal = correct 1-NN genre retrievals; off-diagonal = genre
  cross-talk. Row sums give per-genre track counts.
- Only meaningful with genre subfolders.

### Visualisation

- **`plot_heatmap(names, sim)`** — cosine similarity heatmap; tracks are
  auto-sorted by `(genre, natural_key(titre))` on labelled playlists (so
  genre block structure is visible) and by `natural_key(name)` otherwise.
- **`neighbors_widget(names, sim, k0=15)`** — interactive neighbour
  inspection (dropdown reference track + slider `k`).

### Retained evaluation hyperparameters

| Parameter | Retained value | Notes |
|-----------|----------------|-------|
| `k` (kNN) | `1` and `5` | Reported as `kNN@1` and `kNN@5`. |
| AUC pairs | all unordered pairs (`N(N-1)/2`) | No sampling, no stratification. |
| AUC statistic | Mann-Whitney U, ascending ranks | `scipy.stats.rankdata` default (ties = average ranks). |
| Threshold | **none** | All three metrics are **threshold-free** — no decision boundary, no margin, no τ. |
| Applicability | ≥ 2 distinct non-empty genres | `has_genre_labels(names)`; otherwise metric returns `NaN` / report skipped. |
| Chance baseline | AUC = 0.5, kNN@1 ≈ 1/\|G\| | Printed by `geometry_report`. |

Notes:

- `n_components` in `whiten_pca` defaults to `min(N-1, d, 128)`; the
  whitening path is **out of the reference protocol** (see “Similarity
  matrix”) and is not part of the retained hyperparameter set above.
- `USE_CENTERED_SIM` and `MODEL_LAYERS` are similarity-representation and
  final-layer choices (see `docs/results.md`), **not** metric
  hyperparameters — they never change the formulas above.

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
criterion that matters for the real use case; the protocol and its limits are
described in `docs/evaluation_protocol.md`.

## `center_l2` normalization — intuition

> Pre-trained embeddings are often **anisotropic** (all concentrated in a
> cone of the unit sphere), so the cosine between two arbitrary tracks
> remains artificially high. Subtracting the mean and then renormalizing
> re-spreads the vectors around the origin and “gives back” to the cosine
> its discriminating power on the playlist’s own direction.

(Cf. `notebooks/Documentation.md` — section “Normalisation `center_l2`”.
Observed effect and sample-size limits: `docs/results.md` — “Normalization
`center_l2`”.)
