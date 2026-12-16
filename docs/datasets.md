# Datasets

> **Status:** complete.
>
> **Owner:** this document owns the dataset descriptions (`Playlist_Test`,
> `Party House`) and their reconstruction recipe. The `data_prep` API, the
> identifier conventions and the target WAV tree → `docs/methodology.md` —
> “Data preparation”; evaluation protocol → `docs/evaluation_protocol.md`;
> scores → `docs/results.md`.
>
> **Still open (to be completed later):** legal mention (copyright + size).

## Overview

| Playlist | Size | Reference labels | Role |
|---|---|---|---|
| `Playlist_Test` | 60 tracks (6 genres × 10) | Genre (subfolder) | Coarse-grained benchmark. Built with six distinct genres to measure the models' ability to **discriminate between genres**. Some subfolders contain several tracks by the **same artist**, to probe “artist signature” similarity. |
| `Party House` | 382 tracks | **None** (no ground truth) | Fine-grained benchmark. A playlist the author sorted for personal use (at most 3-4 house subgenres); the ordering survives only in the file names and is used as a **qualitative** aid, never as ground truth nor as the basis of any metric (cf. `evaluation_protocol.md` — section “The human reference and its limits”). |

These folder names — `Playlist_Test` and `Party House` — are the canonical
dataset names used throughout this documentation and in the `ensure_wavs(...)`
calls below.

## Distribution

The audio files **are not distributed** with this repository, for copyright
and size reasons. To rebuild an equivalent corpus, follow the procedure in the
next section.

## Reconstruction via `data_prep`

The `notebooks/data_prep.py` module turns a raw playlist into the structured
WAV tree consumed by the embedding pipeline. This section covers the
**dataset-specific** inputs and the recipe; the module API, the canonical
identifiers, the target WAV tree and the conversion flags are documented once
in `docs/methodology.md` — “Data preparation”.

### 1. Expected source layout

    <playlist_name>/            # e.g. Playlist_Test/  or  Party House/
    ├── <genre A>/              # subfolder name == genre label
    │   ├── <track 1>.mp3
    │   └── ...
    └── <genre B>/
        └── ...

- The playlist folder must be named **exactly** `playlist_name`. It is located
  by `find_project_dir`, which searches `Path.cwd()` first, then its parents
  (and, when `__file__` exists, the script directory and its parents).
  **Consequence: the script must be launched from inside the repository.**
- The **genre label is the subfolder name** — it is never read from the file
  name. For `Party House`, the subfolder therefore holds the subgenre, while the
  file `stem` merely happens to carry the author's personal numbering; that
  numbering is **informational only** and is never parsed (see section 3).
- `subdirs=()` (or `None`) selects *all* subfolders. Passing an unknown
  subfolder raises `ValueError` listing the available ones.
- Genre subfolders are present **only** in `Playlist_Test`: real playlists are
  not organized by genre, so the subfolders exist specifically to build the
  labelled evaluation set (cf. `methodology.md` — “Genre labels — scope and
  purpose”).
- Accepted input formats: cf. `methodology.md` — “Naming, selection and input
  formats”.

### 2. Recipe

    from data_prep import ensure_wavs

    # Whole playlist (all subfolders)
    wav_dir, tag = ensure_wavs("Playlist_Test")
    # -> wav_dir = Path("data/wav/Playlist_Test__all"), tag = "Playlist_Test__all"

    # Restricted selection
    wav_dir, tag = ensure_wavs("Playlist_Test", ["House", "Techno"])
    # -> wav_dir = Path("data/wav/Playlist_Test__House-Techno")

The returned `tag` is the cache key expected downstream (cf. `model_zoo`
caches, e.g. `cache_dir(model_name, playlist_tag)`), so it should be kept as-is
and never re-derived by hand. Re-running `ensure_wavs` on an already converted
selection is a **no-op** on disk (only the inventory is re-listed and
re-printed).

### 3. Ordering: not ground truth

The deterministic ordering of the inventory — and what it deliberately does
**not** encode — is specified in `docs/methodology.md` — “Ordering and
reproducibility”. Dataset-specific consequences:

- The ordering of `Party House` is a subjective, personal sorting. It is not a
  ground truth, and **no metric depends on it** (cf.
  `evaluation_protocol.md` — section “The human reference and its limits”).
- `data_prep` neither parses nor validates the numbering carried by the stems;
  the stem is preserved verbatim in the track id, and that is all.
- Because the sort is lexicographic on the name, an unpadded numbering
  (`1_…`, `10_…`, `100_…`) does not follow the numbering order. This is
  expected and harmless given the point above.
