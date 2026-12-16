# Datasets

> **Status:** the datasets are described and the reconstruction procedure is
> documented below (section "Reconstruction via `data_prep`").
>
> **Still open (to be completed later):**
> - Legal mention (copyright + size) — flagged, to be formalized.

## Overview

| Playlist | Size | Reference labels | Role |
|---|---|---|---|
| `Playlist_Test` | 60 tracks (6 genres × 10) | Genre (subfolder) | Coarse-grained benchmark. Built with six distinct genres to measure the models' ability to **discriminate between genres**. Some subfolders contain several tracks by the **same artist**, to probe “artist signature” similarity. |
| `Party House` | 382 tracks | **None** (no ground truth) | Fine-grained benchmark. A playlist the author sorted for personal use (at most 3-4 house subgenres); the ordering survives only in the file names and is used as a **qualitative** aid, never as ground truth nor as the basis of any metric (cf. `evaluation_protocol.md` — section “The human reference and its limits”). |

## Distribution

The audio files **are not distributed** with this repository, for copyright
and size reasons. To rebuild an equivalent corpus, follow the procedure in the
next section.

## Reconstruction via `data_prep`

The `notebooks/data_prep.py` module contains everything needed to turn a raw
playlist into the structured WAV tree consumed by the embedding pipeline. It
exposes the following primitives:

- `find_project_dir(name)` — locates a directory named `name`, searching the
  CWD and then walking up its parents.
- `selection_tag(playlist_name, subdirs)` — canonical selection tag.
- `parse_name(name)` — splits a canonical id into `(genre, title)`.
- `find_track(query, names)` — resolves a track index from a query.
- `convert_to_wav(input_path, output_path, sr=48000)` — ffmpeg conversion.
- `track_id(genre, stem)` — canonical track identifier.
- `list_tracks(input_dir, subdirs=())` — track inventory.
- `build_wavs(input_dir, wav_dir, subdirs=())` — builds the structured WAVs.
- `ensure_wavs(playlist_name, subdirs=())` — high-level entry point.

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
- **Accepted input formats:** `.mp3`, `.m4a`, `.wav`, `.flac`, `.aac`
  (`AUDIO_EXTS`). Any other extension is silently ignored by `list_tracks`.
- The **genre label is the subfolder name** — it is never read from the file
  name. For `Party House`, the subfolder therefore holds the subgenre, while the
  file `stem` merely happens to carry the author's personal numbering; that
  numbering is **informational only** and is never parsed (see section 5).
- `subdirs=()` (or `None`) selects *all* subfolders. Passing an unknown
  subfolder raises `ValueError` listing the available ones.

### 2. Canonical identifiers

    track_id(genre, stem)  ->  f"{genre}__{stem}"      # e.g. "House__001 - My Track"
    parse_name(name)       ->  genre, titre            # split("__", 1)

- The separator is `__` and `parse_name` splits on the **first** occurrence, so
  a title containing `__` is still decoded correctly.
- `find_track(query, names)` resolves a track from its exact id, or from a
  case-insensitive fragment; it raises `ValueError` on ambiguity (listing the
  candidates) or on no match.
- The `stem` is copied **verbatim** into the id: `data_prep` never interprets
  it (no numbering parsing, no validation).

### 3. Target WAV tree

- `WAV_ROOT = Path("data/wav")` — **relative to the working directory**.
- Run tag: `selection_tag(playlist_name, subdirs)`
  - no `subdirs` → `f"{playlist_name}__all"`
  - otherwise → `f"{playlist_name}__" + "-".join(sorted(subdirs))`
- Output directory: `data/wav/<tag>/`, one file per track.

    data/wav/
    └── Playlist_Test__all/
        ├── House__<stem>.wav
        ├── Techno__<stem>.wav
        └── ...

Each file is produced by `convert_to_wav` via ffmpeg with flags
`-ac 1 -ar 48000 -vn` (mono, 48 kHz, video stream stripped). The conversion is
**idempotent**: if the destination already exists, it is left untouched.

### 4. End-to-end procedure

    from data_prep import ensure_wavs

    # Whole playlist (all subfolders)
    wav_dir, tag = ensure_wavs("Playlist_Test")
    # -> wav_dir = Path("data/wav/Playlist_Test__all"), tag = "Playlist_Test__all"

    # Restricted selection
    wav_dir, tag = ensure_wavs("Playlist_Test", ["House", "Techno"])
    # -> wav_dir = Path("data/wav/Playlist_Test__House-Techno")

`ensure_wavs` is exactly the composition of:

1. `input_dir = find_project_dir(playlist_name)`
2. `tag = selection_tag(playlist_name, subdirs)`
3. `build_wavs(input_dir, WAV_ROOT / tag, subdirs)` which itself:
   - calls `list_tracks(input_dir, subdirs)` → `[(path, genre), ...]`
   - derives `tid = track_id(genre, src.stem)` for each track
   - calls `convert_to_wav(src, wav_dir / f"{tid}.wav")`
4. returns `(WAV_ROOT / tag, tag)`.

The returned `tag` is the cache key expected downstream (cf. `model_zoo`
caches, e.g. `cache_dir(model_name, playlist_tag)`), so it should be kept as-is
and never re-derived by hand.

Re-running `ensure_wavs` on an already converted selection is a **no-op** on
disk (only the inventory is re-listed and re-printed).

### 5. Ordering: deterministic, not ground truth

`list_tracks` iterates subfolders in `sorted()` (alphabetical) order and files
in `sorted()` order on the `Path` objects, i.e. **lexicographic on the file
name**. This ordering serves **reproducibility only**: it freezes the
track-index ↔ file correspondence so that names, cached embeddings and
similarity matrices stay aligned from one run (or machine) to the next.

It carries **no semantic meaning** and is *not* an attempt to reproduce the
author's personal ordering of `Party House`:

- The ordering of `Party House` is a subjective, personal sorting. It is not a
  ground truth, and **no metric depends on it** (cf.
  `evaluation_protocol.md` — section “The human reference and its limits”).
- `data_prep` neither parses nor validates the numbering carried by the stems;
  the stem is preserved verbatim in the track id, and that is all.
- Because the sort is lexicographic on the name, an unpadded numbering
  (`1_…`, `10_…`, `100_…`) does not follow the numbering order. This is
  expected and harmless given the point above.
- Downstream code that needs a different presentation order may re-sort the
  names for readability (e.g. `natural_key` / `sorted_index` in
  `notebooks/benchmark_metrics.py`). That is a display choice: the permutation
  must never feed a metric, only a plot.
