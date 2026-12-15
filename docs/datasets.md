# Datasets

> **Status:** partial — the datasets are described; reconstruction via
> `data_prep` remains to be documented.
>
> **Missing information (to be completed later):**
> - How to reconstruct a compatible dataset via `data_prep`.
> - Accepted source formats, expected directory layout.
> - Details of the naming (numbering) of `Party House`.
> - Legal mention (copyright + size) — already flagged but to be formalized.

## Overview

| Playlist | Size | Reference labels | Role |
|---|---|---|---|
| `Playlist_Test` | 60 tracks (6 genres × 10) | Genre (subfolder) | Coarse-grained benchmark. Built with six distinct genres to measure the models' ability to **discriminate between genres**. Some subfolders contain several tracks by the **same artist**, to probe “artist signature” similarity. |
| `Party House` | 382 tracks | **Human order** (numbering in the file names) | Fine-grained benchmark. Manually ordered by the author and restricted to **at most 3-4 house subgenres**; used as a **qualitative reference and relative comparison baseline**, not as ground truth (cf. `evaluation_protocol.md` — section “The human reference and its limits”). |

## Distribution

The audio files **are not distributed** with this repository, for copyright
and size reasons.

> **To be completed:** explain how to reconstruct a compatible dataset via
> the `data_prep` module (`notebooks/data_prep.py`).

## Reconstruction via `data_prep`

The `notebooks/data_prep.py` module exposes the following primitives, to be
chained to rebuild the expected WAVs:

- `find_project_dir(name)` — locates the project root.
- `selection_tag(playlist_name, subdirs)` — canonical name / selection tag.
- `parse_name(name)` — parses a source file name.
- `find_track(query, names)` — finds a track by query.
- `convert_to_wav(input_path, output_path, sr=48000)` — audio conversion.
- `track_id(genre, stem)` — canonical track identifier.
- `list_tracks(input_dir, subdirs=())` — track inventory.
- `build_wavs(input_dir, wav_dir, subdirs=())` — builds the structured WAVs.

> **To be completed:** describe the end-to-end procedure (source tree →
> `build_wavs` call → target WAV tree), as well as the supported input audio
> formats and the expected file naming.
