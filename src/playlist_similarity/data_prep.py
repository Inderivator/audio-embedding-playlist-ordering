# %% Data preparation
#
# Audio discovery and conversion to WAV. No model logic here.
#
# Typical import from other scripts:
#
#     from playlist_similarity.data_prep import ensure_wavs, parse_name, find_track

# %% Imports
import subprocess
from pathlib import Path


# %% Configuration
# Root directory for converted WAVs (one subdirectory per selection).
WAV_ROOT = Path("data/wav")


# %% Project location
def find_project_dir(name):
    """Look up a directory named `name` starting from CWD then walking parents."""
    candidates = [Path.cwd()]
    try:
        candidates.append(Path(__file__).resolve().parent)
    except NameError:
        pass  # no __file__ in a plain notebook / interpreter
    bases = []
    for c in candidates:
        bases.extend([c, *c.parents])
    for base in bases:
        candidate = base / name
        if candidate.is_dir():
            return candidate
    return None


def selection_tag(playlist_name, subdirs):
    """Unique tag per selection, to keep caches separate across runs."""
    if not subdirs:
        return f"{playlist_name}__all"
    return f"{playlist_name}__" + "-".join(sorted(subdirs))


# %% Naming / track lookup helpers
def parse_name(name):
    """Split (genre, title) from an identifier 'genre__title'."""
    genre, title = name.split("__", 1)
    return genre, title


def find_track(query, names):
    """Find the index of a track given either:
       - its exact name (e.g. 'House__title'),
       - a substring of its name (case-insensitive)."""
    q = str(query).strip()

    exact = [i for i, n in enumerate(names) if n == q]
    if len(exact) == 1:
        return exact[0]

    sub = [i for i, n in enumerate(names) if q.lower() in n.lower()]
    if len(sub) == 1:
        return sub[0]

    candidates = exact or sub
    if candidates:
        raise ValueError(
            f"Ambiguous query {query!r}. Candidates: "
            f"{[names[i] for i in candidates[:10]]}"
        )
    raise ValueError(f"No track matches {query!r}.")


# %% ffmpeg conversion (mp3/m4a -> wav)
def convert_to_wav(input_path, output_path, sr=48000):
    """Convert any audio format to mono 48 kHz WAV via ffmpeg."""
    if output_path.exists():
        return output_path
    cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-ac", "1", "-ar", str(sr), "-vn",
        str(output_path),
    ]
    subprocess.run(cmd, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return output_path


# %% Selection and conversion
AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".flac", ".aac"}


def track_id(genre, stem):
    """Unique identifier for a track, prefixed by its genre."""
    return f"{genre}__{stem}"


def list_tracks(input_dir, subdirs=()):
    """List tracks (audio_path, genre) grouped by subdirectory.

    `subdirs` restricts the selection to specific subdirectories; an empty value
    (or None) takes every available subdirectory.

    The return order (sorted subdirectories, then files sorted by name, i.e.
    lexicographic) is only for reproducibility: it pins the index <-> file
    mapping so that names, cached embeddings, and similarity matrices stay
    aligned from one run to the next. It carries no semantic meaning and does
    not attempt to mimic a human ordering.
    """
    available = sorted(p.name for p in input_dir.iterdir() if p.is_dir())
    selected = set(subdirs) if subdirs else set(available)
    unknown = selected - set(available)
    if unknown:
        raise ValueError(
            f"Subdirectory(ies) not found in {input_dir}: "
            f"{sorted(unknown)}. Available: {available}"
        )

    tracks = []
    for name in sorted(selected):
        files = sorted(p for p in (input_dir / name).iterdir()
                       if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
        tracks.extend((p, name) for p in files)
    return tracks


def build_wavs(input_dir, wav_dir, subdirs=()):
    """Convert all selected tracks to WAV (idempotent).

    Because `convert_to_wav` is a no-op when the destination already exists,
    re-running this function on an already-converted selection does nothing.
    """
    tracks = list_tracks(input_dir, subdirs)
    if not tracks:
        print(f"No audio files found for {input_dir} "
              f"(selection: {subdirs or 'all subdirectories'}).")
        return []

    wav_dir.mkdir(parents=True, exist_ok=True)
    genres = sorted({g for _, g in tracks})
    print(f"{len(tracks)} files detected - genres: {', '.join(genres)}.")

    out = []
    for i, (src, genre) in enumerate(tracks, 1):
        tid = track_id(genre, src.stem)
        dst = wav_dir / f"{tid}.wav"
        convert_to_wav(src, dst)
        out.append(dst)
        print(f"[{i}/{len(tracks)}] {src.name} -> {tid} (OK)")
    return out


# %% High-level entry point used by Benchmark_Modeles.py
def ensure_wavs(playlist_name, subdirs=()):
    """Ensure WAVs exist for the selection and return (wav_dir, tag).

    - Locates the playlist directory (searching CWD and its parents).
    - Converts anything not already present (idempotent).
    - Returns the WAV directory and the run tag, to be used as a cache key
      by `model_zoo.get_embeddings`.
    """
    input_dir = find_project_dir(playlist_name)
    if input_dir is None:
        raise FileNotFoundError(
            f"Playlist directory '{playlist_name}' not found. Check its name "
            "and location, or run the script from the project root "
            f"(current working directory: {Path.cwd()})."
        )
    tag = selection_tag(playlist_name, subdirs)
    wav_dir = WAV_ROOT / tag
    build_wavs(input_dir, wav_dir, subdirs)
    return wav_dir, tag
