# %% [markdown]
# # Data prep
#
# Extraction des cellules 2 a 6 de `Traitement_Playlist.py` : tout ce qui
# concerne la decouverte de la playlist et la conversion des fichiers audio
# en WAV. Aucune logique de modele ici.
#
# Import typique depuis un autre script :
#
#     from data_prep import ensure_wavs, parse_name, find_track
#
# %% Cellule 1 - Imports
import subprocess
from pathlib import Path


# %% Cellule 2 - Configuration globale
# Racine ou sont stockes les WAV convertis (sous un sous-dossier par selection).
WAV_ROOT = Path("data/wav")


# %% Cellule 3 - Localisation du projet
def find_project_dir(name):
    """Cherche un dossier 'name' en partant du CWD puis en remontant les parents."""
    candidates = [Path.cwd()]
    try:
        candidates.append(Path(__file__).resolve().parent)
    except NameError:
        pass  # pas de __file__ dans un vrai notebook / interpreteur
    bases = []
    for c in candidates:
        bases.extend([c, *c.parents])
    for base in bases:
        candidate = base / name
        if candidate.is_dir():
            return candidate
    return None


def selection_tag(playlist_name, subdirs):
    """Etiquette unique par selection, pour ne pas melanger les calculs."""
    if not subdirs:
        return f"{playlist_name}__all"
    return f"{playlist_name}__" + "-".join(sorted(subdirs))


# %% Cellule 4 - Utilitaires de nommage / selection de morceau
def parse_name(name):
    """Separe (genre, titre) depuis un identifiant 'genre__titre'."""
    genre, titre = name.split("__", 1)
    return genre, titre


def find_track(query, names):
    """Retrouve l'indice d'un morceau a partir de :
       - son nom exact (ex. 'House__titre'),
       - un fragment de nom (insensible a la casse)."""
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
            f"Ambigu pour {query!r}. Candidats : "
            f"{[names[i] for i in candidates[:10]]}"
        )
    raise ValueError(f"Aucun morceau ne correspond a {query!r}.")


# %% Cellule 5 - Conversion ffmpeg (mp3/m4a -> wav)
def convert_to_wav(input_path, output_path, sr=48000):
    """Convertit n'importe quel format audio en WAV mono 48 kHz via ffmpeg."""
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


# %% Cellule 6 - Definition : selection + conversion
AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".flac", ".aac"}


def track_id(genre, stem):
    """Identifiant unique d'un morceau, prefixe par le genre."""
    return f"{genre}__{stem}"


def list_tracks(input_dir, subdirs=()):
    """Liste les morceaux (chemin_audio, genre) ranges par sous-dossier.

    `subdirs` restreint la selection a certains sous-dossiers ; une valeur vide
    (ou None) prend tous les sous-dossiers disponibles.

    L'ordre de retour (sous-dossiers tries, puis fichiers tries par nom, donc
    lexicographique) ne sert QUE la reproductibilite : il fige la correspondance
    indice <-> fichier pour que noms, embeddings en cache et matrices de
    similarite restent alignes d'une execution a l'autre. Il n'a aucune
    signification semantique et ne cherche pas a reproduire un tri humain.
    """
    available = sorted(p.name for p in input_dir.iterdir() if p.is_dir())
    selected = set(subdirs) if subdirs else set(available)
    unknown = selected - set(available)
    if unknown:
        raise ValueError(
            f"Sous-dossier(s) introuvable(s) dans {input_dir} : "
            f"{sorted(unknown)}. Disponibles : {available}"
        )

    tracks = []
    for name in sorted(selected):
        files = sorted(p for p in (input_dir / name).iterdir()
                       if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
        tracks.extend((p, name) for p in files)
    return tracks


def build_wavs(input_dir, wav_dir, subdirs=()):
    """Convertit tous les morceaux selectionnes en WAV (idempotent).

    Comme `convert_to_wav` ne fait rien si la destination existe deja, relancer
    cette fonction est un no-op sur une selection deja convertie.
    """
    tracks = list_tracks(input_dir, subdirs)
    if not tracks:
        print(f"Aucun fichier audio trouve pour {input_dir} "
              f"(selection : {subdirs or 'tous les sous-dossiers'}).")
        return []

    wav_dir.mkdir(parents=True, exist_ok=True)
    genres = sorted({g for _, g in tracks})
    print(f"{len(tracks)} fichiers detectes - genres : {', '.join(genres)}.")

    out = []
    for i, (src, genre) in enumerate(tracks, 1):
        tid = track_id(genre, src.stem)
        dst = wav_dir / f"{tid}.wav"
        convert_to_wav(src, dst)
        out.append(dst)
        print(f"[{i}/{len(tracks)}] {src.name} -> {tid} (OK)")
    return out


# %% Cellule 7 - Fonction haut niveau utilisee par Benchmark_Modeles.py
def ensure_wavs(playlist_name, subdirs=()):
    """Garantit que les WAV existent pour la selection et renvoie (wav_dir, tag).

    - Retrouve le dossier de la playlist (recherche dans le CWD et ses parents).
    - Convertit tout ce qui n'est pas deja present (idempotent).
    - Renvoie le dossier WAV et le tag de run, a utiliser comme cle de cache
      par `model_zoo.get_embeddings`.
    """
    input_dir = find_project_dir(playlist_name)
    if input_dir is None:
        raise FileNotFoundError(
            f"Dossier de playlist '{playlist_name}' introuvable. Verifie son "
            "nom et son emplacement, ou lance le script depuis la racine du "
            f"projet (dossier courant actuel : {Path.cwd()})."
        )
    tag = selection_tag(playlist_name, subdirs)
    wav_dir = WAV_ROOT / tag
    build_wavs(input_dir, wav_dir, subdirs)
    return wav_dir, tag
