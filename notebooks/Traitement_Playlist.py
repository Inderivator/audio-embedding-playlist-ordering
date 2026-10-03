# %% [markdown]
# # Traitement Playlist
#
# Objectif : trier une playlist de 382 sons selon leur "vibe"/"mood",
# et non selon le BPM ou les harmoniques comme le ferait un DJ.
#
# Pipeline :
#   1. Conversion MP3/m4a -> WAV (ffmpeg)
#   2. Extraction d'un extrait de 30 s (refrain + montee) : pychorus + librosa
#   3. Embeddings audio avec un modele pre-entraine (CLAP)
#   4. Tri de la playlist par similarite (plus proche voisin glouton)
#   5. Evaluation vs. l'ordre manuel de reference (numeros dans les noms)
#
# Modele retenu pour un premier test : **CLAP** (laion/clap-htsat-unfused)
#   - Entree  : audio mono 48 kHz, fenetre max ~10 s par forward
#   - Sortie  : vecteur d'embedding de dimension 512 (selon version: 768)
#   - Avantage: capte bien le "mood"/timbre, integration simple via transformers
#   - Alternative a tester ensuite : MERT (24 kHz, oriente musique)

# %% Cellule 1 - Imports
import re
import subprocess
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf
import torch
from pychorus import find_chorus
from transformers import ClapModel, ClapProcessor


# %% Cellule 2 - Configuration des dossiers
# Le dossier "Party House" peut se trouver a la racine du projet alors que le
# notebook est execute depuis notebooks/. On cherche donc le dossier en
# remontant depuis le dossier courant (et le dossier du notebook si dispo).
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

INPUT_DIR  = find_project_dir("Party House")   # playlist d'origine (mp3/m4a/...)
WAV_DIR    = Path("data/wav")                  # WAV complets convertis
CLIPS_DIR  = Path("data/clips_30s")            # extraits de 30 s
EMBED_FILE = Path("data/embeddings.npy")
NAMES_FILE = Path("data/track_names.npy")

if INPUT_DIR is None:
    raise FileNotFoundError(
        "Dossier 'Party House' introuvable. Verifie son nom et son emplacement, "
        "ou lance le notebook depuis la racine du projet (dossier courant actuel : "
        f"{Path.cwd()})."
    )
print(f"Dossier d'entree : {INPUT_DIR}")

for _d in (WAV_DIR, CLIPS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# %% Cellule 3 - Conversion ffmpeg (mp3/m4a -> wav)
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


# %% Cellule 4 - Extraction de 30 s (refrain + montee)
def extract_30s_with_chorus(input_path, output_path, window=30.0, pre_chorus=12.0):
    """Extrait 30 s en demarrant ~12 s avant le refrain (montee incluse).

    Si aucun refrain n'est detecte, on prend le milieu du morceau.
    """
    if output_path.exists():
        return output_path

    y, sr = librosa.load(str(input_path), sr=None, mono=True)
    duration = len(y) / sr

    try:
        chorus_start = find_chorus(str(input_path), duration)
    except Exception:
        chorus_start = None

    if chorus_start is not None:
        start = max(0.0, chorus_start - pre_chorus)
    else:
        start = max(0.0, (duration - window) / 2.0)

    # Recadrage pour ne pas depasser la fin du morceau
    if start + window > duration:
        start = max(0.0, duration - window)

    s0 = int(start * sr)
    s1 = int((start + window) * sr)
    clip = y[s0:s1]

    sf.write(str(output_path), clip, sr)
    return output_path


# %% Cellule 5 - Definition : conversion + extraction sur toute la playlist
def build_clips():
    audio_files = sorted(
        p for p in INPUT_DIR.iterdir()
        if p.suffix.lower() in {".mp3", ".m4a", ".wav", ".flac", ".aac"}
    )
    if not audio_files:
        print(f"Aucun fichier audio trouve dans {INPUT_DIR} "
              "(verifie que les fichiers sont directement dans ce dossier, "
              "sans sous-dossier).")
        return
    print(f"{len(audio_files)} fichiers detectes.")
    for i, src in enumerate(audio_files, 1):
        wav_path  = WAV_DIR / (src.stem + ".wav")
        clip_path = CLIPS_DIR / (src.stem + "_30s.wav")
        convert_to_wav(src, wav_path)
        extract_30s_with_chorus(wav_path, clip_path)
        print(f"[{i}/{len(audio_files)}] {src.name} -> OK")


# %% Cellule 6 - Execution : construction des extraits
build_clips()


# %% Cellule 7 - Chargement du modele CLAP
MODEL_ID = "laion/clap-htsat-unfused"
device = "cuda" if torch.cuda.is_available() else "cpu"

processor = ClapProcessor.from_pretrained(MODEL_ID)
model = ClapModel.from_pretrained(MODEL_ID).to(device).eval()

print(f"Modele charge sur {device}.")


# %% Cellule 8 - Embeddings CLAP (fenetres glissantes + moyenne)
CLAP_SR = 48000
CLAP_CHUNK = 10.0  # CLAP traite ~10 s d'audio par forward

def _to_audio_vector(out):
    """Extrait un tenseur (batch, dim) de la sortie de get_audio_features.

    Selon la version de transformers, la sortie est soit directement un
    tenseur, soit un objet BaseModelOutputWithPooling dont le vecteur utile
    est le champ pooler_output.
    """
    if torch.is_tensor(out):
        return out
    if getattr(out, "pooler_output", None) is not None:
        return out.pooler_output
    raise TypeError(
        "Sortie inattendue de get_audio_features : "
        f"{type(out)} (aucun pooler_output exploitable)."
    )

def embed_clap(path):
    y, _ = librosa.load(str(path), sr=CLAP_SR, mono=True)
    chunk_len = int(CLAP_CHUNK * CLAP_SR)

    if len(y) <= chunk_len:
        chunks = [y]
    else:
        hop = chunk_len // 2
        chunks = [y[i:i + chunk_len]
                  for i in range(0, len(y) - chunk_len + 1, hop)]

    embs = []
    for c in chunks:
        inputs = processor(audio=c, sampling_rate=CLAP_SR,
                           return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.get_audio_features(**inputs)
        emb = _to_audio_vector(out)
        embs.append(emb.cpu().numpy()[0])
    return np.mean(embs, axis=0)


# %% Cellule 9 - Definition : calcul + sauvegarde des embeddings
def compute_embeddings():
    clip_files = sorted(CLIPS_DIR.glob("*_30s.wav"))
    names, vectors = [], []

    for i, clip in enumerate(clip_files, 1):
        vectors.append(embed_clap(clip))
        names.append(clip.stem.replace("_30s", ""))
        print(f"[{i}/{len(clip_files)}] embedding {clip.name}")

    embeddings = np.vstack(vectors)
    # Normalisation L2 -> la similarite cosinus = produit scalaire
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9

    np.save(EMBED_FILE, embeddings)
    np.save(NAMES_FILE, np.array(names))
    print(f"Embeddings sauvegardes : {embeddings.shape}")
    return embeddings, list(names)


# %% Cellule 10 - Execution : calcul des embeddings
embeddings, names = compute_embeddings()


# %% Cellule 11 - Tri de la playlist (plus proche voisin glouton)
def greedy_playlist_order(embeddings, start_idx=0):
    """Chemin ou chaque morceau suit le plus similaire non encore pris."""
    n = len(embeddings)
    visited = np.zeros(n, dtype=bool)
    order = [start_idx]
    visited[start_idx] = True

    sim = embeddings @ embeddings.T  # embeddings deja normalises
    current = start_idx
    for _ in range(n - 1):
        sims = sim[current].copy()
        sims[visited] = -np.inf
        nxt = int(np.argmax(sims))
        order.append(nxt)
        visited[nxt] = True
        current = nxt
    return order


# %% Cellule 12 - Execution : affichage de l'ordre propose
order = greedy_playlist_order(embeddings)
print("Ordre propose :")
for rank, idx in enumerate(order, 1):
    print(f"{rank:3d}. {names[idx]}")


# %% Cellule 13 - Evaluation vs. l'ordre manuel de reference
# Les morceaux sont numerotes dans leur nom (numero proche => sonorite proche).
def reference_number(name):
    m = re.search(r"\d+", name)
    return int(m.group()) if m else None


ref = np.array([reference_number(n) or 0 for n in names])
sim = embeddings @ embeddings.T
dist = np.abs(ref[:, None] - ref[None, :])
mask = ~np.eye(len(ref), dtype=bool)

# Correlation entre similarite audio et proximite du numero de reference
corr = np.corrcoef(sim[mask], -dist[mask])[0, 1]
print(f"Correlation similarite CLAP vs. proximite reference : {corr:.3f}")
