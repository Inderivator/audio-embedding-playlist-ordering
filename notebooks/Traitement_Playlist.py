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
#   4. Plus court chemin entre deux morceaux choisis (Dijkstra + epaississement)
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
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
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

# Embeddings : deux jeux distincts pour pouvoir comparer plus tard.
EMBED_30S_FILE  = Path("data/embeddings_30s.npy")
NAMES_30S_FILE  = Path("data/track_names_30s.npy")
EMBED_FULL_FILE = Path("data/embeddings_full.npy")
NAMES_FULL_FILE = Path("data/track_names_full.npy")

if INPUT_DIR is None:
    raise FileNotFoundError(
        "Dossier 'Party House' introuvable. Verifie son nom et son emplacement, "
        "ou lance le notebook depuis la racine du projet (dossier courant actuel : "
        f"{Path.cwd()})."
    )
print(f"Dossier d'entree : {INPUT_DIR}")

for _d in (WAV_DIR, CLIPS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# %% Cellule 3 - Utilitaires de selection de morceau
def reference_number(name):
    """Numero de reference present dans le nom du fichier (None si absent)."""
    m = re.search(r"\d+", name)
    return int(m.group()) if m else None


def find_track(query, names):
    """Retrouve l'indice d'un morceau a partir de :
       - son nom exact,
       - son numero de reference (ex. 42),
       - un fragment de nom (insensible a la casse)."""
    q = str(query).strip()

    exact = [i for i, n in enumerate(names) if n == q]
    if len(exact) == 1:
        return exact[0]

    if q.isdigit():
        hits = [i for i, n in enumerate(names) if reference_number(n) == int(q)]
        if len(hits) == 1:
            return hits[0]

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


# %% Cellule 4 - Conversion ffmpeg (mp3/m4a -> wav)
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


# %% Cellule 5 - Extraction de 30 s (refrain + montee)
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


# %% Cellule 6 - Definition : conversion + extraction sur toute la playlist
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


# %% Cellule 7 - Execution : construction des extraits
# Deja fait une fois -> laisser commente pour ne pas recalculer.
# build_clips()


# %% Cellule 8 - Chargement du modele CLAP
MODEL_ID = "laion/clap-htsat-unfused"
device = "cuda" if torch.cuda.is_available() else "cpu"

processor = ClapProcessor.from_pretrained(MODEL_ID)
model = ClapModel.from_pretrained(MODEL_ID).to(device).eval()

print(f"Modele charge sur {device}.")


# %% Cellule 9 - Embeddings CLAP (fenetres glissantes + moyenne)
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
        # Fenetres de 10 s SANS chevauchement : ~2x plus rapide sur CPU
        # pour un impact negligeable sur la moyenne des embeddings.
        chunks = [y[i:i + chunk_len]
                  for i in range(0, len(y) - chunk_len + 1, chunk_len)]

    embs = []
    for c in chunks:
        inputs = processor(audio=c, sampling_rate=CLAP_SR,
                           return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.get_audio_features(**inputs)
        emb = _to_audio_vector(out)
        embs.append(emb.cpu().numpy()[0])
    return np.mean(embs, axis=0)


# %% Cellule 10 - Definition : calcul + sauvegarde des embeddings
def compute_embeddings(source_dir, embed_file, names_file):
    """source_dir : WAV_DIR (morceaux entiers) ou CLIPS_DIR (extraits 30 s)."""
    files = sorted(source_dir.glob("*.wav"))
    names, vectors = [], []

    for i, f in enumerate(files, 1):
        vectors.append(embed_clap(f))
        names.append(f.stem.replace("_30s", ""))
        print(f"[{i}/{len(files)}] embedding {f.name}")

    embeddings = np.vstack(vectors)
    # Normalisation L2 -> la similarite cosinus = produit scalaire
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9

    np.save(embed_file, embeddings)
    np.save(names_file, np.array(names))
    print(f"Embeddings sauvegardes : {embeddings.shape} -> {embed_file}")
    return embeddings, list(names)


# %% Cellule 11 - Execution : calcul des embeddings
# --- Version extraits 30 s ---
embeddings_30s, names_30s = compute_embeddings(
    CLIPS_DIR, EMBED_30S_FILE, NAMES_30S_FILE
)

# --- Version morceaux entiers ---
embeddings_full, names_full = compute_embeddings(
    WAV_DIR, EMBED_FULL_FILE, NAMES_FULL_FILE
)

# Jeu actif utilise par la suite (basculer ici pour comparer) :
embeddings, names = embeddings_full, names_full


# %% Cellule 12 - Plus court chemin A -> B dans le graphe de similarite
def shortest_path(embeddings, start_idx, end_idx, min_intermediate=5):
    """Plus court chemin A -> B comportant AU MOINS `min_intermediate`
    morceaux intermediaires, SANS jamais repasser par un meme morceau.

    Strategie :
      1. Dijkstra classique pour obtenir le plus court chemin A -> B.
         Sur un graphe a poids positifs, ce chemin est forcement simple
         (aucun morceau repete).
      2. Si ce chemin comporte deja assez d'intermediaires, on s'arrete.
      3. Sinon, on "epaissit" le chemin par insertions successives : a chaque
         etape on insere le morceau encore inutilise dont l'insertion coute le
         moins cher (cost(u, w) + cost(w, v) - cost(u, v)), a la meilleure
         position. C'est l'heuristique de "plus proche insertion".
      4. On repete jusqu'a atteindre `min_intermediate` intermediaires, ou
         jusqu'a ce qu'aucune insertion utile ne soit possible.

    Contrairement a la version precedente (graphe d'etats (morceau, sauts)),
    ce chemin ne peut PAS revisiter un morceau : l'unicite est garantie. En
    contrepartie, l'optimalite globale du chemin n'est pas garantie (c'est une
    heuristique). `min_intermediate = 0` redonne exactement le plus court
    chemin A -> B.
    """
    if min_intermediate < 0:
        raise ValueError("min_intermediate doit etre >= 0")

    sim = embeddings @ embeddings.T
    cost = (1.0 - sim).astype(np.float64)
    np.fill_diagonal(cost, 0.0)
    n = cost.shape[0]

    # --- 1. Plus court chemin A -> B (simple par construction) ---
    csr = csr_matrix(cost)
    dist, pred = dijkstra(csr, indices=start_idx,
                          return_predecessors=True)
    if not np.isfinite(dist[end_idx]):
        raise ValueError("Aucun chemin trouve.")

    path, cur = [], end_idx
    while cur != -9999:  # -9999 = "pas de predecesseur" (convention scipy)
        path.append(cur)
        cur = pred[cur]
    path.reverse()
    if path[0] != start_idx:
        raise ValueError("Reconstruction du chemin impossible.")

    # --- 2/3. Epaississement par insertions gloutonnes ---
    used = set(path)
    while len(path) - 2 < min_intermediate:
        best_delta, best_pos, best_node = np.inf, -1, -1
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            deltas = cost[u] + cost[:, v] - cost[u, v]
            # On interdit d'inserer un morceau deja present dans le chemin.
            deltas[list(used)] = np.inf
            w = int(np.argmin(deltas))
            if deltas[w] < best_delta:
                best_delta, best_pos, best_node = deltas[w], i + 1, w
        if best_node < 0:
            print(f"Impossible d'atteindre {min_intermediate} intermediaires "
                  "distincts avec ce graphe ; chemin retourne incomplet.")
            break
        path.insert(best_pos, best_node)
        used.add(best_node)

    return path


# %% Cellule 13 - Execution : choix debut/fin + affichage du chemin
START = "1"    # numero de reference, nom exact ou fragment
END   = "382"
MIN_INTERMEDIATE = 8   # nb minimum de morceaux entre A et B

start_idx = find_track(START, names)
end_idx   = find_track(END,   names)

path = shortest_path(embeddings, start_idx, end_idx,
                     min_intermediate=MIN_INTERMEDIATE)

print(f"Chemin {names[start_idx]}  ->  {names[end_idx]}")
print(f"{len(path)} morceaux sur {len(names)} "
      f"({len(path) - 2} intermediaires)\n")
for k, idx in enumerate(path, 1):
    print(f"{k:3d}. {names[idx]}")


# %% Cellule 14 - Evaluation vs. l'ordre manuel de reference
# Les morceaux sont numerotes dans le nom (numero proche => sonorite proche).
ref = np.array([reference_number(n) or 0 for n in names])
sim = embeddings @ embeddings.T
dist = np.abs(ref[:, None] - ref[None, :])
mask = ~np.eye(len(ref), dtype=bool)

# Correlation entre similarite audio et proximite du numero de reference
corr = np.corrcoef(sim[mask], -dist[mask])[0, 1]
print(f"Correlation similarite CLAP vs. proximite reference : {corr:.3f}")
