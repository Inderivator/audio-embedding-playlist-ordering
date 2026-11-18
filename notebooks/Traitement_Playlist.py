# %% [markdown]
# # Traitement Playlist
#
# Objectif : trier une playlist selon leur "vibe"/"mood",
# et non selon le BPM ou les harmoniques comme le ferait un DJ.
#
# Pipeline :
#   1. Conversion MP3/m4a -> WAV (ffmpeg)
#   2. Extraction d'un extrait de 30 s (refrain + montee) : pychorus + librosa
#   3. Embeddings audio avec un modele pre-entraine (CLAP)
#   4. Plus court chemin entre deux morceaux choisis (Dijkstra + epaississement)
#   5. Evaluation (par genre pour "Playlist_Test", par ordre manuel pour "Party House")
#
# Playlists gerees :
#   - "Playlist_Test" : 6 sous-dossiers par genre (City_Pop, House, Japanese_Pop,
#     Rock, Synthwave, Trance). On peut choisir un ou plusieurs sous-dossiers.
#   - "Party House"   : playlist a plat, triee manuellement (numeros dans les noms).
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


# %% Cellule 2 - Configuration de la playlist et de la selection
# Choix de la playlist et des sous-dossiers a traiter :
#   - PLAYLIST_NAME : nom du dossier de playlist (ex. "Playlist_Test").
#   - SUBDIRS       : sous-dossiers (genres) a inclure.
#                     () = tous les sous-dossiers disponibles.
#                     ex. ("House", "Trance") pour ne traiter que ces deux la.
#   Pour une playlist "a plat" type "Party House", mettre SUBDIRS = ().
PLAYLIST_NAME = "Playlist_Test"
SUBDIRS = ()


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


INPUT_DIR = find_project_dir(PLAYLIST_NAME)    # dossier de la playlist
RUN_TAG   = selection_tag(PLAYLIST_NAME, SUBDIRS)

# Un sous-dossier de sortie par selection -> pas de melange entre playlists/genres.
WAV_DIR   = Path("data/wav") / RUN_TAG         # WAV complets convertis
CLIPS_DIR = Path("data/clips_30s") / RUN_TAG   # extraits de 30 s

EMBED_DIR = Path("data/embeddings") / RUN_TAG
EMBED_30S_FILE  = EMBED_DIR / "embeddings_30s.npy"
NAMES_30S_FILE  = EMBED_DIR / "track_names_30s.npy"
EMBED_FULL_FILE = EMBED_DIR / "embeddings_full.npy"
NAMES_FULL_FILE = EMBED_DIR / "track_names_full.npy"

if INPUT_DIR is None:
    raise FileNotFoundError(
        f"Dossier de playlist '{PLAYLIST_NAME}' introuvable. Verifie son nom et "
        "son emplacement, ou lance le notebook depuis la racine du projet "
        f"(dossier courant actuel : {Path.cwd()})."
    )
print(f"Playlist   : {INPUT_DIR}")
print(f"Selection  : {SUBDIRS or 'tous les sous-dossiers'}")
print(f"Tag de run : {RUN_TAG}")

for _d in (WAV_DIR, CLIPS_DIR, EMBED_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# %% Cellule 3 - Utilitaires de nommage / selection de morceau
def reference_number(name):
    """Numero de reference present dans le nom du fichier (None si absent)."""
    m = re.search(r"\d+", name)
    return int(m.group()) if m else None


def parse_name(name):
    """Separe (genre, titre) depuis un identifiant 'genre__titre'.

    Renvoie (None, name) si aucun genre n'est encode (playlist a plat type
    'Party House').
    """
    if "__" in name:
        genre, titre = name.split("__", 1)
        return genre, titre
    return None, name


def find_track(query, names):
    """Retrouve l'indice d'un morceau a partir de :
       - son nom exact (ex. 'House__titre'),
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


# %% Cellule 6 - Definition : selection + conversion + extraction
AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".flac", ".aac"}


def track_id(genre, stem):
    """Identifiant unique d'un morceau (prefixe par le genre si present)."""
    return f"{genre}__{stem}" if genre else stem


def list_tracks(input_dir, subdirs=()):
    """Liste les morceaux a traiter sous forme (chemin_audio, genre|None).

    Deux organisations possibles :
      - playlist "a plat" : fichiers audio directement dans input_dir
        (genre = None), ex. "Party House" ;
      - playlist "par genre" : fichiers audio ranges dans des sous-dossiers
        (genre = nom du dossier), ex. "Playlist_Test".

    `subdirs` restreint la selection a certains sous-dossiers ; une valeur vide
    (ou None) prend tous les sous-dossiers disponibles.
    """
    direct = sorted(p for p in input_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
    if direct:
        return [(p, None) for p in direct]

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


def build_clips():
    tracks = list_tracks(INPUT_DIR, SUBDIRS)
    if not tracks:
        print(f"Aucun fichier audio trouve pour {INPUT_DIR} "
              f"(selection : {SUBDIRS or 'tous les sous-dossiers'}).")
        return

    genres = sorted({g for _, g in tracks if g})
    print(f"{len(tracks)} fichiers detectes"
          f"{' - genres : ' + ', '.join(genres) if genres else ''}.")

    for i, (src, genre) in enumerate(tracks, 1):
        tid = track_id(genre, src.stem)
        wav_path  = WAV_DIR / f"{tid}.wav"
        clip_path = CLIPS_DIR / f"{tid}_30s.wav"
        convert_to_wav(src, wav_path)
        extract_30s_with_chorus(wav_path, clip_path)
        print(f"[{i}/{len(tracks)}] {src.name} -> {tid} (OK)")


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
def compute_embeddings(source_dir, embed_file, names_file, force=False):
    """source_dir : WAV_DIR (morceaux entiers) ou CLIPS_DIR (extraits 30 s).

    Si `force=False` (defaut) et que les fichiers d'embeddings existent deja,
    on les RECHARGE depuis le disque au lieu de tout recalculer. Pratique : on
    peut relancer cette cellule sans repayer plusieurs minutes de calcul.

    Mets `force=True` pour forcer un recalcul (par ex. apres avoir change les
    WAV, ou change de modele).
    """
    if not force and embed_file.exists() and names_file.exists():
        embeddings = np.load(embed_file)
        names = list(np.load(names_file))
        print(f"Embeddings recharges depuis le disque : "
              f"{embeddings.shape} <- {embed_file}")
        return embeddings, names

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


# %% Cellule 11 - Execution : calcul des embeddings (les deux jeux)
# Calcule (ou recharge depuis le disque) les embeddings des deux sources.
# On garde les DEUX en memoire : le choix du jeu actif se fait dans la cellule
# suivante, sans avoir a recalculer quoi que ce soit.
#
# Pour forcer un recalcul apres avoir change des WAV, passer force=True.
FORCE_RECOMPUTE = False

embeddings_30s, names_30s = compute_embeddings(
    CLIPS_DIR, EMBED_30S_FILE, NAMES_30S_FILE, force=FORCE_RECOMPUTE
)
embeddings_full, names_full = compute_embeddings(
    WAV_DIR, EMBED_FULL_FILE, NAMES_FULL_FILE, force=FORCE_RECOMPUTE
)


# %% Cellule 12 - Selection du jeu d'embeddings actif
# Uniquement cette cellule a relancer pour comparer 30 s vs. morceaux entiers.
# Bascule la ligne ci-dessous entre :
#   embeddings, names = embeddings_30s, names_30s     # extraits 30 s
#   embeddings, names = embeddings_full, names_full   # morceaux entiers
embeddings, names = embeddings_full, names_full

print(f"Jeu actif : {embeddings.shape[0]} morceaux, "
      f"dim = {embeddings.shape[1]}")


# %% Cellule 13 - Plus court chemin A -> B dans le graphe de similarite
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


# %% Cellule 14 - Execution : choix debut/fin + affichage du chemin
# Les morceaux de "Playlist_Test" n'ont pas de numero : indiquer soit un nom
# exact (ex. "House__titre"), soit un fragment unique.
START = None   # ex. "City_Pop__titre" ou un fragment non ambigu
END   = None
MIN_INTERMEDIATE = 8   # nb minimum de morceaux entre A et B

if START is None or END is None:
    print("Renseigne START et END (morceaux disponibles ci-dessous).\n")
    for i, nm in enumerate(names):
        print(f"  {i:3d}. {nm}")
else:
    start_idx = find_track(START, names)
    end_idx   = find_track(END,   names)

    path = shortest_path(embeddings, start_idx, end_idx,
                         min_intermediate=MIN_INTERMEDIATE)

    print(f"Chemin {names[start_idx]}  ->  {names[end_idx]}")
    print(f"{len(path)} morceaux sur {len(names)} "
          f"({len(path) - 2} intermediaires)\n")
    for k, idx in enumerate(path, 1):
        print(f"{k:3d}. {names[idx]}")


# %% Cellule 15 - Evaluation
# Trois familles de metriques, pour trois questions differentes :
#
# A. QUALITE DE LA GEOMETRIE (comparaison inter-modeles, a embedding fixe)
#    - kNN "same genre" a k=1 et k=5 (k=10 ecarte : bruite avec 10 par genre)
#    - Lift "same artiste" INTRA-genre (teste la granularite au-dela du genre)
#    - Baselines : embeddings aleatoires (plancher absolu) et MFCC
#      (baseline non-neuronale, pour mesurer l'apport d'un modele pre-entraine)
#    - Matrice de confusion genre x genre (quelles paires se confondent)
#
# B. QUALITE DE L'ORDRE (sur le chemin produit en cellule 14)
#    - Cout moyen consecutif, saut max, nb de "gros sauts" (> P90 global)
#    - kNN preservation ±w : les voisins embedding restent-ils proches dans
#      l'ordre final ?
#    - Spearman : distance embedding vs distance de position (proche de 1 = bon)
#    - Comparaison a la distribution NULLE par permutations (meme embedding,
#      ordre aleatoire) -> z-score et percentile. C'est le juge honnete de
#      "l'algo fait mieux que le hasard", pas "l'ordre me plait".
#
# C. PLAYLIST A PLAT (Party House uniquement)
#    - Correlation similarite vs proximite de numero de reference.
#
# Rappel : (A) valide une tache GROSSIERE (classer des genres), (B) mesure la
# FLUIDITE de l'ordre. Ni l'une ni l'autre ne mesure "ce qui te plait" : le
# jugement final reste l'ecoute (ideealement avec ~20 paires annotees a la main).

from scipy.stats import spearmanr

sim = embeddings @ embeddings.T
n = len(names)
mask = ~np.eye(n, dtype=bool)

genres = np.array([parse_name(nm)[0] for nm in names])
has_genre = any(g is not None for g in genres)


# --- Helpers Section A : qualite de la geometrie ---

def genre_metrics(labels, sim, ks=(1, 5)):
    """(intra, inter, {k: acc_knn_same_genre}) pour une matrice de similarite."""
    m = ~np.eye(len(labels), dtype=bool)
    same = labels[:, None] == labels[None, :]
    intra = sim[m & same].mean()
    inter = sim[m & ~same].mean()
    knn = {}
    for k in ks:
        kk = min(k, len(labels) - 1)
        neigh = np.argsort(-sim, axis=1)[:, 1:kk + 1]
        knn[k] = (labels[neigh] == labels[:, None]).mean()
    return intra, inter, knn


def parse_artist(title):
    """Heuristique : 'Artiste - Titre' -> 'Artiste' (None si introuvable).

    Adapte les separateurs au format reel de tes noms de fichiers. Le lift
    n'est calculable que si cette fonction renvoie un artiste pour au moins
    une majorite de morceaux.
    """
    for sep in (" - ", " – ", " — "):
        if sep in title:
            return title.split(sep, 1)[0].strip()
    return None


def artist_lift_intra_genre(sim, names, k=5, verbose=True):
    """Lift "meme artiste" a l'interieur d'un meme genre.

    Mesure si le modele rapproche deux morceaux du meme artiste PLUS que le
    hasard d'un tirage uniforme parmi les morceaux du meme genre. Un lift
    proche de 1 => le modele ne capte que le genre. Un lift > 1 => il capte
    une "patte artistique" au-dela du genre.

    Renvoie {'lift', 'obs', 'baseline', 'n'} ou None si pas assez de paires.
    """
    parsed = [parse_name(nm) for nm in names]
    genres_arr = [g for g, _ in parsed]
    artists_arr = [parse_artist(t) for _, t in parsed]

    n_parsed = sum(1 for a in artists_arr if a is not None)
    if verbose:
        print(f"\nArtistes detectes : {n_parsed}/{len(names)}")
        if n_parsed < len(names) // 2:
            print("  (Heuristique de parsing probablement inadaptee : adapte "
                  "parse_artist au format de tes noms.)")

    baselines, observed = [], []
    for i in range(len(names)):
        if artists_arr[i] is None or genres_arr[i] is None:
            continue
        same_genre_idx = [
            j for j in range(len(names))
            if j != i
            and genres_arr[j] == genres_arr[i]
            and artists_arr[j] is not None
        ]
        if len(same_genre_idx) < 2:
            continue
        same_artist = np.array(
            [artists_arr[j] == artists_arr[i] for j in same_genre_idx]
        )
        if not same_artist.any():
            continue
        base = same_artist.mean()
        sims_to = sim[i, same_genre_idx]
        top_k_local = np.argsort(-sims_to)[:k]
        obs = same_artist[top_k_local].mean()
        baselines.append(base)
        observed.append(obs)

    if not baselines:
        if verbose:
            print("  (Pas assez de paires intra-genre same-artiste pour "
                  "calculer un lift.)")
        return None

    return {
        "lift": float(np.mean(observed) / (np.mean(baselines) + 1e-12)),
        "obs": float(np.mean(observed)),
        "baseline": float(np.mean(baselines)),
        "n": len(baselines),
    }


def mfcc_features(source_dir, names, sr=22050, n_mfcc=20):
    """Baseline non-neuronale : moyenne + ecart-type de 20 MFCC."""
    feats = []
    for nm in names:
        y, _ = librosa.load(str(source_dir / f"{nm}.wav"), sr=sr, mono=True)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        feats.append(np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)]))
    m = np.vstack(feats)
    m -= m.mean(axis=0, keepdims=True)
    m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-9
    return m


# --- Helpers Section B : qualite de l'ordre ---

def path_metrics(order, sim, p90_cost):
    """Metriques de fluidite sur un ordre (liste d'indices)."""
    order = np.asarray(order)
    costs = 1.0 - sim[order[:-1], order[1:]]
    return {
        "mean_cost": float(costs.mean()),
        "max_jump": float(costs.max()),
        "n_big_jumps": int(np.sum(costs > p90_cost)),
    }


def permutation_null(sim, order_size, p90_cost, n_perm=1000, seed=0):
    """Distribution NULLE : ordres aleatoires de meme taille, memes embeddings.

    Aucune relance du modele : on permute uniquement des indices. Le resultat
    sert a situer l'ordre observe par rapport au hasard (z-score, percentile).
    """
    rng = np.random.default_rng(seed)
    n = sim.shape[0]
    keys = ("mean_cost", "max_jump", "n_big_jumps")
    results = {k: np.empty(n_perm) for k in keys}
    for p in range(n_perm):
        if order_size == n:
            order = rng.permutation(n)
        else:
            order = rng.choice(n, size=order_size, replace=False)
        m = path_metrics(order, sim, p90_cost)
        for k in keys:
            results[k][p] = m[k]
    return results


def knn_preservation(order, sim, k=5, w=5):
    """Fraction des k plus proches voisins (embedding) retrouves dans ±w positions."""
    order = np.asarray(order)
    pos_of = {idx: p for p, idx in enumerate(order)}
    total, hits = 0, 0
    for p, idx in enumerate(order):
        neigh = np.argsort(-sim[idx])[1:k + 1]
        for nbr in neigh:
            if nbr in pos_of and abs(pos_of[nbr] - p) <= w:
                hits += 1
            total += 1
    return hits / total if total else 0.0


def spearman_order_correlation(order, sim):
    """Correlation (distance embedding vs distance de position).

    Proche de +1 => les morceaux proches dans l'ordre sont proches en
    embedding ; proche de 0 => aucun lien ; proche de -1 => l'ordre active
    eloigne les morceaux similaires (inversion).
    """
    order = np.asarray(order)
    nn = len(order)
    iu = np.triu_indices(nn, k=1)
    pos_i, pos_j = iu
    d_pos = (pos_j - pos_i).astype(float)
    sim_sub = sim[np.ix_(order, order)]
    d_emb = 1.0 - sim_sub[iu]
    rho, _ = spearmanr(d_pos, d_emb)
    return float(rho)


# ============================================================
# A. Qualite de la geometrie (comparaison inter-modeles)
# ============================================================
if has_genre:
    labels = np.array([g if g else "?" for g in genres])
    genres_sorted = sorted(set(labels))
    n_genres = len(genres_sorted)
    chance = 1.0 / n_genres

    print("\n=== A. Qualite de la geometrie (par genre) ===")
    print("Repartition par genre :")
    for g in genres_sorted:
        print(f"  {g:15s}: {(labels == g).sum()} morceaux")
    print(f"Baseline hasard (same-genre) : {chance:.3f}")

    # Baseline 1 : embeddings aleatoires (plancher absolu)
    rng = np.random.default_rng(0)
    rand_emb = rng.standard_normal(embeddings.shape)
    rand_emb /= np.linalg.norm(rand_emb, axis=1, keepdims=True) + 1e-9
    sim_rand = rand_emb @ rand_emb.T

    # Baseline 2 : MFCC (timbre grossier, sans apprentissage)
    sim_mfcc = None
    try:
        mfcc_emb = mfcc_features(WAV_DIR, names)
        sim_mfcc = mfcc_emb @ mfcc_emb.T
    except Exception as e:
        print(f"(MFCC indisponible : {e})")

    # Tableau comparatif : CLAP vs baselines
    print("\nComparaison des modeles (same-genre kNN | same-artiste lift) :")
    header = (f"  {'modele':<12s} {'k=1':>8s} {'k=5':>8s} "
              f"{'marge i-i':>10s} {'art-lift':>10s}")
    print(header)
    rows = [("CLAP", sim), ("random", sim_rand)]
    if sim_mfcc is not None:
        rows.append(("MFCC", sim_mfcc))
    for name_m, s in rows:
        intra, inter, knn = genre_metrics(labels, s)
        art = artist_lift_intra_genre(s, names, k=5, verbose=False)
        art_str = f"{art['lift']:.2f}" if art is not None else "n/a"
        print(f"  {name_m:<12s} {knn[1]:>8.3f} {knn[5]:>8.3f} "
              f"{intra - inter:>+10.3f} {art_str:>10s}")

    # Matrice de confusion (CLAP) : genre reel x genre du + proche voisin
    idx = {g: i for i, g in enumerate(genres_sorted)}
    cm = np.zeros((n_genres, n_genres), dtype=int)
    neigh1 = np.argsort(-sim, axis=1)[:, 1]
    for i, g in enumerate(labels):
        cm[idx[g], idx[labels[neigh1[i]]]] += 1

    print("\nMatrice de confusion (CLAP, voisin le plus proche) :")
    print("  lignes = genre reel, colonnes = genre du plus proche voisin")
    print("  " + " " * 15 + "".join(f"{g[:8]:>9s}" for g in genres_sorted))
    for i, g in enumerate(genres_sorted):
        row = "".join(f"{cm[i, j]:>9d}" for j in range(n_genres))
        print(f"  {g:15s}{row}")
else:
    print("\n=== A. Qualite de la geometrie ===")
    print("Ignoree : pas de genres detectes (playlist a plat).")


# ============================================================
# B. Qualite de l'ordre (chemin produit en cellule 14)
# ============================================================
print("\n=== B. Qualite de l'ordre (chemin de la cellule 14) ===")

_path = globals().get("path", None)

if _path is None:
    print("`path` non defini : renseigne START et END en cellule 14, "
          "puis relance cette cellule.")
else:
    K_FOR_KNN = 5
    W_FOR_KNN = 5
    p90_cost = float(np.quantile(1.0 - sim[mask], 0.9))

    obs = path_metrics(_path, sim, p90_cost)
    null = permutation_null(sim, len(_path), p90_cost, n_perm=1000, seed=0)

    def _fmt_lin(label, obs_v, null_v, higher_is_better):
        mu, sd = null_v.mean(), null_v.std() + 1e-12
        z = (obs_v - mu) / sd
        pct = float(np.mean(null_v < obs_v))  # fraction du nul en dessous
        if higher_is_better:
            pct = 1.0 - pct
        print(f"  {label:<28s} obs={obs_v:8.4f}  "
              f"null={mu:8.4f}±{sd:.4f}  z={z:+7.2f}  pct={pct:.3f}")

    print(f"Ordre evalue : {len(_path)} morceaux sur {n}")
    # Pour mean_cost et max_jump : plus petit = mieux.
    _fmt_lin("Cout moyen consecutif",  obs["mean_cost"],  null["mean_cost"],  False)
    _fmt_lin("Saut max",               obs["max_jump"],   null["max_jump"],   False)
    _fmt_lin("Nb sauts > P90 global",  obs["n_big_jumps"], null["n_big_jumps"], False)

    knn_pres = knn_preservation(_path, sim, k=K_FOR_KNN, w=W_FOR_KNN)
    null_knn = 2 * W_FOR_KNN / max(len(_path) - 1, 1)
    print(f"  {'kNN preservation (k=5,±5)':<28s} obs={knn_pres:8.4f}  "
          f"null~{null_knn:8.4f}  (fraction > null = bon signe)")

    rho = spearman_order_correlation(_path, sim)
    print(f"  {'Spearman embedding<->pos':<28s} rho={rho:+7.4f}  "
          f"(>0 = bon signe ; proche de 0 = aleatoire)")

    print("\nLecture :")
    print("  - z << 0 (mean/max) => l'algo fait mieux qu'un ordre aleatoire.")
    print("  - pct << 0.5 (mean/max) => l'ordre fait mieux que X% des hasards.")
    print("  - Ceci ne mesure PAS 'ce qui te plait' : c'est un garde-fou.")


# ============================================================
# C. Playlist a plat (Party House uniquement)
# ============================================================
if not has_genre:
    ref = np.array([reference_number(nm) or 0 for nm in names])
    if ref.any():
        dist = np.abs(ref[:, None] - ref[None, :])
        corr = np.corrcoef(sim[mask], -dist[mask])[0, 1]
        print(f"\n=== C. Playlist a plat ===")
        print(f"Correlation similarite vs. proximite reference : {corr:.3f}")
    else:
        print("\n=== C. Playlist a plat ===")
        print("Aucun genre ni numero de reference : evaluation indisponible.")
