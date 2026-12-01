# %% [markdown]
# # Traitement Playlist
#
# Objectif : trier une playlist selon leur "vibe"/"mood",
# et non selon le BPM ou les harmoniques comme le ferait un DJ.
#
# Pipeline :
#   1. Conversion MP3/m4a -> WAV (ffmpeg)
#   2. Embeddings audio avec un modele pre-entraine (CLAP)
#   3. Plus court chemin entre deux morceaux choisis (Dijkstra + epaississement)
#   4. Evaluation (par genre pour "Playlist_Test")
#
# Playlist geree : "Playlist_Test", 6 sous-dossiers par genre
#   (City_Pop, House, Japanese_Pop, Rock, Synthwave, Trance). On peut choisir
#   un ou plusieurs sous-dossiers.
#
# Modele retenu pour un premier test : **CLAP** (laion/clap-htsat-unfused)
#   - Entree  : audio mono 48 kHz, fenetre max ~10 s par forward
#   - Sortie  : vecteur d'embedding de dimension 512 (selon version: 768)
#   - Avantage: capte bien le "mood"/timbre, integration simple via transformers
#   - Alternative a tester ensuite : MERT (24 kHz, oriente musique)

# %% Cellule 1 - Imports
import subprocess
from pathlib import Path

import numpy as np
import librosa
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import rankdata
from transformers import ClapModel, ClapProcessor


# %% Cellule 2 - Configuration de la playlist et de la selection
# Choix des sous-dossiers (genres) a traiter :
#   - SUBDIRS : () = tous les sous-dossiers, sinon ex. ("House", "Trance").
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

# Un sous-dossier de sortie par selection -> pas de melange entre selections.
WAV_DIR   = Path("data/wav") / RUN_TAG         # WAV complets convertis
EMBED_DIR = Path("data/embeddings") / RUN_TAG

EMBED_FILE = EMBED_DIR / "embeddings_full.npy"
NAMES_FILE = EMBED_DIR / "track_names_full.npy"

if INPUT_DIR is None:
    raise FileNotFoundError(
        f"Dossier de playlist '{PLAYLIST_NAME}' introuvable. Verifie son nom et "
        "son emplacement, ou lance le notebook depuis la racine du projet "
        f"(dossier courant actuel : {Path.cwd()})."
    )
print(f"Playlist   : {INPUT_DIR}")
print(f"Selection  : {SUBDIRS or 'tous les sous-dossiers'}")
print(f"Tag de run : {RUN_TAG}")

for _d in (WAV_DIR, EMBED_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# %% Cellule 3 - Utilitaires de nommage / selection de morceau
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


# %% Cellule 5 - Definition : selection + conversion
AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".flac", ".aac"}


def track_id(genre, stem):
    """Identifiant unique d'un morceau, prefixe par le genre."""
    return f"{genre}__{stem}"


def list_tracks(input_dir, subdirs=()):
    """Liste les morceaux (chemin_audio, genre) ranges par sous-dossier.

    `subdirs` restreint la selection a certains sous-dossiers ; une valeur vide
    (ou None) prend tous les sous-dossiers disponibles.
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


def build_wavs():
    tracks = list_tracks(INPUT_DIR, SUBDIRS)
    if not tracks:
        print(f"Aucun fichier audio trouve pour {INPUT_DIR} "
              f"(selection : {SUBDIRS or 'tous les sous-dossiers'}).")
        return

    genres = sorted({g for _, g in tracks})
    print(f"{len(tracks)} fichiers detectes - genres : {', '.join(genres)}.")

    for i, (src, genre) in enumerate(tracks, 1):
        tid = track_id(genre, src.stem)
        convert_to_wav(src, WAV_DIR / f"{tid}.wav")
        print(f"[{i}/{len(tracks)}] {src.name} -> {tid} (OK)")


# %% Cellule 6 - Execution : conversion des WAV
# Deja fait une fois -> laisser commente pour ne pas recalculer.
build_wavs()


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
        embs.append(_to_audio_vector(out).cpu().numpy()[0])
    return np.mean(embs, axis=0)


# %% Cellule 9 - Definition : calcul + sauvegarde des embeddings
def compute_embeddings(force=False):
    """Calcule (ou recharge) les embeddings des WAV complets.

    Si `force=False` (defaut) et que les fichiers existent deja, on les
    RECHARGE depuis le disque au lieu de tout recalculer. Pratique : on peut
    relancer cette cellule sans repayer plusieurs minutes de calcul.

    Mets `force=True` pour forcer un recalcul (apres avoir change les WAV ou
    change de modele).
    """
    if not force and EMBED_FILE.exists() and NAMES_FILE.exists():
        embeddings = np.load(EMBED_FILE)
        names = list(np.load(NAMES_FILE))
        print(f"Embeddings recharges depuis le disque : "
              f"{embeddings.shape} <- {EMBED_FILE}")
        return embeddings, names

    files = sorted(WAV_DIR.glob("*.wav"))
    names, vectors = [], []

    for i, f in enumerate(files, 1):
        vectors.append(embed_clap(f))
        names.append(f.stem)
        print(f"[{i}/{len(files)}] embedding {f.name}")

    embeddings = np.vstack(vectors)
    # Normalisation L2 -> la similarite cosinus = produit scalaire
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9

    np.save(EMBED_FILE, embeddings)
    np.save(NAMES_FILE, np.array(names))
    print(f"Embeddings sauvegardes : {embeddings.shape} -> {EMBED_FILE}")
    return embeddings, list(names)


# %% Cellule 10 - Execution : calcul des embeddings
# Pour forcer un recalcul apres avoir change des WAV, passer force=True.
FORCE_RECOMPUTE = False

embeddings, names = compute_embeddings(force=FORCE_RECOMPUTE)

print(f"Jeu actif : {embeddings.shape[0]} morceaux, "
      f"dim = {embeddings.shape[1]}")


# %% Cellule 11 - Plus court chemin A -> B dans le graphe de similarite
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

    # --- 1. Plus court chemin A -> B (simple par construction) ---
    csr = csr_matrix(cost)
    dist, pred = dijkstra(csr, indices=start_idx, return_predecessors=True)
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


# %% Cellule 12 - Execution : choix debut/fin + affichage du chemin
# Les morceaux n'ont pas de numero : indiquer soit un nom exact
# (ex. "House__titre"), soit un fragment unique.
START = "City_Pop__Bye-Bye Lover"   # ex. "City_Pop__titre" ou un fragment non ambigu
END   = "Trance__real fellas (Extended Mix)"
MIN_INTERMEDIATE = 58   # nb minimum de morceaux entre A et B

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


# %% Cellule 13 - Evaluation
# Deux familles de metriques, pour deux questions differentes.
# On ne garde que celles qui sont (a) interpretables, (b) honnetement
# referencees (valeur analytique connue OU null teste par permutation).
#
# A. QUALITE DE LA GEOMETRIE (comparaison inter-modeles, a embedding fixe)
#    - kNN "same genre" a k=1 et k=5 :
#        fraction des k plus proches voisins (embedding) qui partagent le
#        genre. 1.0 = parfait, ~1/N_genres = hasard.
#    - AUC-genre :
#        probabilite qu'une paire de meme genre soit plus similaire qu'une
#        paire de genres differents. 1.0 = parfait, 0.5 = hasard. Plus robuste
#        que la marge intra/inter (independante du nombre de genres et des
#        seuils).
#    - Matrice de confusion genre x genre : quelles paires de genres se
#        confondent (utile pour diagnostiquer les niveaux de difficulte).
#    (Pas de baseline aleatoire : sa valeur est analytique (kNN ~ 1/N, AUC 0.5).
#     Pas de baseline MFCC : le choix du modele pre-entraine est tranche.)
#
# B. QUALITE DE L'ORDRE (sur le chemin produit en cellule 12)
#    - Cout moyen consecutif : fluidite moyenne des transitions.
#    - kNN preservation +/-w : les k plus proches voisins (embedding) d'un
#        morceau restent-ils proches dans l'ordre final ?
#    - Comparaison NULLE par permutations : memes embeddings, ordres
#        aleatoires de meme taille -> z-score et percentile. C'est le juge
#        honnete de "l'algo fait mieux que le hasard".
#    (Spearman supprime : redondant avec le cout consecutif et kNN preservation.)

sim = embeddings @ embeddings.T
n = len(names)

labels = np.array([parse_name(nm)[0] for nm in names])
genres_sorted = sorted(set(labels))
n_genres = len(genres_sorted)
chance = 1.0 / n_genres


# --- Helpers Section A : qualite de la geometrie ---

def knn_same_genre(labels, sim, k=1):
    """Fraction des k plus proches voisins (embedding) qui partagent le genre.

    1.0 = classement parfait ; ~1 / N_genres = hasard.
    """
    kk = min(k, len(labels) - 1)
    neigh = np.argsort(-sim, axis=1)[:, 1:kk + 1]
    return float((labels[neigh] == labels[:, None]).mean())


def auc_same_genre(labels, sim):
    """AUC "meme genre" (Mann-Whitney sur les paires).

    Probabilite qu'une paire de meme genre soit jugee PLUS similaire qu'une
    paire de genres differents. 1.0 = classement parfait, 0.5 = hasard.
    Independante du nombre de genres et du seuil de voisinage, contrairement
    a la marge intra/inter et a kNN. Robuste.
    """
    iu = np.triu_indices(len(labels), k=1)
    same = (labels[:, None] == labels[None, :])[iu]
    sim_pairs = sim[iu]
    n_pos = int(same.sum())
    n_neg = int((~same).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Rang moyen (gestion correcte des ex aequo) -> AUC via U de Mann-Whitney.
    ranks = rankdata(sim_pairs)
    r_pos = float(ranks[same].sum())
    return (r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


# --- Helpers Section B : qualite de l'ordre ---

def mean_consecutive_cost(order, sim):
    """Cout moyen (1 - similarite) entre morceaux consecutifs de l'ordre."""
    order = np.asarray(order)
    return float((1.0 - sim[order[:-1], order[1:]]).mean())


def knn_preservation(order, sim, k=5, w=5):
    """Fraction des k plus proches voisins (embedding) retrouves dans +/-w positions."""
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


def permutation_null(sim, order_size, n_perm=1000, seed=0, k=5, w=5):
    """Distribution NULLE : ordres aleatoires de meme taille, memes embeddings.

    Aucune relance du modele : on permute uniquement des indices. Le resultat
    sert a situer l'ordre observe par rapport au hasard (z-score, percentile),
    pour le cout consecutif ET pour kNN preservation.
    """
    rng = np.random.default_rng(seed)
    n = sim.shape[0]
    keys = ("mean_cost", "knn_pres")
    results = {key: np.empty(n_perm) for key in keys}
    for p in range(n_perm):
        if order_size == n:
            order = rng.permutation(n)
        else:
            order = rng.choice(n, size=order_size, replace=False)
        results["mean_cost"][p] = mean_consecutive_cost(order, sim)
        results["knn_pres"][p] = knn_preservation(order, sim, k=k, w=w)
    return results


# ============================================================
# A. Qualite de la geometrie (comparaison inter-modeles)
# ============================================================
print("\n=== A. Qualite de la geometrie ===")
print("Repartition par genre :")
for g in genres_sorted:
    print(f"  {g:15s}: {(labels == g).sum()} morceaux")
print(f"Baseline hasard : AUC-genre = 0.5, kNN-genre (k=1) ~ {chance:.3f}")

print("\nkNN-genre (fraction des voisins de meme genre) :")
for _k in (1, 5):
    print(f"  k={_k} : {knn_same_genre(labels, sim, k=_k):.3f}")
print(f"\nAUC-genre : {auc_same_genre(labels, sim):.3f}")

# Matrice de confusion : genre reel x genre du + proche voisin
idx = {g: i for i, g in enumerate(genres_sorted)}
cm = np.zeros((n_genres, n_genres), dtype=int)
neigh1 = np.argsort(-sim, axis=1)[:, 1]
for i, g in enumerate(labels):
    cm[idx[g], idx[labels[neigh1[i]]]] += 1

print("\nMatrice de confusion (voisin le plus proche) :")
print("  lignes = genre reel, colonnes = genre du plus proche voisin")
print("  " + " " * 15 + "".join(f"{g[:8]:>9s}" for g in genres_sorted))
for i, g in enumerate(genres_sorted):
    row = "".join(f"{cm[i, j]:>9d}" for j in range(n_genres))
    print(f"  {g:15s}{row}")


# ============================================================
# B. Qualite de l'ordre (chemin produit en cellule 12)
# ============================================================
print("\n=== B. Qualite de l'ordre (chemin de la cellule 12) ===")

_path = globals().get("path", None)

if _path is None:
    print("`path` non defini : renseigne START et END en cellule 12, "
          "puis relance cette cellule.")
else:
    K_FOR_KNN = 5
    W_FOR_KNN = 5

    obs_mean_cost = mean_consecutive_cost(_path, sim)
    obs_knn = knn_preservation(_path, sim, k=K_FOR_KNN, w=W_FOR_KNN)
    null = permutation_null(sim, len(_path), n_perm=1000, seed=0,
                            k=K_FOR_KNN, w=W_FOR_KNN)

    def _fmt_lin(label, obs_v, null_v, higher_is_better):
        mu, sd = null_v.mean(), null_v.std() + 1e-12
        z = (obs_v - mu) / sd
        pct = float(np.mean(null_v < obs_v))  # fraction du nul en dessous
        if higher_is_better:
            pct = 1.0 - pct
        print(f"  {label:<28s} obs={obs_v:8.4f}  "
              f"null={mu:8.4f}±{sd:.4f}  z={z:+7.2f}  pct={pct:.3f}")

    print(f"Ordre evalue : {len(_path)} morceaux sur {n}")
    # Cout moyen : plus petit = mieux (l'algo doit battre un ordre aleatoire).
    _fmt_lin("Cout moyen consecutif", obs_mean_cost, null["mean_cost"], False)
    # kNN preservation : plus grand = mieux.
    _fmt_lin(f"kNN preservation (k={K_FOR_KNN},±{W_FOR_KNN})",
             obs_knn, null["knn_pres"], True)

    print("\nLecture :")
    print("  - cout moyen : z << 0 et pct << 0.5 => l'algo fait mieux qu'un")
    print("    ordre aleatoire (transitions plus fluides).")
    print("  - kNN preservation : z >> 0 et pct >> 0.5 => l'ordre respecte")
    print("    mieux les voisinages embedding que le hasard.")
    print("  - Ceci ne mesure PAS 'ce qui te plait' : c'est un garde-fou.")


# %% Cellule 14 - Enquete 1-NN + visualisation des relations
# Repond aux questions :
#   - "voir le 1-NN de chaque morceau"    -> print_1nn()
#   - "quels sont les 2 City_Pop confondus avec Rock ?" -> print_misclassified_1nn()
#   - "comment le modele place-t-il les morceaux de meme artiste ?"
#     -> plot_relations(draw_same_artist=True) + heatmap triee par genre
#
# Dependances :
#   pip install plotly                 # obligatoire pour cette cellule
#   pip install umap-learn             # optionnel (fallback PCA sinon)
#
# Alternative "tout-en-un" (tableau + carte + recherche de similarite) :
#   pip install renumics-spotlight
#   cf. snippet en bas de cellule.
#
# NB : reimplementation locale de parse_name, pour la rendre
# independante de la cellule 3.

import re
from pathlib import Path

import numpy as np

try:
    import plotly.graph_objects as go
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "Plotly est requis pour cette cellule. Installe-le avec :\n"
        "  pip install plotly"
    ) from e


def parse_name_local(name):
    """Identique a parse_name (cellule 3), copie locale pour cellule independante."""
    genre, titre = name.split("__", 1)
    return genre, titre


def extract_artist(name):
    """Heuristique : devine l'artiste dans 'genre__Artiste - Titre'.

    Retourne None si le nom ne contient pas de separateur ' - '/'- '/'- '.

    ADAPTE cette fonction si ta convention de nommage differe (ex. prefixe
    numerique '01 Artiste - Titre', ou 'Artiste_Titre' sans separateur).
    """
    _, titre = parse_name_local(name)
    titre = titre.replace("_", " ").strip()
    # Enleve un eventuel prefixe de numero ('02 ', '(03) ', '04. ', ...)
    titre = re.sub(r"^[\(\[]?\d+[\)\]]?[\s.\-–—]+", "", titre)
    for sep in (" - ", " – ", " — "):
        if sep in titre:
            artist = titre.split(sep, 1)[0].strip()
            return artist or None
    return None


# ------------------------------------------------------------
# 1) Tableau imprimable : 1-NN (ou top-k) de chaque morceau
# ------------------------------------------------------------
def print_1nn(names, sim, top_k=3):
    """Imprime pour chaque morceau son top-k voisins (genre + artiste).

    Marqueurs :
      '=' meme genre      '!' genre different
      'A' meme artiste    ' ' artiste different (ou non devine)
    """
    labels = np.array([parse_name_local(nm)[0] for nm in names])
    artists = np.array([extract_artist(nm) or "" for nm in names])
    order = np.argsort(-sim, axis=1)  # colonne 0 = self (sim=1)

    print(f"{'#':>3}  {'morceau':45s} -> top-{top_k}")
    print("-" * 120)
    for i, nm in enumerate(names):
        parts = []
        for j in order[i, 1:top_k + 1]:
            same_g = "=" if labels[i] == labels[j] else "!"
            same_a = "A" if artists[j] and artists[i] == artists[j] else " "
            parts.append(f"{names[j]} (sim={sim[i, j]:.3f} {same_g}{same_a})")
        print(f"{i:3d}  {nm:45s} -> " + " | ".join(parts))
    print("\nLegende : = meme genre, ! genre different ; A = meme artiste.")


# ------------------------------------------------------------
# 2) Focus : morceaux dont le 1-NN change de genre
# ------------------------------------------------------------
def print_misclassified_1nn(names, sim):
    """Affiche UNIQUEMENT les morceaux dont le 1-NN est d'un autre genre.

    C'est l'inverse exact des cases hors-diagonale de la matrice de confusion.
    """
    labels = np.array([parse_name_local(nm)[0] for nm in names])
    order = np.argsort(-sim, axis=1)

    print("=== Morceaux dont le 1-NN change de genre ===")
    flagged = 0
    for i, nm in enumerate(names):
        j = order[i, 1]
        if labels[i] != labels[j]:
            flagged += 1
            artists = extract_artist(nm), extract_artist(names[j])
            same_a = " (MEME ARTISTE)" if artists[0] and artists[0] == artists[1] else ""
            print(f"  {nm}\n"
                  f"      -> {names[j]}  (sim={sim[i, j]:.3f}, "
                  f"{labels[i]} -> {labels[j]}{same_a})")
    if not flagged:
        print("  Aucun : tous les 1-NN sont du meme genre.")


# ------------------------------------------------------------
# 3) Reduction 2D (UMAP si dispo, sinon PCA)
# ------------------------------------------------------------
def reduce_2d(embeddings, method="umap", seed=0):
    """Projette en 2D. method='umap' (fallback PCA si umap-learn absent)."""
    n = len(embeddings)
    if method == "umap":
        try:
            from umap import UMAP
            return UMAP(
                n_components=2,
                n_neighbors=min(15, max(2, n - 1)),
                min_dist=0.25,
                metric="cosine",
                random_state=seed,
            ).fit_transform(embeddings)
        except ImportError:
            print("[info] umap-learn absent -> fallback PCA. "
                  "pip install umap-learn pour une carte plus lisible.")
    from sklearn.decomposition import PCA
    return PCA(n_components=2, random_state=seed).fit_transform(embeddings)


# ------------------------------------------------------------
# 4) Carte interactive Plotly : points + aretes (1-NN, meme artiste)
# ------------------------------------------------------------
def plot_relations(names, embeddings, sim,
                   draw_1nn=True, draw_same_artist=False,
                   method="umap", save_path=None, show=True):
    """Carte 2D interactive (HTML-exportable) des relations entre morceaux.

    - Un point par morceau, couleur = genre, hover = genre + artiste.
    - Aretes grises  : 1-NN de chaque morceau (optionnel).
    - Aretes rouges  : paires "meme artiste" (optionnel).
    """
    labels = np.array([parse_name_local(nm)[0] for nm in names])
    artists = np.array([extract_artist(nm) or "" for nm in names])
    xy = reduce_2d(embeddings, method=method)

    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
               "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
               "#bcbd22", "#17becf"]
    genres_sorted = sorted(set(labels))
    color_of = {g: palette[k % len(palette)] for k, g in enumerate(genres_sorted)}

    fig = go.Figure()

    def _add_edges(pairs, color, width, name):
        xs, ys = [], []
        for i, j in pairs:
            xs += [xy[i, 0], xy[j, 0], None]
            ys += [xy[i, 1], xy[j, 1], None]
        if xs:
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines",
                line=dict(color=color, width=width),
                hoverinfo="skip", showlegend=True, name=name))

    # Aretes 1-NN
    if draw_1nn:
        nn1 = np.argsort(-sim, axis=1)[:, 1]
        _add_edges([(i, int(nn1[i])) for i in range(len(names))],
                   "rgba(120,120,120,0.35)", 1, "1-NN")

    # Aretes meme artiste (chaines consecutives dans l'ordre alphabetique)
    if draw_same_artist:
        by_artist = {}
        for i, a in enumerate(artists):
            if a:
                by_artist.setdefault(a, []).append(i)
        pairs = []
        for idxs in by_artist.values():
            pairs.extend(zip(idxs[:-1], idxs[1:]))
        _add_edges(pairs, "rgba(214,39,40,0.55)", 2, "meme artiste")

    # Points
    for g in genres_sorted:
        mask = labels == g
        idxs = np.where(mask)[0]
        hover = [
            f"<b>{names[i]}</b><br>"
            f"genre : {labels[i]}<br>"
            f"artiste : {artists[i] or '?'}"
            for i in idxs
        ]
        fig.add_trace(go.Scatter(
            x=xy[mask, 0], y=xy[mask, 1],
            mode="markers",
            marker=dict(size=11, color=color_of[g],
                        line=dict(width=1, color="white")),
            name=g, text=hover,
            hovertemplate="%{text}<extra></extra>"))

    fig.update_layout(
        title=f"Relations entre morceaux ({method.upper()} 2D)",
        template="plotly_white",
        legend_title_text="Genre / relations",
        width=1050, height=800,
        xaxis=dict(visible=False), yaxis=dict(visible=False),
    )

    if save_path:
        outp = Path(save_path)
        outp.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(outp))
        print(f"Figure sauvegardee : {outp}")
    if show:
        fig.show()
    return fig


# ------------------------------------------------------------
# 5) Heatmap de similarite triee par genre (blocs = clusters)
# ------------------------------------------------------------
def plot_similarity_heatmap(names, sim, sort_by="genre", show=True):
    """Heatmap de similarite cosinus ; si sort_by='genre', blocs par genre."""
    labels = np.array([parse_name_local(nm)[0] for nm in names])
    perm = (np.argsort(labels, kind="stable")
            if sort_by == "genre" else np.arange(len(names)))
    S = sim[np.ix_(perm, perm)]
    names_sorted = [names[i] for i in perm]

    fig = go.Figure(go.Heatmap(
        z=S, x=names_sorted, y=names_sorted,
        colorscale="Viridis",
        zmin=float(np.min(S)), zmax=float(np.max(S)),
        hovertemplate="%{x} <-> %{y}<br>sim = %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(
        title=f"Similarite cosinus (triee par {sort_by})",
        template="plotly_white",
        width=1000, height=950,
        xaxis=dict(tickangle=-90, tickfont=dict(size=8)),
        yaxis=dict(autorange="reversed", tickfont=dict(size=8)),
    )
    if show:
        fig.show()
    return fig


# ------------------------------------------------------------
# 6) Execution
# ------------------------------------------------------------
# On utilise l'etat produit par les cellules precedentes (names, embeddings, sim).
try:
    sim
except NameError:
    sim = embeddings @ embeddings.T

print_1nn(names, sim, top_k=3)
print()
print_misclassified_1nn(names, sim)

# Carte des relations.
# Mets draw_same_artist=True si tes noms de fichiers contiennent 'Artiste - Titre'
# (sinon la fonction extract_artist renvoie None partout et les aretes
#  "meme artiste" seront vides).
plot_relations(
    names, embeddings, sim,
    draw_1nn=True,
    draw_same_artist=False,     # <-- passe a True si artistes extractibles
    method="umap",
    save_path="data/figures/relations_1nn.html",
)

# Heatmap de similarite triee par genre (equivalent visuel de la matrice
# de confusion, mais avec le detail de CHAQUE paire).
plot_similarity_heatmap(names, sim, sort_by="genre")

# ============================================================
# BONUS - Solution "tout-en-un" : renumics-spotlight
# ============================================================
# Ouvrir une vraie interface (tableau filtrable + carte UMAP + recherche
# de similarite) sans code d'affichage custom :
#
#   pip install renumics-spotlight
#
#   import pandas as pd
#   from renumics import spotlight
#   df = pd.DataFrame({
#       "name": names,
#       "genre": labels,                 # depuis cellule 13
#       "artist": [extract_artist(n) or "" for n in names],
#       "embedding": list(embeddings),
#   })
#   spotlight.show(df)   # <-- ouvre un onglet navigateur
#
# Sur cette interface, tu peux :
#   - filtrer par genre / artiste,
#   - cliquer sur un morceau pour voir ses plus proches voisins directement,
#   - verifier visuellement si les morceaux d'un meme artiste se regroupent.
#
# Autre alternative "tout-en-un" si TensorBoard est deja installe :
#   sauvegarder embeddings.tsv + metadata.tsv, puis
#   `tensorboard --logdir=logs` -> onglet "Projector".
