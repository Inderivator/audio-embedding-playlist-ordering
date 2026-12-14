# %% [markdown]
# # Benchmark metrics
#
# Metriques et visualisations **sans dependance aux modeles**.
#
#   - Cellule A : qualite de la geometrie (kNN-genre, AUC-genre, matrice de
#     confusion) - cf. cellule 13-A de `Traitement_Playlist.py`.
#   - Cellule B : heatmap cosinus + radial plot top-k (cellule 14).
#   - Cellule C : sweep de layer (metriques par couche a partir d'embeddings
#     multi-layers produits par `model_zoo.get_embeddings_all_layers`).
#   - Cellule D : blanchiment PCA / ZCA avec recalcul des memes metriques
#     (genre OU sequentiel) pour diagnostiquer l'anisotropie des embeddings.
#   - Cellule E : variantes "chunks" (Axis 1) - similarite fine-grained
#     (MaxSim, top-k mean sur la matrice inter-chunks) a partir des chunks
#     par morceau fournis par `model_zoo.get_embeddings_with_chunks`.
#
# **Deux types de playlists supportes, sans configuration :**
#
#   1. Etiquetee : noms au format `genre__titre` (ex. `Playlist_Test` ou le
#      genre est le nom du sous-dossier). Metriques genre (kNN-genre,
#      AUC-genre, matrice de confusion) ; heatmap triee par (genre, titre).
#
#   2. Non etiquetee : pas de `__`, ou un seul genre (ex. `Party house` avec
#      ses morceaux numerotes a plat). Les metriques "genre" n'ont pas de
#      sens -> on bascule sur des metriques **sequentielle**s s'appuyant sur
#      le premier entier du nom (hypothese "numeros proches = sonorites
#      proches") ; heatmap triee par ordre numerique naturel.
#
# Le choix est automatique via `has_genre_labels(names)` : True s'il existe
# au moins DEUX genres non vides distincts, False sinon.
#
# Utilise `find_track` de `data_prep`. `data_prep.parse_name` reste strict
# pour les playlists etiquetees ; ce module ne l'appelle plus (il dispose de
# `split_name`, tolerant a l'absence de separateur).

# %% Cellule 1 - Imports
import re
import numpy as np
from scipy.stats import rankdata, spearmanr
from IPython.display import display

from data_prep import find_track


# %% Cellule 2 - Parsing tolerant + tri naturel
def split_name(name):
    """Separe (genre, titre) avec tolerance a l'absence de separateur.

    - `'genre__titre'` -> `('genre', 'titre')`
    - `'titre'`        -> `('', 'titre')`     # Party house : pas de genre

    Convention identique a `data_prep.parse_name` quand `__` est present,
    mais ne leve jamais d'exception si `__` est absent.
    """
    genre, sep, titre = str(name).partition("__")
    if not sep:
        return "", str(name)
    return genre, titre


def _genre_labels(names):
    """Vecteur des genres par morceau ('', si non etiquete)."""
    return np.array([split_name(nm)[0] for nm in names])


def has_genre_labels(names):
    """True si AU MOINS 2 genres non vides distincts existent.

    - Playlist etiquetee (Playlist_Test)          : True.
    - Playlist a plat (Party house)               : False.
    - Playlist mono-genre (un seul `genre` partout): False (metriques
      genre triviales, on prefere les metriques sequentielles).
    """
    labels = [g for g in (split_name(nm)[0] for nm in names) if g]
    return len(set(labels)) >= 2


def natural_key(name):
    """Cle de tri "naturelle" : premier entier du titre, sinon alpha.

    Le titre est la partie apres le dernier `__` s'il existe, sinon le nom
    complet. Ainsi :
        'track 10'        -> (0, 10, 'track 10')
        'track 2'         -> (0,  2, 'track 2')   # se place AVANT 'track 10'
        'Party house__7'  -> (0,  7, 'Party house__7')
        'sans numero'     -> (1,  0, 'sans numero')  # tri alpha apres les num
    """
    _, titre = split_name(name)
    target = titre if titre else str(name)
    m = re.search(r"\d+", target)
    if m is None:
        return (1, 0, str(name))
    return (0, int(m.group()), str(name))


def sorted_index(names, by="auto"):
    """Ordonne les indices 0..n-1 pour affichage coherent.

    - `by='auto'`  : `(genre, titre)` si >= 2 genres, sinon numerique naturel.
    - `by='genre'` : `(genre, natural_key(titre))`.
    - `by='name'`  : `natural_key(nom)` (toute playlist sans genre, et
      metriques sequentielles).

    Retourne un `np.ndarray` d'entiers utilisable directement dans
    `sim[np.ix_(perm, perm)]`.
    """
    names = [str(n) for n in names]
    if by == "auto":
        by = "genre" if has_genre_labels(names) else "name"
    if by == "genre":
        keys = []
        for nm in names:
            g, t = split_name(nm)
            keys.append((g, natural_key(t if t else nm)))
    else:
        keys = [natural_key(nm) for nm in names]
    return np.array(sorted(range(len(names)), key=lambda i: keys[i]),
                    dtype=int)


# %% Cellule 3 - Metriques genre + secours sequentiel
def knn_same_genre(labels, sim, k=1):
    """Fraction des k plus proches voisins (embedding) qui partagent le genre."""
    labels = np.asarray(labels)
    if len(labels) < 2:
        return float("nan")
    kk = min(k, len(labels) - 1)
    neigh = np.argsort(-sim, axis=1)[:, 1:kk + 1]
    return float((labels[neigh] == labels[:, None]).mean())


def auc_same_genre(labels, sim):
    """AUC "meme genre" (Mann-Whitney). 1.0 = parfait, 0.5 = hasard."""
    labels = np.asarray(labels)
    if len(labels) < 2:
        return float("nan")
    iu = np.triu_indices(len(labels), k=1)
    same = (labels[:, None] == labels[None, :])[iu]
    sim_pairs = sim[iu]
    n_pos = int(same.sum())
    n_neg = int((~same).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(sim_pairs)
    r_pos = float(ranks[same].sum())
    return (r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def confusion_matrix(labels, sim):
    """Matrice genre reel x genre du + proche voisin."""
    labels = np.asarray(labels)
    genres = sorted(set(labels))
    idx = {g: i for i, g in enumerate(genres)}
    cm = np.zeros((len(genres), len(genres)), dtype=int)
    neigh1 = np.argsort(-sim, axis=1)[:, 1]
    for i, g in enumerate(labels):
        cm[idx[g], idx[labels[neigh1[i]]]] += 1
    return genres, cm


def sequential_report(names, sim, w=5, verbose=True):
    """Metriques valables SANS labels de genre (Party house).

    Hypothese : l'ordre "correct" est donne par le premier entier du nom
    (numerotation manuelle de la playlist). On mesure si la similarite
    cosinus decroit avec l'ecart d'indice dans cet ordre.

    Retourne un dict avec :
      - seq_corr   : Spearman entre sim[i,j] et -|i-j| (1.0 = parfait)
      - seq_knn@1  : fraction de morceaux dont le + proche voisin est
                     a |i-j| <= w dans l'ordre naturel
      - seq_knn@5  : idem sur les 5 plus proches voisins
      - seq_decay  : {|i-j|: sim moyenne} pour |i-j| in {1,2,3,5,10}
    """
    names = [str(n) for n in names]
    n = len(names)
    perm = sorted_index(names, by="name")
    sim_ord = np.asarray(sim)[np.ix_(perm, perm)]

    corr = float("nan")
    knn1 = float("nan")
    knn5 = float("nan")
    decay = {}

    if n >= 3:
        iu = np.triu_indices(n, k=1)
        d = np.abs(iu[0] - iu[1]).astype(np.float64)
        s = sim_ord[iu].astype(np.float64)
        try:
            corr = float(spearmanr(s, -d).correlation)
        except Exception:
            corr = float("nan")
        for delta in (1, 2, 3, 5, 10):
            if delta >= n:
                continue
            mask = d == delta
            if mask.any():
                decay[int(delta)] = float(s[mask].mean())

        neigh1 = np.argsort(-sim_ord, axis=1)[:, 1]
        knn1 = float((np.abs(neigh1 - np.arange(n)) <= w).mean())
        kk = min(5, n - 1)
        neigh5 = np.argsort(-sim_ord, axis=1)[:, 1:kk + 1]
        knn5 = float((np.abs(neigh5 - np.arange(n)[:, None]) <= w).mean())

    if verbose:
        print(f"  seq_corr (Spearman sim vs -|i-j|)    : {corr:.3f}")
        print(f"  seq_kNN@1 (voisin a <= {w} pres)     : {knn1:.3f}")
        print(f"  seq_kNN@5 (5 voisins a <= {w} pres)  : {knn5:.3f}")
        if decay:
            pretty = ", ".join(f"|i-j|={dd}: {vv:.3f}"
                               for dd, vv in decay.items())
            print(f"  sim moyenne par ecart ({pretty})")

    return {"seq_corr": corr, "seq_knn@1": knn1, "seq_knn@5": knn5,
            "seq_decay": decay}


def compute_sim(embeddings):
    """Similarite cosinus = produit scalaire (embeddings deja normalisees)."""
    return embeddings @ embeddings.T


def center_l2(embeddings):
    """x -> (x - mean(x)) / ||x - mean(x)||, ligne par ligne.

    Protection contre les vecteurs centres nuls (cas degenere) : le denominateur
    est force a 1 pour ces lignes plutot que de produire des NaN.
    Utilitaire partage : utilise par `sweep_layers_report` et par les cellules
    du point d'entree (`Benchmark_Modeles.py`) pour comparer brut vs centre.
    """
    x = np.asarray(embeddings, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (x / norms).astype(np.float32)


# %% Cellule 4 - Rapport qualite de geometrie (genre OU sequentiel)
def geometry_report(model_name, names, sim):
    """Imprime le rapport et renvoie un dict de metriques.

    Mode automatique :
      - Playlist etiquetee (>= 2 genres) :
          {knn@1, knn@5, auc}
      - Playlist sans genre (Party house) :
          {seq_corr, seq_knn@1, seq_knn@5, seq_decay}

    Les cles exposees refletent le mode choisi : le code appelant doit
    detecter le mode (ex. `'seq_corr' in summary[...]`).
    """
    names = [str(n) for n in names]

    # --- Mode sans genre : metriques sequentielles ---
    if not has_genre_labels(names):
        print(f"\n=== {model_name} : playlist SANS genres etiquetes ===")
        print("Convention 'genre__titre' absente (ou un seul genre) :")
        print("kNN-genre / AUC-genre / matrice de confusion non definies.")
        print("Metriques sequentielles (numeros proches = sonorites proches) :")
        return sequential_report(names, sim, verbose=True)

    # --- Mode etiquete (Playlist_Test) : metriques genre ---
    labels = _genre_labels(names)
    genres = sorted(set(labels))
    chance = 1.0 / len(genres)

    print(f"\n=== {model_name} : qualite de la geometrie ===")
    print("Repartition par genre :")
    for g in genres:
        print(f"  {g:15s}: {(labels == g).sum()} morceaux")
    print(f"Baseline hasard : AUC = 0.5, kNN@1 ~ {chance:.3f}")

    k1 = knn_same_genre(labels, sim, 1)
    k5 = knn_same_genre(labels, sim, 5)
    auc = auc_same_genre(labels, sim)
    print(f"  kNN@1 : {k1:.3f}   kNN@5 : {k5:.3f}   AUC : {auc:.3f}")

    gs, cm = confusion_matrix(labels, sim)
    print("Matrice de confusion (lignes = reel, cols = + proche voisin) :")
    print("  " + " " * 15 + "".join(f"{g[:8]:>9s}" for g in gs))
    for i, g in enumerate(gs):
        row = "".join(f"{cm[i, j]:>9d}" for j in range(len(gs)))
        print(f"  {g:15s}{row}")

    return {"knn@1": k1, "knn@5": k5, "auc": auc}


# %% Cellule 4-B - Blanchiment PCA / ZCA + metriques associees
# Ces utilitaires ne dependent d'aucun modele et s'appliquent aux embeddings
# deja en memoire. Ils servent a diagnostiquer l'anisotropie (cas typique :
# Party house ou la cosine est quasi-plate). Les deux blanchiments renvoient
# des lignes L2-normalisees pour rester compatibles avec `compute_sim`.
def _l2_normalize_rows(x, dtype=np.float32):
    """Normalisation L2 ligne par ligne, robuste aux lignes nulles."""
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (x / norms).astype(dtype)


def whiten_pca(embeddings, n_components=None, eps=1e-8):
    """PCA whitening (+ renormalisation L2).

    - Centrage, SVD, projection sur les `n_components` premieres directions.
    - Chaque composante est divisee par l'ecart-type (racine de la variance
      de la composante) => variance unitaire.
    - `n_components=None` : `min(n_samples - 1, n_features, 128)`.
      Un plafond est impose car blanchir toutes les dimensions amplifie le
      bruit d'estimation quand `n_samples` est petit (Party house : 382).
    - `eps` protege les variances nulles.
    """
    x = np.asarray(embeddings, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    n, d = x.shape
    if n < 2 or d < 1:
        return _l2_normalize_rows(x)

    u, s, vt = np.linalg.svd(x, full_matrices=False)
    if n_components is None:
        n_components = min(n - 1, d, 128)
    k = int(max(1, min(n_components, vt.shape[0], d)))

    z = x @ vt[:k].T                              # (n, k)
    var = (s[:k] ** 2) / float(max(1, n - 1))     # eigenvalues de la cov
    z = z / np.sqrt(np.maximum(var, eps))         # variance unitaire
    return _l2_normalize_rows(z)


def whiten_zca(embeddings, eps=1e-8):
    """ZCA whitening (+ renormalisation L2).

    Blanchiment dans l'espace original : `x_centred @ V diag(1/sqrt(lambda))
    V^T`, ou `lambda`/`V` sont les valeurs/vecteurs propres de la covariance.
    `lambda` est plancher a `eps` : les directions quasi-nulles (cas `n < d`,
    typique Party house : 382 x 512) ne sont pas amplifiees a l'infini.
    """
    x = np.asarray(embeddings, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    n, d = x.shape
    if n < 2 or d < 1:
        return _l2_normalize_rows(x)

    cov = (x.T @ x) / float(max(1, n - 1))
    eigval, eigvec = np.linalg.eigh(cov)          # eigval croissants
    eigval = np.maximum(eigval, eps)
    # W = V diag(1/sqrt(lambda)) V^T  (V orthonormee -> W symetrique)
    w = (eigvec / np.sqrt(eigval)) @ eigvec.T
    z = x @ w
    return _l2_normalize_rows(z)


def sequential_auc(names, sim, w=5):
    """AUC "paires proches vs paires eloignees" sur l'ordre numerique.

    Positif  = `|i-j| <= w` dans l'ordre naturel (`sorted_index(by='name')`).
    Negatif  = tout le reste. AUC 1.0 = les voisins numeriques sont bien plus
    similaires que le hasard, 0.5 = non informatif.
    """
    names = [str(n) for n in names]
    n = len(names)
    if n < 3:
        return float("nan")
    perm = sorted_index(names, by="name")
    sim_ord = np.asarray(sim)[np.ix_(perm, perm)]
    iu = np.triu_indices(n, k=1)
    d = np.abs(iu[0] - iu[1])
    pos = d <= w
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    s = sim_ord[iu]
    ranks = rankdata(s)
    r_pos = float(ranks[pos].sum())
    return (r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _fmt_metric(x, width=10, prec=3):
    """Format aligne, `--` pour NaN / non-numerique."""
    try:
        xv = float(x)
    except (TypeError, ValueError):
        return f"{'--':>{width}s}"
    if xv != xv:  # NaN
        return f"{'--':>{width}s}"
    return f"{xv:>{width}.{prec}f}"


def whitening_report(model_name, embeddings, names,
                     n_components=None, w=5, verbose=True):
    """Compare 4 variantes des MEMES embeddings et recalcule les metriques.

    Variantes :
      - "raw"      : embeddings tels quels (supposes deja L2-normalises)
      - "centered" : `center_l2` (retrait moyenne + renorm L2)
      - "pca"      : `whiten_pca` (+L2)
      - "zca"      : `whiten_zca` (+L2)

    Metriques (mode auto par playlist) :
      - etiquetee     : {knn@1, knn@5, auc}
      - non etiquetee : {seq_corr, seq_knn@1, seq_knn@5, seq_auc}

    Retourne `{variant: {metric: value}}`.
    """
    names = [str(n) for n in names]
    use_genre = has_genre_labels(names)
    labels = _genre_labels(names) if use_genre else None

    variants = {
        "raw": np.asarray(embeddings, dtype=np.float32),
        "centered": center_l2(embeddings),
        "pca": whiten_pca(embeddings, n_components=n_components),
        "zca": whiten_zca(embeddings),
    }

    out = {}
    for tag, emb in variants.items():
        sim = compute_sim(emb)
        if use_genre:
            out[tag] = {
                "knn@1": knn_same_genre(labels, sim, 1),
                "knn@5": knn_same_genre(labels, sim, 5),
                "auc": auc_same_genre(labels, sim),
            }
        else:
            rep = sequential_report(names, sim, w=w, verbose=False)
            out[tag] = {
                "seq_corr": rep["seq_corr"],
                "seq_knn@1": rep["seq_knn@1"],
                "seq_knn@5": rep["seq_knn@5"],
                "seq_auc": sequential_auc(names, sim, w=w),
            }

    if verbose:
        mode = "genre" if use_genre else "sequentiel"
        print(f"\n=== Whitening - {model_name} ({mode}, w={w}) ===")
        keys = list(next(iter(out.values())).keys())

        print(f"{'variant':>10s} " + " ".join(f"{k:>10s}" for k in keys))
        for tag in ("raw", "centered", "pca", "zca"):
            row = " ".join(_fmt_metric(out[tag][k]) for k in keys)
            print(f"{tag:>10s} {row}")

        print("\nDelta vs raw :")
        print(f"{'variant':>10s} "
              + " ".join(f"{'d_' + k:>10s}" for k in keys))
        for tag in ("centered", "pca", "zca"):
            row = []
            for k in keys:
                try:
                    d = float(out[tag][k]) - float(out["raw"][k])
                except (TypeError, ValueError):
                    d = float("nan")
                row.append(_fmt_metric(d))
            print(f"{tag:>10s} " + " ".join(row))

        if not use_genre:
            print(f"\nNote : seq_auc = AUC 'paires |i-j| <= {w}' "
                  "vs le reste (1.0 = parfait, 0.5 = hasard).")

    return out


# %% Cellule 4-C - Variantes "chunks" (Axis 1 : fine-grained similarity)
# Remplace la moyenne des 10-s par des agregations sur la matrice de
# similarite INTER-CHUNKS S (m x n). Sert a tester si les chunks portent de
# l'information que la moyenne ecrase (et si le centrage per-track aide).
#
# Chaque variante correspond a une agregation differente :
#   - chunks_meank           : moyenne des k paires de chunks les plus
#                              similaires, k = ceil(r * m * n). Recompense
#                              les paires qui partagent des segments tres
#                              proches meme si la moyenne globale est plate.
#   - chunks_maxsim          : MaxSim ColBERT-style : pour chaque chunk de A,
#                              max de sim avec les chunks de B, moyenne sur
#                              A ; symetrise par moyenne avec B->A.
#   - chunks_centered_*      : variante centree. Pour chaque morceau, on
#                              retire a chaque chunk la moyenne des chunks
#                              du morceau (a_i <- a_i - mean(chunks_A)),
#                              SANS renormaliser (renormer amplifierait le
#                              bruit des chunks proches du centre, cf. Axis 1).
#   - chunks_nointro_maxsim  : MaxSim apres avoir jete les 2 premiers chunks
#                              (intros generiques -> biais de similarite).
#
# Le parametre `r` (fraction top-k) est configurable via `CHUNK_TOPK_R`
# dans Benchmark_Modeles.py (defaut 0.1).
#
# Toutes ces variantes consomment des chunks fournis par
# `model_zoo.get_embeddings_with_chunks` (L2-normalises par ligne).

CHUNK_VARIANTS = (
    "chunks_meank",
    "chunks_centered_meank",
    "chunks_maxsim",
    "chunks_centered_maxsim",
    "chunks_nointro_maxsim",
)


def _chunks_normalize(chunks):
    """L2-normalise chaque ligne d'un (m, d) array. No-op si deja norme."""
    if chunks is None:
        return chunks
    arr = np.asarray(chunks, dtype=np.float32)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def _center_chunks(chunks):
    """Centrage per-track : a_i <- a_i - mean(chunks_A), sans renormaliser.

    Applique apres L2-normalisation par chunk (les chunks fournis par le
    cache sont deja unitaires). Le resultat n'est PAS renormalise : les
    chunks proches du centre du morceau deviennent de petits vecteurs et
    seraient amplifies si on forcait leur norme a 1 (cf. Axis 1).
    """
    arr = np.asarray(chunks, dtype=np.float32)
    if arr.size == 0 or arr.shape[0] == 0:
        return arr
    mean = arr.mean(axis=0, keepdims=True)
    return arr - mean


def _chunks_drop_intro(chunks, n_skip=2):
    """Jette les `n_skip` premiers chunks (intros generiques).

    Conserve toute la liste si le morceau a <= n_skip chunks (au moins 1
    chunk survit dans tous les cas).
    """
    arr = np.asarray(chunks, dtype=np.float32)
    if arr.shape[0] <= n_skip:
        return arr
    return arr[n_skip:]


def _chunks_prepare(chunks, centered=False, skip_intro=0):
    """Prepare un morceau pour une variante chunks.

    Ordre :
      1. skip_intro       : jetter les N premiers chunks (intros), si N>0.
      2. normalize        : L2-normaliser chaque chunk (cosine ready).
      3. centered         : centrage per-track (a_i <- a_i - mean), SANS
                            renormaliser.

    Le centrage s'applique sur des chunks DEJA normalises (semantique :
    retirer la composante commune du morceau sans amplifier le bruit).
    """
    arr = np.asarray(chunks, dtype=np.float32)
    if skip_intro:
        arr = _chunks_drop_intro(arr, n_skip=skip_intro)
    arr = _chunks_normalize(arr)
    if centered:
        arr = _center_chunks(arr)
    return arr


def _chunk_sim_meank(A, B, r=0.1):
    """Top-k mean de la matrice inter-chunks S (m x n).

    k = max(1, ceil(r * m * n)). k = m * n donne la moyenne brute de S.
    """
    if A.shape[0] == 0 or B.shape[0] == 0:
        return float("nan")
    S = A @ B.T
    flat = S.ravel()
    total = flat.size
    k = max(1, int(np.ceil(r * total)))
    if k >= total:
        return float(flat.mean())
    top = np.partition(flat, -k)[-k:]
    return float(top.mean())


def _chunk_sim_maxsim(A, B):
    """MaxSim symetrique (ColBERT-style) sur la matrice inter-chunks S.

    a2b = moyenne sur les chunks de A du max de sim avec B.
    b2a = moyenne sur les chunks de B du max de sim avec A.
    Symetrisation = moyenne (a2b + b2a) / 2.
    """
    if A.shape[0] == 0 or B.shape[0] == 0:
        return float("nan")
    S = A @ B.T
    a2b = float(S.max(axis=1).mean())
    b2a = float(S.max(axis=0).mean())
    return 0.5 * (a2b + b2a)


def _chunks_pair_sim_matrix(chunks_list, kind, r=0.1):
    """Calcule une matrice de similarite (n, n) a partir de chunks par track.

    `chunks_list` : list[np.ndarray], chaque element (m_i, dim).
    `kind`        : une des `CHUNK_VARIANTS`.
    `r`           : fraction top-k pour `*meank` (defaut 0.1).

    La diagonale est forcee a 1.0 (convention cosine self-sim), ce qui
    garantit que `i` n'est jamais son propre plus proche voisin dans les
    tris en aval (kNN, local scaling, diffusion, ...).
    """
    kind_l = str(kind).lower()
    if kind_l not in CHUNK_VARIANTS:
        raise ValueError(
            f"variante chunks inconnue : {kind!r}. "
            f"Attendu : une des {CHUNK_VARIANTS}.")

    n = len(chunks_list)
    centered = "centered" in kind_l
    use_maxsim = "maxsim" in kind_l
    use_meank = "meank" in kind_l
    skip_intro = 2 if kind_l.startswith("chunks_nointro") else 0

    prepared = [
        _chunks_prepare(c, centered=centered, skip_intro=skip_intro)
        for c in chunks_list
    ]

    sim = np.eye(n, dtype=np.float32)
    for i in range(n):
        Ai = prepared[i]
        if Ai.shape[0] == 0:
            continue
        for j in range(i + 1, n):
            Aj = prepared[j]
            if Aj.shape[0] == 0:
                continue
            if use_meank:
                s = _chunk_sim_meank(Ai, Aj, r=r)
            elif use_maxsim:
                s = _chunk_sim_maxsim(Ai, Aj)
            else:
                s = float("nan")
            sim[i, j] = s
            sim[j, i] = s
    return sim


def get_sim_variant(embeddings, variant="raw", n_components=None,
                    chunks=None, chunks_topk_r=0.1):
    """Matrice de similarite pour une variante de representation.

    Dispatcher utilise par les cellules 7 et 7-B du point d'entree
    (`Benchmark_Modeles.py`) pour basculer l'exploration visuelle et le
    top des paires sur une autre representation des MEMES embeddings (ou
    sur les chunks par morceau, cf. Axis 1).

    Variantes "embeddings" (ignorent `chunks`) :
      - "raw"      : embeddings tels quels (supposes deja L2-normalises)
      - "centered" : `center_l2` (retrait moyenne + renorm L2)
      - "pca"      : `whiten_pca` (+L2), `n_components` transmis
      - "zca"      : `whiten_zca` (+L2)

    Variantes "chunks" (necessitent `chunks=` non-None) :
      - "chunks_meank"           : top-k mean de S, k = ceil(r * m * n)
      - "chunks_centered_meank"  : idem + centrage per-track
      - "chunks_maxsim"          : MaxSim symetrique
      - "chunks_centered_maxsim" : MaxSim + centrage per-track
      - "chunks_nointro_maxsim"  : MaxSim en jetant les 2 premiers chunks

    `chunks` : list[np.ndarray], chaque element (m_i, dim) L2-normalise
        (sortie de `model_zoo.get_embeddings_with_chunks`). Ignore pour les
        variantes "embeddings".
    `chunks_topk_r` : fraction top-k pour les variantes `*meank`.
    """
    v = str(variant).lower()
    if v in ("raw", "centered", "pca", "zca"):
        if v == "raw":
            emb = embeddings
        elif v == "centered":
            emb = center_l2(embeddings)
        elif v == "pca":
            emb = whiten_pca(embeddings, n_components=n_components)
        else:
            emb = whiten_zca(embeddings)
        return compute_sim(emb)

    if v in CHUNK_VARIANTS:
        if chunks is None:
            raise ValueError(
                f"variante {variant!r} requiert `chunks=` (liste par "
                "morceau d'arrays (m_i, dim) L2-normalises ; cf. "
                "`model_zoo.get_embeddings_with_chunks`).")
        return _chunks_pair_sim_matrix(chunks, v, r=chunks_topk_r)

    raise ValueError(
        f"variante inconnue {variant!r} "
        f"(attendu : 'raw', 'centered', 'pca', 'zca', ou une des "
        f"{CHUNK_VARIANTS})")


# %% Cellule 5 - Heatmap globale (tri auto : genre OU ordre numerique)
def _build_heatmap_figure(names, sim, title=None):
    """Construit la heatmap et retourne le `go.Figure` (sans l'afficher)."""
    import plotly.graph_objects as go

    names = [str(n) for n in names]
    perm = sorted_index(names, by="auto")
    S = sim[np.ix_(perm, perm)]
    names_sorted = [names[i] for i in perm]

    if title is None:
        if has_genre_labels(names):
            title = "Similarite cosinus (triee par genre et titre)"
        else:
            title = "Similarite cosinus (triee par ordre numerique)"

    fig = go.Figure(go.Heatmap(
        z=S, x=names_sorted, y=names_sorted, colorscale="Viridis",
        zmin=float(S.min()), zmax=float(S.max()),
        hovertemplate="%{x} <-> %{y}<br>sim = %{z:.3f}<extra></extra>"))
    fig.update_layout(
        title=title,
        template="plotly_white", width=1000, height=950,
        xaxis=dict(tickangle=-90, tickfont=dict(size=8)),
        yaxis=dict(visible=False, autorange="reversed", tickfont=dict(size=8)))
    return fig


def plot_heatmap(names, sim, title=None):
    # `display(fig)` (et non `fig.show()`) : respecte un contexte
    # `with output:` / `widgets.Output`, indispensable pour les widgets.
    display(_build_heatmap_figure(names, sim, title=title))


# %% Cellule 6 - Radial plot des k plus proches voisins
def _build_radial(names, sim, query, k=15, model_label=None):
    import plotly.graph_objects as go

    names = [str(n) for n in names]
    i = find_track(query, names)
    labels = _genre_labels(names)
    order = np.array(
        [j for j in np.argsort(-sim[i]) if j != i][:k], dtype=int)

    angles = np.pi / 2 - np.linspace(0, 2 * np.pi, len(order), endpoint=False)
    rs = 1.0 - sim[i, order]
    xs, ys = rs * np.cos(angles), rs * np.sin(angles)

    genres = sorted(set(labels[order]))
    if genres == [""]:
        # Playlist sans genre : une seule couleur et une legende neutre.
        color = {"": "#1f77b4"}
        legend_name = {"": "voisins"}
    else:
        palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
                   "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
        color = {g: palette[gi % len(palette)]
                 for gi, g in enumerate(genres)}
        legend_name = {g: g for g in genres}

    traces = []
    for s in (0.2, 0.4, 0.6, 0.8):
        r = 1.0 - s
        th = np.linspace(0, 2 * np.pi, 128)
        traces.append(go.Scatter(
            x=r * np.cos(th), y=r * np.sin(th), mode="lines",
            line=dict(color="lightgray", width=0.6, dash="dot"),
            hoverinfo="skip", showlegend=False))
        traces.append(go.Scatter(
            x=[0], y=[r], mode="text", text=[f"sim={s:.1f}"],
            textposition="middle right", textfont=dict(size=9, color="gray"),
            hoverinfo="skip", showlegend=False))

    traces.append(go.Scatter(
        x=[0], y=[0], mode="markers",
        marker=dict(size=18, color="black", symbol="star"),
        name="REFERENCE",
        hovertemplate=f"<b>{names[i]}</b><extra></extra>"))

    for g in genres:
        mask = labels[order] == g
        sel = order[mask]
        traces.append(go.Scatter(
            x=xs[mask], y=ys[mask], mode="markers",
            marker=dict(size=12, color=color[g],
                        line=dict(width=1, color="white")),
            name=legend_name[g],
            text=[split_name(names[o])[1] for o in sel],
            customdata=sim[i, sel],
            hovertemplate=("<b>%{text}</b><br>sim = %{customdata:.3f}"
                           "<extra></extra>")))

    prefix = f"[{model_label}] " if model_label else ""
    layout = go.Layout(
        title=(f"{prefix}Voisins de <b>{names[i]}</b><br>"
               "<sup>rayon = 1 - similarite (fidele a la distance)</sup>"),
        template="plotly_white",
        xaxis=dict(visible=False, scaleanchor="y", scaleratio=1),
        yaxis=dict(visible=False),
        width=850, height=850)
    return traces, layout


def neighbors_widget(names, sim, k0=15, model_label=None):
    """Dropdown reference + slider k, mise a jour EN PLACE (pas d'empilement).

    Affiche directement (a appeler au niveau racine, PAS dans un autre
    `widgets.Output`). Pour le benchmark multi-modeles, preferer
    `build_explorer`.
    """
    import ipywidgets as widgets
    import plotly.graph_objects as go
    import plotly.io as pio

    pio.renderers.default = "plotly_mimetype"
    names = [str(n) for n in names]

    w_song = widgets.Dropdown(
        options=names, value=names[0],
        description="Reference :", layout=widgets.Layout(width="650px"))
    w_k = widgets.IntSlider(
        value=k0, min=3, max=max(3, min(40, len(names) - 1)),
        description="Top k :", continuous_update=False)

    out = widgets.Output()

    def render(*_):
        traces, layout = _build_radial(
            names, sim, w_song.value, w_k.value, model_label=model_label)
        fig = go.Figure(data=traces, layout=layout)
        with out:
            out.clear_output(wait=True)
            display(fig)

    w_song.observe(render, names="value")
    w_k.observe(render, names="value")
    render()
    display(widgets.VBox([w_song, w_k, out]))


def explore_model(model_name, names, sim, k0=15):
    """Heatmap + widget top-k pour UN modele (a appeler au niveau racine)."""
    plot_heatmap(
        names, sim,
        title=f"Similarite cosinus - {model_name}")
    neighbors_widget(names, sim, k0=k0, model_label=model_name)


# %% Cellule 7 - Explorateur complet multi-modeles (widget unique et stable)
def build_explorer(results, k0=15):
    """Construit UN arbre de widgets stable pour explorer plusieurs modeles.

    `results` : {model_name: {"names": [...], "sim": ndarray, ...}}.

    Fonctionne indifferemment sur playlist etiquetee (tri par genre) et sur
    playlist sans genre (tri numerique naturel).

    Structure (tous au niveau racine, AUCUN `Output` imbrique) :

        [ Modele ]                         <- Dropdown
        [ heatmap du modele courant ]      <- FigureWidget (maj en place)
        [ Reference (morceau) ]            <- Dropdown
        [ Top k ]                          <- IntSlider
        [ radial des voisins ]             <- FigureWidget (maj en place)

    - Changer de modele redessine heatmap + radial et met a jour les options
      du Dropdown "Reference". La selection courante est CONSERVEE si la piste
      existe encore dans le nouveau modele.
    - Changer de morceau / de k redessine uniquement le radial.

    Les deux figures sont des `go.FigureWidget` creees UNE SEULE FOIS puis
    mises a jour EN PLACE (vidage + re-add dans un `batch_update`, layout
    remplace) : aucun empilement, les menus ne bougent pas.

    Si l'extension widget plotly est indisponible (IDE restreint), on retombe
    sur un `Output` reutilise, vide a chaque rendu via `clear_output(wait=True)`.

    Renvoie le `VBox` a passer a `display(...)`.
    """
    import ipywidgets as widgets
    import plotly.graph_objects as go
    import plotly.io as pio

    pio.renderers.default = "plotly_mimetype"

    models = list(results.keys())
    if not models:
        raise ValueError("`results` est vide : rien a explorer.")

    first = models[0]
    first_names = [str(n) for n in results[first]["names"]]

    w_model = widgets.Dropdown(
        options=models, value=first, description="Modele :",
        layout=widgets.Layout(width="400px"))
    w_song = widgets.Dropdown(
        options=first_names, value=first_names[0], description="Reference :",
        layout=widgets.Layout(width="650px"))
    w_k = widgets.IntSlider(
        value=k0, min=3, max=max(3, min(40, len(first_names) - 1)),
        description="Top k :", continuous_update=False)

    state = {
        "names": first_names,
        "sim": results[first]["sim"],
        "updating": False,
    }

    def _heat_title():
        suffix = ("triee par genre"
                  if has_genre_labels(state["names"])
                  else "triee par ordre numerique")
        return f"Similarite cosinus - {w_model.value} ({suffix})"

    def _heat_figure():
        return _build_heatmap_figure(
            state["names"], state["sim"], title=_heat_title())

    def _radial_figure():
        traces, layout = _build_radial(
            state["names"], state["sim"], w_song.value, w_k.value,
            model_label=w_model.value)
        return go.Figure(data=traces, layout=layout)

    class _LiveFigure:
        """Figure mise a jour EN PLACE (aucun empilement de sorties).

        Voie nominale : `go.FigureWidget`. On ne fait PAS `.data = fig.data`
        (plotly refuse les traces dont les `uid` ne sont pas deja connus du
        widget -> `ValueError` des que le nombre de traces change). On passe
        par la sequence officielle, atomique grace a `batch_update()` :

            data = ()                      # vidage accepte (cas trivial)
            add_trace(trace) * N           # ajout des nouvelles traces
            layout = fig.layout            # remplacement du layout

        Repli si `FigureWidget` ne peut pas etre construit : un `Output`
        reutilise, vide a chaque rendu via `clear_output(wait=True)`.
        """

        def __init__(self, fig):
            self._widget = None
            self._out = None
            try:
                self._widget = go.FigureWidget(fig)
            except Exception:
                self._out = widgets.Output()
                with self._out:
                    display(fig)

        def update(self, fig):
            if self._widget is not None:
                with self._widget.batch_update():
                    self._widget.data = ()
                    for trace in fig.data:
                        self._widget.add_trace(trace)
                    self._widget.layout = fig.layout
            else:
                with self._out:
                    self._out.clear_output(wait=True)
                    display(fig)

        @property
        def element(self):
            return (self._widget if self._widget is not None
                    else self._out)

    heat_live = _LiveFigure(_heat_figure())
    radial_live = _LiveFigure(_radial_figure())

    def _render_heatmap():
        heat_live.update(_heat_figure())

    def _render_radial():
        if w_song.value is None:
            return
        radial_live.update(_radial_figure())

    def _on_track(*_):
        if state["updating"]:
            return
        _render_radial()

    def _on_model(*_):
        state["updating"] = True
        try:
            r = results[w_model.value]
            _prev = w_song.value
            state["names"] = [str(n) for n in r["names"]]
            state["sim"] = r["sim"]
            w_k.max = max(3, min(40, len(state["names"]) - 1))
            w_song.options = state["names"]
            if _prev in state["names"]:
                w_song.value = _prev
            else:
                w_song.value = state["names"][0]
        finally:
            state["updating"] = False
        _render_heatmap()
        _render_radial()

    w_model.observe(_on_model, names="value")
    w_song.observe(_on_track, names="value")
    w_k.observe(_on_track, names="value")

    return widgets.VBox([
        w_model, heat_live.element, w_song, w_k, radial_live.element])


# %% Cellule 8 - Sweep de layer (genre OU sequentiel, choix automatique)
# Evalue chaque couche via les memes metriques que `geometry_report`, a
# partir d'embeddings multi-layers produits par
# `model_zoo.get_embeddings_all_layers`. Aucun forward n'est effectue ici.
def sweep_layers_report(model_name, embeddings_by_layer, names,
                        use_centered=True, metric=None, verbose=True):
    """Evalue chaque layer et retourne {layer_idx: {metriques}}.

    - `embeddings_by_layer` : {layer_idx: (n_tracks, dim) array}. Les lignes
      sont supposees deja L2-normalisees.
    - `use_centered=True`   : applique `center_l2` avant `compute_sim`.
    - `metric=None`         : metrique de designation du "meilleur layer" ;
      auto : `knn@1` si >= 2 genres, sinon `seq_corr`.

    Les cles de chaque dict refletent le mode :
      - etiquete  : {knn@1, knn@5, auc}
      - non etiqu. : {seq_corr, seq_knn@1, seq_knn@5}
    """
    names = [str(n) for n in names]
    use_genre = has_genre_labels(names)
    labels = _genre_labels(names) if use_genre else None
    if metric is None:
        metric = "knn@1" if use_genre else "seq_corr"

    results = {}
    for layer_idx in sorted(embeddings_by_layer.keys()):
        emb = embeddings_by_layer[layer_idx]
        if use_centered:
            emb = center_l2(emb)
        sim = compute_sim(emb)
        if use_genre:
            results[layer_idx] = {
                "knn@1": knn_same_genre(labels, sim, 1),
                "knn@5": knn_same_genre(labels, sim, 5),
                "auc": auc_same_genre(labels, sim),
            }
        else:
            seq = sequential_report(names, sim, verbose=False)
            results[layer_idx] = {
                "seq_corr": seq["seq_corr"],
                "seq_knn@1": seq["seq_knn@1"],
                "seq_knn@5": seq["seq_knn@5"],
            }

    if verbose and results:
        tag = "centre + L2" if use_centered else "brut"
        mode = "genre" if use_genre else "sequentiel"
        print(f"\n=== Sweep layer - {model_name} ({tag}, {mode}) ===")
        keys = list(next(iter(results.values())).keys())
        header = " ".join(f"{k:>10s}" for k in keys)
        print(f"{'layer':>6s} {header}")
        for l in sorted(results):
            row = " ".join(f"{results[l][k]:>10.3f}" for k in keys)
            print(f"{l:>6d} {row}")

        if metric in next(iter(results.values())):
            best = max(results, key=lambda l: results[l][metric])
            m = results[best]
            extras = ", ".join(f"{k}={m[k]:.3f}" for k in keys if k != metric)
            print(f"\nMeilleur layer ({metric}) : layer {best} "
                  f"({metric}={m[metric]:.3f}, {extras})")
        else:
            print(f"\n[mode sans genre] meilleur layer non designe "
                  f"(metric {metric!r} absente).")
        print("Note : 'layer 0' = sortie du feature extractor ; le dernier "
              "index correspond a `layer=-1`.")

    return results


def plot_sweep_layers(results, model_name, display_=True):
    """Trace les metriques disponibles en fonction du layer (plotly).

    Affiche uniquement les series presentes et non integralement NaN, ce qui
    permet a la meme fonction de servir les playlists etiquetees (knn@1,
    knn@5, auc) et non etiquetees (seq_corr, seq_knn@1, seq_knn@5).
    """
    import plotly.graph_objects as go

    layers = sorted(results)
    if not layers:
        print(f"[sweep] aucune couche a tracer pour {model_name}.")
        return None

    series_spec = [
        ("seq_corr",   "#ff7f0e", "seq_corr (Spearman)"),
        ("seq_knn@1",  "#1f77b4", "seq_kNN@1"),
        ("seq_knn@5",  "#2ca02c", "seq_kNN@5"),
        ("knn@1",      "#1f77b4", "kNN@1"),
        ("knn@5",      "#2ca02c", "kNN@5"),
        ("auc",        "#d62728", "AUC"),
    ]

    fig = go.Figure()
    for key, color, label in series_spec:
        ys = [results[l].get(key, float("nan")) for l in layers]
        ys_arr = np.array(ys, dtype=float)
        if np.all(np.isnan(ys_arr)):
            continue
        fig.add_trace(go.Scatter(
            x=layers, y=ys_arr, mode="lines+markers", name=label,
            line=dict(color=color, width=2), marker=dict(size=8)))

    if len(fig.data) == 0:
        print(f"[sweep] aucune serie numerique pour {model_name}.")
        return None

    fig.update_layout(
        title=f"Sweep layer - {model_name}",
        xaxis_title="Layer",
        yaxis_title="Metrique (plus haut = mieux)",
        template="plotly_white",
        width=850, height=450)
    if display_:
        display(fig)
    return fig
