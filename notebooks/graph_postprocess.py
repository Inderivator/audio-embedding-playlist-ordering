"""
Post-processing de similarité pour embeddings audio (musique).

Implémente quatre familles de méthodes destinées à améliorer la qualité
des plus-proches-voisins en régime fine-grained (ex: Party house) :

    2a  local_scaling        noyau gaussien à largeur locale
                              (Zelnik-Manor & Perona, NIPS 2004)
    2b  diffusion            PageRank / power iteration sur kNN graph
                              (Iscen et al., CVPR 2017)
    2c  k_reciprocal_rerank  re-ranking k-reciprocal
                              (Zhong et al., CVPR 2017)
    2d  alpha_qe             alpha query expansion
                              (Radenovic et al., ECCV 2018)

Convention
----------
- Les fonctions 2a / 2b / 2c prennent une matrice de similarité symétrique
  ``sim`` de forme (n, n) et renvoient une nouvelle similarité de même forme.
- La fonction 2d (``alpha_qe``) prend les embeddings (n, d) et renvoie des
  embeddings (n, d) L2-normalisés ; on recalcule ensuite la similarité via
  cosinus.

Toutes les sorties de similarité ont une diagonale = 1 (comparable au cosinus
brut). Aucune de ces méthodes n'accède aux WAV : elles opèrent uniquement sur
les tableaux numpy déjà calculés.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# 2a - Local scaling (nozau gaussien)
# --------------------------------------------------------------------------- #
def local_scaling(sim, k=7, sigma_min=1e-8):
    """
    Local scaling + noyau gaussien (Zelnik-Manor & Perona, NIPS 2004).

    Corrige l'effet "hub" (points artificiellement similaires à tout le monde
    car situés près du centroïde) avant la construction du graphe. Chaque
    point i acquiert sa propre largeur de bande sigma_i = distance au k-ième
    plus proche voisin, ce qui ressert les paires triviales.

    Paramètres
    ----------
    sim : (n, n) float
        Similarité symétrique. Typiquement cosinus dans [-1, 1] ou [0, 1].
    k : int
        Voisinage local. Zelnik-Manor & Perona recommandent 7.
    sigma_min : float
        Plancher numérique sur sigma_i (évite la division par zéro).

    Retour
    ------
    (n, n) float
        Noyau gaussien dans [0, 1], diagonale = 1.
    """
    sim = np.asarray(sim, dtype=np.float64)
    n = sim.shape[0]
    d = 1.0 - sim
    np.fill_diagonal(d, 0.0)
    d = np.maximum(d, 0.0)

    # Distance au k-ième plus proche voisin (self exclu -> colonne 0 = 0).
    d_sorted = np.sort(d, axis=1)
    kk = max(1, min(k, n - 1))
    sigma = np.maximum(d_sorted[:, kk], sigma_min)

    denom = sigma[:, None] * sigma[None, :]
    W = np.exp(-(d ** 2) / denom)
    np.fill_diagonal(W, 1.0)
    return W


# --------------------------------------------------------------------------- #
# 2b - Diffusion / PageRank sur kNN graph
# --------------------------------------------------------------------------- #
def kNN_graph(sim, k, symmetrize="max", self_loop=True, self_loop_weight=1.0):
    """
    Construit un graphe kNN (matrice creuse dense) à partir d'une similarité.

    Paramètres
    ----------
    sim : (n, n) float
    k : int
        Nombre de voisins retenus par nœud.
    symmetrize : "max" | "mean"
        Stratégie de symétrisation W -> W.T.
    self_loop : bool
        Ajoute des auto-boucles (recommandé pour la diffusion).
    self_loop_weight : float
        Poids ajouté sur la diagonale.

    Retour
    ------
    (n, n) float
        Matrice d'adjacence non-negative symétrique.
    """
    sim = np.asarray(sim, dtype=np.float64)
    n = sim.shape[0]
    kk = max(1, min(k, n - 1))

    W = np.zeros_like(sim)
    for i in range(n):
        idx = np.argpartition(-sim[i], kk - 1)[:kk]
        W[i, idx] = sim[i, idx]

    if symmetrize == "max":
        W = np.maximum(W, W.T)
    elif symmetrize == "mean":
        W = 0.5 * (W + W.T)
    else:
        raise ValueError(f"symmetrize inconnu : {symmetrize!r}")

    if self_loop:
        W = W + self_loop_weight * np.eye(n)
    return W


def diffusion(sim, k=10, alpha=0.9, self_loop_weight=1.0):
    """
    Diffusion / PageRank sur kNN graph (Iscen et al., CVPR 2017).

    Construit le graphe kNN W (symétrisé, avec auto-boucles) puis calcule :

        F = (I - alpha * S_norm)^{-1}

    où ``S_norm = D^{-1/2} W D^{-1/2}`` est la normalisation symétrique du
    laplacien. Chaque entrée F[i, j] agrège les chemins de longueur quelconque
    entre i et j dans le graphe ; les voisins "consensus" (atteignables par
    plusieurs chaînes courtes) sont renforcés. C'est le plus gros gain attendu
    en régime fine-grained.

    Paramètres
    ----------
    sim : (n, n) float
        Similarité d'entrée (sortie de ``local_scaling`` typiquement).
    k : int
        Voisinage du graphe kNN.
    alpha : float in (0, 1)
        Coefficient de diffusion. 0 = identité, 1 = diffusion infinie.
    self_loop_weight : float
        Poids des auto-boucles (par défaut 1.0).

    Retour
    ------
    (n, n) float
        Similarité diffusée, symétrique, diagonale renormalisée à 1.
    """
    sim = np.asarray(sim, dtype=np.float64)
    n = sim.shape[0]

    W = kNN_graph(sim, k=k, symmetrize="max",
                  self_loop=True, self_loop_weight=self_loop_weight)
    D = W.sum(1)
    D_inv_sqrt = 1.0 / np.sqrt(np.maximum(D, 1e-12))
    S_norm = D_inv_sqrt[:, None] * W * D_inv_sqrt[None, :]

    I = np.eye(n)
    F = np.linalg.solve(I - alpha * S_norm, I)

    # symétrisation numérique + renormalisation pour diagonal = 1
    F = 0.5 * (F + F.T)
    dF = np.sqrt(np.maximum(np.diag(F), 1e-12))
    F = F / (dF[:, None] * dF[None, :])
    np.fill_diagonal(F, 1.0)
    return F


# --------------------------------------------------------------------------- #
# 2c - k-reciprocal re-ranking
# --------------------------------------------------------------------------- #
def k_reciprocal_rerank(sim, k1=20, k2=6, lambda_value=0.3):
    """
    k-reciprocal re-ranking, version full/symétrique
    (Zhong et al., CVPR 2017).

    Pour chaque point p, on construit son ensemble k-reciprocal R(p, k1), on
    l'étend aux R(g, k1/2) de ses membres (>= 2/3 d'intersection), on encode
    chaque ligne en vecteur creux V (poids exp(-d)), on moyenne sur le
    k2-voisinage (query expansion), puis on calcule la distance de Jaccard
    entre lignes. La distance finale mélange Jaccard et distance d'origine
    via ``lambda_value``.

    Paramètres
    ----------
    sim : (n, n) float
        Similarité d'entrée (cosinus typiquement).
    k1 : int
        Taille du voisinage k-reciprocal (défaut 20).
    k2 : int
        Query expansion (défaut 6 ; 1 = pas de QE interne).
    lambda_value : float in [0, 1]
        Poids de la distance d'origine dans le mélange final (défaut 0.3).

    Retour
    ------
    (n, n) float
        Similarité re-rankée, diagonale = 1.
    """
    sim = np.asarray(sim, dtype=np.float64)
    n = sim.shape[0]

    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    dist = np.maximum(dist, 0.0)
    # ramène la distance dans [0, 1] pour cohérence d'échelle avec Jaccard
    dmax = dist.max()
    if dmax > 0:
        dist_n = dist / dmax
    else:
        dist_n = dist
    np.fill_diagonal(dist_n, 0.0)

    initial_rank = np.argsort(dist_n, axis=1)
    half_k1 = max(1, int(round(k1 / 2)))

    V = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        fwd = initial_rank[i, :k1 + 1]
        bwd = initial_rank[fwd, :k1 + 1]
        fi = np.where((bwd == i).any(axis=1))[0]
        k_rec = fwd[fi]                       # ensemble k-reciprocal de i
        k_rec_exp = list(k_rec.tolist())

        for cand in k_rec:
            cand_fwd = initial_rank[cand, :half_k1 + 1]
            cand_bwd = initial_rank[cand_fwd, :half_k1 + 1]
            fi_c = np.where((cand_bwd == cand).any(axis=1))[0]
            cand_rec = cand_fwd[fi_c]
            if len(cand_rec) == 0:
                continue
            inter = np.intersect1d(cand_rec, k_rec)
            if len(inter) > (2.0 / 3.0) * len(cand_rec):
                k_rec_exp.extend(cand_rec.tolist())

        k_rec_exp = np.unique(k_rec_exp)
        w = np.exp(-dist_n[i, k_rec_exp])
        V[i, k_rec_exp] = w / (w.sum() + 1e-12)

    # query expansion
    if k2 > 1:
        kk2 = min(k2, n)
        V_qe = np.zeros_like(V)
        for i in range(n):
            V_qe[i] = V[initial_rank[i, :kk2]].mean(0)
        V = V_qe

    # Jaccard pairwise
    final_dist = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        v_i = V[i]
        vmin = np.minimum(v_i, V).sum(1)
        vmax = np.maximum(v_i, V).sum(1)
        final_dist[i] = 1.0 - vmin / (vmax + 1e-12)

    final_dist = lambda_value * dist_n + (1.0 - lambda_value) * final_dist
    out = 1.0 - final_dist
    np.fill_diagonal(out, 1.0)
    return out


# --------------------------------------------------------------------------- #
# 2d - alpha query expansion
# --------------------------------------------------------------------------- #
def alpha_qe(embeddings, k=3, alpha=3.0, renorm=True):
    """
    alpha Query Expansion (Radenovic et al., ECCV 2018).

    Pour chaque embedding e_i, remplace-le par :

        e_i' = e_i + sum_{j in kNN(i)} (s_ij^alpha) * e_j

    où ``s_ij`` est le cosinus, puis L2-renormalise. Renforce les directions
    partagées par un petit voisinage : cheap, souvent utilisé en renfort
    avec 2b / 2c.

    Paramètres
    ----------
    embeddings : (n, d) float
    k : int
        Taille du voisinage d'expansion (self exclu).
    alpha : float
        Exposant de la pondération (3.0 est le défaut de l'article).
    renorm : bool
        L2-normalise les vecteurs de sortie (recommandé).

    Retour
    ------
    (n, d) float
        Embeddings étendus (L2-normalisés si ``renorm=True``).
    """
    E = np.asarray(embeddings, dtype=np.float64)
    n = E.shape[0]

    norms = np.linalg.norm(E, axis=1, keepdims=True)
    e_norm = E / np.maximum(norms, 1e-12)
    sim = e_norm @ e_norm.T

    kk = max(1, min(k, n - 1))
    expanded = np.empty_like(E)
    for i in range(n):
        idx = np.argsort(-sim[i])[1:kk + 1]
        w = np.clip(sim[i, idx], 0.0, None) ** alpha
        expanded[i] = E[i] + (w[:, None] * E[idx]).sum(0)

    if renorm:
        norms = np.linalg.norm(expanded, axis=1, keepdims=True)
        expanded = expanded / np.maximum(norms, 1e-12)
    return expanded
