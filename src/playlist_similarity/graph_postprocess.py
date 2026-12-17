"""
Post-processing of audio similarity for music embeddings.

Four families of methods that improve nearest-neighbour quality in the
fine-grained regime (e.g. Party house):

    2a  local_scaling        Gaussian kernel with adaptive bandwidth
    2b  diffusion            PageRank / power iteration on a kNN graph
    2c  k_reciprocal_rerank  k-reciprocal re-ranking
    2d  alpha_qe             alpha query expansion

Conventions
-----------
- ``local_scaling``, ``diffusion`` and ``k_reciprocal_rerank`` take a
  symmetric similarity matrix ``sim`` of shape (n, n) and return a new
  similarity matrix of the same shape, with a unit diagonal (comparable to
  raw cosine similarity).
- ``alpha_qe`` takes embeddings (n, d) and returns L2-normalised embeddings
  (n, d); the caller recomputes the similarity with a cosine.

None of these methods access the WAV files: they only operate on the
pre-computed numpy arrays.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# 2a - Local scaling (Gaussian kernel)
# --------------------------------------------------------------------------- #
def local_scaling(sim, k=7, sigma_min=1e-8):
    """
    Local scaling with a Gaussian kernel (Zelnik-Manor & Perona, NIPS 2004).

    Counters the hubness effect — points sitting near the centroid look
    artificially similar to everything — by giving each point i its own
    bandwidth ``sigma_i`` = distance to its k-th nearest neighbour.

    Parameters
    ----------
    sim : (n, n) float
        Symmetric similarity, typically cosine in [-1, 1].
    k : int
        Local neighbourhood size (7 as recommended by the paper).
    sigma_min : float
        Numerical floor on ``sigma_i`` to avoid division by zero.

    Returns
    -------
    (n, n) float
        Gaussian kernel in [0, 1] with a unit diagonal.
    """
    sim = np.asarray(sim, dtype=np.float64)
    n = sim.shape[0]
    d = 1.0 - sim
    np.fill_diagonal(d, 0.0)
    d = np.maximum(d, 0.0)

    # k-th nearest neighbour distance, self excluded (column 0 is zero).
    d_sorted = np.sort(d, axis=1)
    kk = max(1, min(k, n - 1))
    sigma = np.maximum(d_sorted[:, kk], sigma_min)

    denom = sigma[:, None] * sigma[None, :]
    W = np.exp(-(d ** 2) / denom)
    np.fill_diagonal(W, 1.0)
    return W


# --------------------------------------------------------------------------- #
# 2b - Diffusion / PageRank on a kNN graph
# --------------------------------------------------------------------------- #
def kNN_graph(sim, k, symmetrize="max", self_loop=True, self_loop_weight=1.0):
    """
    Build a dense kNN graph from a similarity matrix.

    Parameters
    ----------
    sim : (n, n) float
    k : int
        Number of neighbours kept per node.
    symmetrize : "max" | "mean"
        How W is merged with W.T.
    self_loop : bool
        Add self-loops (recommended for diffusion).
    self_loop_weight : float
        Weight added on the diagonal.

    Returns
    -------
    (n, n) float
        Non-negative symmetric adjacency matrix.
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
        raise ValueError(f"unknown symmetrize: {symmetrize!r}")

    if self_loop:
        W = W + self_loop_weight * np.eye(n)
    return W


def diffusion(sim, k=10, alpha=0.9, self_loop_weight=1.0):
    """
    Diffusion / PageRank on a kNN graph (Iscen et al., CVPR 2017).

    Computes ``F = (I - alpha * S_norm)^{-1}`` with
    ``S_norm = D^{-1/2} W D^{-1/2}``. Each entry F[i, j] aggregates all paths
    between i and j: consensus neighbours reachable by several short chains
    are reinforced.

    Parameters
    ----------
    sim : (n, n) float
        Input similarity (typically the output of ``local_scaling``).
    k : int
        kNN neighbourhood size.
    alpha : float in (0, 1)
        Diffusion coefficient. 0 = identity, 1 = infinite diffusion.
    self_loop_weight : float
        Weight of the self-loops.

    Returns
    -------
    (n, n) float
        Diffused similarity, symmetric, rescaled to a unit diagonal.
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

    # Symmetrise numerically and rescale so the diagonal is exactly 1.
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
    k-reciprocal re-ranking, full/symmetric variant (Zhong et al., CVPR 2017).

    For each point p, build its k-reciprocal set R(p, k1), extend it with
    R(g, k1/2) for its members (when more than 2/3 of the set intersects),
    encode each row as a sparse vector V with weights ``exp(-d)``, average
    over the k2-neighbourhood (query expansion), then compute pairwise
    Jaccard distances. The final distance mixes Jaccard and the original
    distance through ``lambda_value``.

    Parameters
    ----------
    sim : (n, n) float
        Input similarity (typically cosine).
    k1 : int
        Size of the k-reciprocal neighbourhood.
    k2 : int
        Internal query expansion size (1 disables it).
    lambda_value : float in [0, 1]
        Weight of the original distance in the final blend.

    Returns
    -------
    (n, n) float
        Re-ranked similarity with a unit diagonal.
    """
    sim = np.asarray(sim, dtype=np.float64)
    n = sim.shape[0]

    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    dist = np.maximum(dist, 0.0)
    # Rescale to [0, 1] so the original distance matches the Jaccard scale.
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
        k_rec = fwd[fi]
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

    # Query expansion.
    if k2 > 1:
        kk2 = min(k2, n)
        V_qe = np.zeros_like(V)
        for i in range(n):
            V_qe[i] = V[initial_rank[i, :kk2]].mean(0)
        V = V_qe

    # Pairwise Jaccard distance.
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
# 2d - Alpha query expansion
# --------------------------------------------------------------------------- #
def alpha_qe(embeddings, k=3, alpha=3.0, renorm=True):
    """
    Alpha query expansion (Radenovic et al., ECCV 2018).

    Replaces each embedding e_i by
    ``e_i' = e_i + sum_{j in kNN(i)} s_ij^alpha * e_j``, where ``s_ij`` is
    the cosine similarity, then L2-normalises it.

    Parameters
    ----------
    embeddings : (n, d) float
    k : int
        Expansion neighbourhood size (self excluded).
    alpha : float
        Weighting exponent (3.0 as in the paper).
    renorm : bool
        L2-normalise the output vectors.

    Returns
    -------
    (n, d) float
        Expanded embeddings, L2-normalised if ``renorm=True``.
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
