"""Experimental prototype: playlist ordering heuristic.

Status
------
Exploratory. Not production-ready. This file isolates a single heuristic and
serves as a starting point for future work on the ordering strategy itself.

Provenance
----------
This file is an extraction of the original full-pipeline prototype (an early
exploratory script that also covered audio conversion, embedding extraction,
and geometry diagnostics). The rest of that pipeline now lives in the
`playlist_similarity` package:

  - `playlist_similarity.data_prep`          audio conversion, track listing, naming
  - `playlist_similarity.model_zoo`          encoders (CLAP, ...), chunking, caching
  - `playlist_similarity.benchmark_metrics`  kNN / AUC / confusion-matrix diagnostics
  - `playlist_similarity.clap_diagnostics`   similarity diagnostics (hubness, ...)
  - `playlist_similarity.graph_postprocess`  graph post-processing (local scaling, kNN, rerank)

Only the ordering primitive is kept here, as a reference for future work on
the ordering strategy.

Ordering strategy (summary)
---------------------------
Given L2-normalized embeddings, the pairwise cost is `1 - cosine_similarity`.
The ordering between two endpoints proceeds in two stages:

  1. Dijkstra shortest path. Positive weights guarantee that the shortest
     path is simple (no track revisited).
  2. Greedy thickening. If the path has fewer than `min_intermediate`
     intermediates, unused tracks are inserted one by one at the position
     that minimizes the extra cost `cost(u, w) + cost(w, v) - cost(u, v)`,
     until the target is reached or no beneficial insertion remains.

The resulting path never visits a track twice, but it is not globally optimal
(step 2 is a heuristic). Setting `min_intermediate = 0` yields the plain
shortest path between the endpoints. This is a deliberate trade-off against
the state-graph approach used in the earlier prototype, which could revisit
tracks because it treated (track, hops) as distinct states.
"""
from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def order_tracks_between(
    embeddings: npt.NDArray[np.floating],
    start_idx: int,
    end_idx: int,
    min_intermediate: int = 5,
) -> list[int]:
    """Order tracks from `start_idx` to `end_idx`, visiting each at most once.

    Parameters
    ----------
    embeddings
        Array of shape (n, d). Rows are assumed to be L2-normalized, so that
        the dot product equals cosine similarity.
    start_idx, end_idx
        Indices of the endpoint tracks.
    min_intermediate
        Minimum number of intermediate tracks between the two endpoints. Use
        ``0`` for the plain shortest path.

    Returns
    -------
    list[int]
        Ordered list of track indices, starting with `start_idx` and ending
        with `end_idx`. Contains at least ``min_intermediate + 2`` entries,
        unless no further distinct insertion is possible.

    Raises
    ------
    ValueError
        If ``min_intermediate < 0``, or if no path exists between the
        endpoints, or if the path cannot be reconstructed.
    """
    if min_intermediate < 0:
        raise ValueError("min_intermediate must be >= 0")

    sim = embeddings @ embeddings.T
    cost = (1.0 - sim).astype(np.float64)
    np.fill_diagonal(cost, 0.0)

    # --- 1. Shortest path start -> end (simple by construction) ---
    csr = csr_matrix(cost)
    dist, pred = dijkstra(csr, indices=start_idx, return_predecessors=True)
    if not np.isfinite(dist[end_idx]):
        raise ValueError("No path found.")

    path: list[int] = []
    cur = end_idx
    while cur != -9999:  # -9999 = "no predecessor" (scipy convention)
        path.append(cur)
        cur = pred[cur]
    path.reverse()
    if path[0] != start_idx:
        raise ValueError("Path reconstruction failed.")

    # --- 2/3. Thickening via greedy insertions ---
    used = set(path)
    while len(path) - 2 < min_intermediate:
        best_delta, best_pos, best_node = np.inf, -1, -1
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            deltas = cost[u] + cost[:, v] - cost[u, v]
            # Forbid inserting an already-used track.
            deltas[list(used)] = np.inf
            w = int(np.argmin(deltas))
            if deltas[w] < best_delta:
                best_delta, best_pos, best_node = deltas[w], i + 1, w
        if best_node < 0:
            print(
                f"Cannot reach {min_intermediate} distinct intermediates "
                "with this graph; returning an incomplete path."
            )
            break
        path.insert(best_pos, best_node)
        used.add(best_node)

    return path


if __name__ == "__main__":
    # Self-contained demo on synthetic L2-normalized embeddings. With real
    # data the embeddings come from an encoder (see
    # `playlist_similarity.model_zoo`); resolve a track name to an index with
    # `playlist_similarity.data_prep.find_track`.
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(40, 8))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9

    path = order_tracks_between(emb, 0, 39, min_intermediate=10)
    print(
        f"path length: {len(path)} "
        "(target: 12 = 2 endpoints + 10 intermediates)"
    )
    print(path)
