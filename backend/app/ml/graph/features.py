"""
Structural node features. None of them looks at a label, so computing them on the whole graph
is not leakage for node prediction. For link prediction they are computed on the TRAINING graph
only (test edges removed first, see splits.py).
"""

import logging
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from app.ml.graph.build import Graph


logger = logging.getLogger(__name__)

BETWEENNESS_MAX_EDGES = 300_000
BETWEENNESS_SAMPLE = 32
SPECTRAL_DIMS = 16
SPECTRAL_MAX_NODES = 200_000
PAGERANK_ALPHA = 0.85


def pagerank(g: Graph, iterations: int = 100, tol: float = 1e-8) -> np.ndarray:
    """Power iteration on the (directed if the graph is) adjacency; dangling nodes share their rank."""
    adj = g.adjacency(symmetric=not g.directed)
    out = np.asarray(adj.sum(axis=1)).ravel()
    inv = np.divide(1.0, out, out=np.zeros_like(out), where=out > 0)
    transition = sp.diags(inv) @ adj
    n = max(g.n, 1)
    rank = np.full(g.n, 1.0 / n)
    dangling = out == 0
    for _ in range(iterations):
        new = PAGERANK_ALPHA * (transition.T @ rank + rank[dangling].sum() / n) + (1 - PAGERANK_ALPHA) / n
        if np.abs(new - rank).sum() < tol:
            rank = new
            break
        rank = new
    return rank


def spectral(adj: sp.csr_matrix, dims: int, seed: int) -> np.ndarray | None:
    """Leading eigenvectors of the normalized adjacency (= smallest of the normalized Laplacian)."""
    n = adj.shape[0]
    if n <= dims + 1 or n > SPECTRAL_MAX_NODES or adj.nnz == 0:
        return None
    degree = np.asarray(adj.sum(axis=1)).ravel()
    inv_sqrt = np.divide(1.0, np.sqrt(degree), out=np.zeros_like(degree), where=degree > 0)
    norm = sp.diags(inv_sqrt) @ adj @ sp.diags(inv_sqrt)
    try:
        v0 = np.random.default_rng(seed).random(n)
        _, vectors = eigsh(norm, k=dims, which="LA", v0=v0, maxiter=max(1000, n * 5), tol=1e-4)
    except Exception as exc:  # noqa: BLE001 - no convergence: the other features still work
        logger.warning("spectral embedding skipped: %s", exc)
        return None
    signs = np.sign(vectors[np.abs(vectors).argmax(axis=0), range(dims)])  # deterministic sign
    return vectors * np.where(signs == 0, 1, signs)


def structural(g: Graph, seed: int, communities: np.ndarray | None = None, G=None,
               on_event=lambda *a, **k: None) -> tuple[pd.DataFrame, dict]:
    """One row per node (row i = node i). Returns the features and notes (what was skipped and why)."""
    import networkx as nx

    started = time.perf_counter()
    notes = []
    adj = g.adjacency()
    out = pd.DataFrame(index=pd.RangeIndex(g.n))
    out["degree"] = np.asarray(adj.sum(axis=1)).ravel()
    if g.directed:
        out["in_degree"] = np.bincount(g.dst, minlength=g.n).astype(float)
        out["out_degree"] = np.bincount(g.src, minlength=g.n).astype(float)
    if np.any(g.weight != 1.0):
        out["weighted_degree"] = (np.bincount(g.src, weights=g.weight, minlength=g.n)
                                  + np.bincount(g.dst, weights=g.weight, minlength=g.n))
    out["pagerank"] = pagerank(g) * g.n  # 1.0 = an average node
    G = G if G is not None else g.to_networkx()
    out["clustering"] = pd.Series(nx.clustering(G)).reindex(range(g.n)).fillna(0).to_numpy()
    out["core_number"] = pd.Series(nx.core_number(G)).reindex(range(g.n)).fillna(0).to_numpy(dtype=float)
    if g.m <= BETWEENNESS_MAX_EDGES and g.n > 2:
        k = min(BETWEENNESS_SAMPLE, g.n)
        out["betweenness"] = pd.Series(nx.betweenness_centrality(G, k=k, seed=seed)).reindex(range(g.n)) \
            .fillna(0).to_numpy()
    else:
        notes.append(f"betweenness skipped: {g.m:,} edges (computed up to {BETWEENNESS_MAX_EDGES:,})")
    if communities is not None:
        sizes = np.bincount(communities)
        out["community"] = communities.astype(int)
        out["community_size"] = sizes[communities].astype(float)
    vectors = spectral(adj, SPECTRAL_DIMS, seed)
    if vectors is None:
        notes.append("spectral embedding skipped (graph too small, too large or did not converge)")
    else:
        for d in range(vectors.shape[1]):
            out[f"spectral_{d}"] = vectors[:, d]
    on_event(f"Graph features for {g.n:,} nodes in {time.perf_counter() - started:.1f}s")
    return out, {"notes": notes}


def neighbour_mean(adj: sp.csr_matrix, values: pd.DataFrame) -> pd.DataFrame:
    """Mean of each numeric attribute over a node's neighbours (missing values ignored)."""
    out = pd.DataFrame(index=values.index)
    for name in values.columns:
        v = values[name].to_numpy(dtype=float)
        present = ~np.isnan(v)
        total = adj @ np.where(present, v, 0.0)
        count = adj @ present.astype(float)
        out[f"neighbour_mean_{name}"] = np.divide(total, count, out=np.full(len(v), np.nan), where=count > 0)
    return out
