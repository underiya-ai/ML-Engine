"""
Link scores without training (baselines) and pair features for the link models.

All of them are computed from an adjacency matrix the caller chooses: during evaluation that
is the training graph, so a test edge can never vote for itself.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp


HEURISTICS = ("common_neighbours", "jaccard", "adamic_adar", "resource_allocation", "preferential_attachment")
CHUNK = 50_000


def _weights(adj: sp.csr_matrix):
    degree = np.asarray(adj.sum(axis=1)).ravel()
    log_degree = np.log(np.maximum(degree, 1.0))
    aa = np.divide(1.0, log_degree, out=np.zeros_like(degree), where=degree > 1)
    ra = np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)
    return degree, aa, ra


def scores(adj: sp.csr_matrix, pairs: np.ndarray) -> pd.DataFrame:
    """Every heuristic for each (u, v) pair; adj: symmetric 0/1 CSR."""
    degree, aa, ra = _weights(adj)
    parts = []
    for start in range(0, len(pairs), CHUNK):
        u, v = pairs[start:start + CHUNK, 0], pairs[start:start + CHUNK, 1]
        common = adj[u].multiply(adj[v]).tocsr()
        cn = np.asarray(common.sum(axis=1)).ravel()
        du, dv = degree[u], degree[v]
        union = du + dv - cn
        parts.append(pd.DataFrame({
            "common_neighbours": cn,
            "jaccard": np.divide(cn, union, out=np.zeros_like(cn), where=union > 0),
            "adamic_adar": common @ aa,
            "resource_allocation": common @ ra,
            "preferential_attachment": du * dv,
        }))
    if not parts:
        return pd.DataFrame(columns=list(HEURISTICS))
    return pd.concat(parts, ignore_index=True)


def pair_features(adj: sp.csr_matrix, node_features: pd.DataFrame, pairs: np.ndarray) -> pd.DataFrame:
    """Heuristics + symmetric summaries of both nodes' structural features (order of u, v does not matter)."""
    out = scores(adj, pairs)
    u, v = pairs[:, 0], pairs[:, 1]
    for name in ("degree", "pagerank", "clustering", "core_number"):
        if name in node_features:
            a, b = node_features[name].to_numpy()[u], node_features[name].to_numpy()[v]
            out[f"min_{name}"], out[f"max_{name}"] = np.minimum(a, b), np.maximum(a, b)
    if "community" in node_features:
        c = node_features["community"].to_numpy()
        out["same_community"] = (c[u] == c[v]).astype(float)
    spectral = [c for c in node_features.columns if c.startswith("spectral_")]
    if spectral:
        S = node_features[spectral].to_numpy()
        a, b = S[u], S[v]
        norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        out["spectral_similarity"] = np.divide((a * b).sum(axis=1), norm, out=np.zeros(len(u)), where=norm > 0)
    return out


def two_hop_candidates(adj: sp.csr_matrix, u: int, limit: int = 5_000) -> np.ndarray:
    """Nodes two steps from u that are not already its neighbours (where new links usually appear),
    the ones with the most shared neighbours first."""
    first = adj[u].indices
    if len(first) == 0:
        return np.empty(0, dtype=np.int64)
    shared = np.asarray(adj[first].sum(axis=0)).ravel()
    shared[first] = 0
    shared[u] = 0
    found = np.flatnonzero(shared)
    if len(found) > limit:
        found = found[np.argsort(-shared[found], kind="stable")[:limit]]
    return found.astype(np.int64)
