"""
Communities (Louvain, fixed seed) and a resolution scan.

Modularity is always measured at resolution 1.0, so options with different resolutions are
compared on one scale. It says how cleanly the groups separate; it is not accuracy.
"""

import numpy as np

from app.ml.graph.build import Graph


SCAN_FULL = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
SCAN_SHORT = (0.5, 1.0, 2.0)
SCAN_FULL_MAX_EDGES = 300_000
NEAR_BEST = 0.95


def resolutions_for(edges: int) -> tuple[float, ...]:
    return SCAN_FULL if edges <= SCAN_FULL_MAX_EDGES else SCAN_SHORT


def _by_size(groups: list[set], n: int) -> np.ndarray:
    """Labels 0..k-1, the biggest community first (stable ids for the UI)."""
    labels = np.empty(n, dtype=np.int32)
    for label, members in enumerate(sorted(groups, key=lambda s: (-len(s), min(s)))):
        labels[list(members)] = label
    return labels


def louvain(G, n: int, resolution: float, seed: int) -> tuple[np.ndarray, float]:
    import networkx as nx

    if G.number_of_edges() == 0:
        return np.arange(n, dtype=np.int32), 0.0
    groups = nx.community.louvain_communities(G, resolution=resolution, seed=seed)
    modularity = float(nx.community.modularity(G, groups, resolution=1.0))
    return _by_size(groups, n), modularity


def scan(g: Graph, seed: int, resolutions: tuple[float, ...] | None = None, G=None) -> list[dict]:
    G = G if G is not None else g.to_networkx()
    out = []
    for resolution in resolutions or resolutions_for(g.m):
        labels, modularity = louvain(G, g.n, resolution, seed)
        sizes = np.bincount(labels)
        out.append({"resolution": resolution, "communities": int(len(sizes)), "modularity": round(modularity, 4),
                    "largest_share": round(float(sizes.max() / max(g.n, 1)), 4),
                    "singletons": int((sizes == 1).sum()), "labels": labels})
    return out


def suggest(options: list[dict]) -> float:
    """Near-best modularity (>= 95% of the best) with the fewest communities: easier to read."""
    best = max(o["modularity"] for o in options)
    near = [o for o in options if o["modularity"] >= NEAR_BEST * best and o["communities"] >= 2] or options
    return min(near, key=lambda o: (o["communities"], -o["modularity"]))["resolution"]
