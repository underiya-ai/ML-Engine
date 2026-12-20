"""
Leakage-safe splits.

Node prediction: labelled nodes split 80 / 20 (stratified); holdout labels never reach a loss,
a propagation or a feature.

Link prediction: test edges (10%, the NEWEST 10% when edges have a time) and validation edges
(next 10%) are taken out of the graph FIRST; every feature, embedding and GNN message uses only
the remaining training graph. Negatives are node pairs that are not an edge anywhere in the
graph (training, validation or test), and the negative sets never overlap.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split

from app.ml.graph.build import Graph


TEST_SHARE = 0.1
VAL_SHARE = 0.1
MIN_LINK_EDGES = 50
MIN_LABELLED_NODES = 30


def node_split(labelled: np.ndarray, y, classification: bool, seed: int, test_size: float = 0.2):
    """labelled: positions of nodes with a known label; y: their labels (same order)."""
    stratify = None
    if classification:
        _, counts = np.unique(y, return_counts=True)
        stratify = y if counts.min() >= 2 else None
    train, test = train_test_split(np.arange(len(labelled)), test_size=test_size, random_state=seed,
                                   stratify=stratify)
    return np.sort(labelled[train]), np.sort(labelled[test])


def pair_keys(a: np.ndarray, b: np.ndarray, n: int, directed: bool) -> np.ndarray:
    a, b = a.astype(np.int64), b.astype(np.int64)
    if not directed:
        a, b = np.minimum(a, b), np.maximum(a, b)
    return a * n + b


@dataclass
class LinkSplit:
    train: np.ndarray        # edge positions that stay in the graph
    val: np.ndarray
    test: np.ndarray
    val_neg: np.ndarray      # (k, 2) node pairs, never an edge
    test_neg: np.ndarray
    by_time: bool


def link_split(g: Graph, seed: int, test_share: float = TEST_SHARE, val_share: float = VAL_SHARE) -> LinkSplit:
    if g.m < MIN_LINK_EDGES:
        raise ValueError(f"Link prediction needs at least {MIN_LINK_EDGES} edges, the graph has {g.m}")
    n_test, n_val = max(1, int(round(g.m * test_share))), max(1, int(round(g.m * val_share)))
    by_time = g.time is not None and np.any(g.time != np.iinfo(np.int64).min)
    if by_time:  # newest edges are the future: test = newest, validation = the next newest
        order = np.argsort(g.time, kind="stable")
    else:
        order = np.random.default_rng(seed).permutation(g.m)
    test, val, train = order[-n_test:], order[-n_test - n_val:-n_test], order[:-n_test - n_val]
    every_edge = pair_keys(g.src, g.dst, g.n, g.directed)
    rng = np.random.default_rng(seed + 1)
    negatives = sample_negatives(g.n, every_edge, n_val + n_test, rng, g.directed)
    return LinkSplit(np.sort(train), np.sort(val), np.sort(test), negatives[:n_val], negatives[n_val:], by_time)


def sample_negatives(n: int, forbidden: np.ndarray, count: int, rng, directed: bool,
                     candidates: np.ndarray | None = None) -> np.ndarray:
    """count distinct node pairs (u != v) whose key is not in forbidden. candidates: limit u to these."""
    possible = n * (n - 1) // (1 if directed else 2) - len(np.unique(forbidden))
    if possible < count:
        raise ValueError("The graph is too dense to find enough unconnected node pairs for testing")
    chosen = np.empty(0, dtype=np.int64)
    forbidden = np.unique(forbidden)
    for _ in range(100):
        need = count - len(chosen)
        if need <= 0:
            break
        size = int(need * 1.5) + 16
        u = rng.choice(candidates, size) if candidates is not None else rng.integers(0, n, size)
        v = rng.integers(0, n, size)
        ok = u != v
        keys = pair_keys(u[ok], v[ok], n, directed)
        keys = keys[~np.isin(keys, forbidden)]
        keys = keys[~np.isin(keys, chosen)]
        chosen = np.concatenate([chosen, pd_unique(keys)])[:count]
    if len(chosen) < count:
        raise ValueError("Could not sample enough unconnected node pairs")
    return np.column_stack([chosen // n, chosen % n]).astype(np.int64)


def pd_unique(keys: np.ndarray) -> np.ndarray:
    _, first = np.unique(keys, return_index=True)
    return keys[np.sort(first)]
