"""
A graph from an edge table.

Node ids are mapped once to integers (position in `nodes`); everything after that works on int32
arrays and scipy sparse matrices, so a graph with millions of edges stays a few hundred MB.
Original ids stay on the server: they may be emails or user names.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp


def node_keys(values: pd.Series) -> pd.Series:
    """One spelling per id: 7, 7.0 and "7" are the same node; missing stays missing."""
    out = pd.Series(pd.NA, index=values.index, dtype="object")
    present = values.notna()
    if not present.any():
        return out
    v = values[present]
    if pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v):
        numbers = v.astype("float64")
        if np.all(np.isfinite(numbers)) and np.all(numbers == np.round(numbers)):
            out[present] = numbers.astype("int64").astype(str)
            return out
    text = v.astype(str).str.strip()
    as_int = pd.to_numeric(text, errors="coerce")
    integral = as_int.notna() & (as_int == np.round(as_int)) & text.str.fullmatch(r"-?\d+(\.0+)?")
    text = text.where(~integral, as_int.round().astype("Int64").astype(str))
    out[present] = text.where(text != "", pd.NA)
    return out


@dataclass
class Graph:
    nodes: np.ndarray             # original ids (str); position = integer id
    src: np.ndarray               # int32
    dst: np.ndarray               # int32
    weight: np.ndarray            # float64, 1.0 without a weight column
    time: np.ndarray | None       # int64 nanoseconds, or None
    directed: bool

    @property
    def n(self) -> int:
        return len(self.nodes)

    @property
    def m(self) -> int:
        return len(self.src)

    def index(self) -> dict[str, int]:
        return {key: i for i, key in enumerate(self.nodes)}

    def subset(self, edges: np.ndarray) -> "Graph":
        """Same nodes, only some edges (a boolean mask or positions): used for leakage-safe splits."""
        return Graph(self.nodes, self.src[edges], self.dst[edges], self.weight[edges],
                     None if self.time is None else self.time[edges], self.directed)

    def adjacency(self, *, symmetric: bool = True, weighted: bool = False) -> sp.csr_matrix:
        """n x n CSR. symmetric=True is the undirected view (what most features use); entries are 0/1
        unless weighted."""
        data = self.weight if weighted else np.ones(self.m)
        rows, cols = self.src, self.dst
        if symmetric:
            rows, cols, data = np.concatenate([rows, cols]), np.concatenate([cols, rows]), np.concatenate([data, data])
        adj = sp.csr_matrix((data, (rows, cols)), shape=(self.n, self.n), dtype=np.float64)
        adj.setdiag(0)
        adj.eliminate_zeros()
        if not weighted:
            adj.data[:] = 1.0
        return adj

    def to_networkx(self):
        import networkx as nx

        G = nx.Graph()
        G.add_nodes_from(range(self.n))
        G.add_edges_from((int(a), int(b)) for a, b in zip(self.src, self.dst) if a != b)
        return G


def from_edges(frame: pd.DataFrame, *, source: str = "source", target: str = "target", weight: str | None = None,
               time: str | None = None, directed: bool = False, extra_nodes=None) -> Graph:
    """frame: prepared edges (no missing ends). extra_nodes: ids that exist without edges (node table)."""
    a, b = node_keys(frame[source]), node_keys(frame[target])
    keep = a.notna() & b.notna()
    a, b = a[keep].astype(str).to_numpy(), b[keep].astype(str).to_numpy()
    ids = pd.unique(np.concatenate([a, b]))
    if extra_nodes is not None:
        extra = node_keys(pd.Series(list(extra_nodes))).dropna().astype(str).to_numpy()
        ids = pd.unique(np.concatenate([ids, extra]))
    codes = pd.Index(ids)
    src = codes.get_indexer(a).astype(np.int32)
    dst = codes.get_indexer(b).astype(np.int32)
    w = np.ones(len(src))
    if weight:
        w = pd.to_numeric(frame.loc[keep, weight], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
        w = np.where(w > 0, w, 0.0)
    t = None
    if time:
        stamps = pd.to_datetime(frame.loc[keep, time], errors="coerce", format="mixed", utc=True)
        t = stamps.astype("int64").to_numpy()
        t = np.where(stamps.isna().to_numpy(), np.iinfo(np.int64).min, t)
    return Graph(np.asarray(ids, dtype=object), src, dst, w, t, directed)


def components(g: Graph) -> np.ndarray:
    """Connected component label of every node (undirected view)."""
    from scipy.sparse.csgraph import connected_components

    _, labels = connected_components(g.adjacency(), directed=False)
    return labels
