"""
A small picture of the graph for the UI: at most 300 nodes (the most important by PageRank plus
some of their neighbours), laid out once on the server (spring layout, fixed seed).
"""

import numpy as np

from app.ml.graph.build import Graph


MAX_NODES = 300
MAX_EDGES = 1_500
TOP_SHARE = 0.4


def picture(g: Graph, pagerank: np.ndarray, communities: np.ndarray | None, seed: int) -> dict:
    import networkx as nx

    if g.n == 0:
        return {"nodes": [], "edges": [], "sampled": False}
    adj = g.adjacency()
    top = np.argsort(-pagerank, kind="stable")[:max(1, int(MAX_NODES * TOP_SHARE))]
    chosen = list(dict.fromkeys(top.tolist()))
    rng = np.random.default_rng(seed)
    for u in top:
        if len(chosen) >= MAX_NODES:
            break
        neighbours = adj[u].indices
        if len(neighbours):
            take = rng.choice(neighbours, min(len(neighbours), 3), replace=False)
            chosen.extend(int(v) for v in take if int(v) not in chosen)
    chosen = np.array(chosen[:MAX_NODES])
    sub = adj[chosen][:, chosen].tocoo()
    pairs = [(int(a), int(b)) for a, b in zip(sub.row, sub.col) if a < b][:MAX_EDGES]
    G = nx.Graph()
    G.add_nodes_from(range(len(chosen)))
    G.add_edges_from(pairs)
    pos = nx.spring_layout(G, seed=seed, iterations=60)
    xy = np.array([pos[i] for i in range(len(chosen))])
    span = np.ptp(xy, axis=0)
    xy = (xy - xy.min(axis=0)) / np.where(span > 0, span, 1)
    return {
        "nodes": [{"i": i, "id": str(g.nodes[n]), "x": round(float(xy[i, 0]), 4), "y": round(float(xy[i, 1]), 4),
                   "pagerank": round(float(pagerank[n]), 4),
                   "community": int(communities[n]) if communities is not None else None}
                  for i, n in enumerate(chosen)],
        "edges": [[a, b] for a, b in pairs],
        "sampled": bool(g.n > len(chosen)), "total_nodes": g.n, "total_edges": g.m,
    }
