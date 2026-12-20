"""
Saved graph models. Graph models are transductive: they know the nodes of the graph they were
trained on. A node model therefore stores its prediction for every node; a link model stores the
graph and what it needs to score pairs (a heuristic, a pair model with node features, or node
embeddings). A node that is not in the graph gets 400 unknown_node: retrain to include it.
"""

import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from app.core.errors import BadRequest
from app.ml.graph import heuristics as H
from app.ml.graph.build import node_keys
from app.ml.graph.models import ALGORITHMS
from app.ml.inference import library_versions
from app.services.tabular_io import replace_with_retry


BUNDLE_FORMAT = 6
NODE_PROBLEMS = {"node_classification": "graph_node_classification", "node_regression": "graph_node_regression"}
LINK_PROBLEM = "graph_link_prediction"
DEFAULT_K = 10
MAX_K = 100
CANDIDATE_LIMIT = 5_000
EMBED_BATCH = 64


def _versions() -> dict:
    from importlib import metadata

    out = library_versions()
    for name in ("networkx", "scipy"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def _write(bundle: dict, directory: Path, algorithm: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / f"{algorithm}.joblib"
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".part")
    os.close(fd)
    joblib.dump(bundle, tmp, compress=3)
    replace_with_retry(Path(tmp), final)
    return final


def save_node(*, algorithm: str, task: str, target: str, classes: list | None, nodes: np.ndarray, pred: np.ndarray,
              proba: np.ndarray | None, known: pd.Series, metric: str, directory: Path) -> Path:
    bundle = {
        "pipeline": None, "algorithm": algorithm, "label": ALGORITHMS[algorithm].label,
        "problem_type": NODE_PROBLEMS[task], "target": target, "classes": classes, "features": ["node"],
        "feature_plan": [], "metric": metric, "library_versions": _versions(), "bundle_format": BUNDLE_FORMAT,
        "input_schema": [{"name": "node", "kind": "text", "example": str(nodes[0]) if len(nodes) else None}],
        "graph": {"nodes": nodes.astype(str), "pred": np.asarray(pred),
                  "proba": None if proba is None else np.asarray(proba, dtype=np.float32),
                  "known": known.astype(object).where(known.notna(), None).to_numpy(dtype=object)},
    }
    return _write(bundle, directory, algorithm)


def save_link(*, algorithm: str, nodes: np.ndarray, adj: sp.csr_matrix, scorer: dict, metric: str,
              directory: Path) -> Path:
    """scorer: {"type": "heuristic", "name"} | {"type": "pair_model", "pipeline", "node_features"} |
    {"type": "embeddings", "embeddings"} (all computed on the whole prepared graph)."""
    bundle = {
        "pipeline": None, "algorithm": algorithm, "label": ALGORITHMS[algorithm].label,
        "problem_type": LINK_PROBLEM, "target": None, "classes": None, "features": ["source", "target", "k"],
        "feature_plan": [], "metric": metric, "library_versions": _versions(), "bundle_format": BUNDLE_FORMAT,
        "input_schema": [{"name": "source", "kind": "text", "example": str(nodes[0]) if len(nodes) else None},
                         {"name": "target", "kind": "text", "example": None, "optional": True},
                         {"name": "k", "kind": "number", "example": DEFAULT_K, "optional": True}],
        "graph": {"nodes": nodes.astype(str), "adj": adj.tocsr(), "scorer": scorer},
    }
    return _write(bundle, directory, algorithm)


class LinkScorer:
    def __init__(self, nodes: np.ndarray, adj: sp.csr_matrix, scorer: dict):
        self.nodes, self.adj, self.scorer = nodes, adj, scorer

    def score(self, pairs: np.ndarray) -> np.ndarray:
        kind = self.scorer["type"]
        if kind == "heuristic":
            return H.scores(self.adj, pairs)[self.scorer["name"]].to_numpy(dtype=float)
        if kind == "pair_model":
            X = H.pair_features(self.adj, self.scorer["node_features"], pairs)
            return self.scorer["pipeline"].predict_proba(X)[:, 1]
        emb = self.scorer["embeddings"]
        return (emb[pairs[:, 0]] * emb[pairs[:, 1]]).sum(axis=1)

    def top_k(self, u: int, k: int) -> list[tuple[int, float]]:
        if self.scorer["type"] == "embeddings":
            emb = self.scorer["embeddings"]
            scores = emb @ emb[u]
            scores[u] = -np.inf
            scores[self.adj[u].indices] = -np.inf
            order = np.argsort(-scores, kind="stable")[:k]
            return [(int(v), float(scores[v])) for v in order if np.isfinite(scores[v])]
        candidates = H.two_hop_candidates(self.adj, u, CANDIDATE_LIMIT)
        if len(candidates) == 0:
            return []
        scores = self.score(np.column_stack([np.full(len(candidates), u), candidates]))
        order = np.argsort(-scores, kind="stable")[:k]
        return [(int(candidates[i]), float(scores[i])) for i in order]

    def top_k_many(self, sources: np.ndarray, k: int) -> list[tuple[int, int, float]]:
        out = []
        for u in sources:
            out.extend((int(u), v, s) for v, s in self.top_k(int(u), k))
        return out


def _position(index: dict, value, field: str) -> int:
    key = node_keys(pd.Series([value])).iloc[0]
    if key is None or key is pd.NA or key not in index:
        raise BadRequest(f"Node '{value}' ({field}) is not in the graph this model was trained on; graph models "
                         "only know their own nodes, so retrain with the new data to include it",
                         code="unknown_node")
    return index[key]


def predict(bundle: dict, frame: pd.DataFrame) -> dict:
    if frame.empty:
        raise BadRequest("No rows to predict", code="invalid_input")
    graph = bundle["graph"]
    nodes = graph["nodes"]
    index = {key: i for i, key in enumerate(nodes)}
    if bundle["problem_type"] == LINK_PROBLEM:
        return _predict_links(bundle, frame, index)
    if "node" not in frame.columns:
        raise BadRequest("Send records like {\"node\": \"<id>\"}", code="invalid_input")
    classes = bundle.get("classes")
    rows = []
    for value in frame["node"].tolist():
        i = _position(index, value, "node")
        known = graph["known"][i]
        if classes:
            row = {"node": str(nodes[i]), "prediction": classes[int(graph["pred"][i])]}
            if graph["proba"] is not None:
                row["probabilities"] = {str(c): round(float(p), 6) for c, p in zip(classes, graph["proba"][i])}
        else:
            row = {"node": str(nodes[i]), "prediction": round(float(graph["pred"][i]), 6)}
        row["known_label"] = None if known is None else (str(known) if classes else float(known))
        row["label_source"] = "known" if known is not None else "model"
        rows.append(row)
    return {"predictions": rows, "ignored_columns": [c for c in frame.columns if c != "node"]}


def _predict_links(bundle: dict, frame: pd.DataFrame, index: dict) -> dict:
    graph = bundle["graph"]
    nodes = graph["nodes"]
    if "source" not in frame.columns:
        raise BadRequest("Send records like {\"source\": \"<id>\", \"k\": 10} or {\"source\": \"<id>\", "
                         "\"target\": \"<id>\"}", code="invalid_input")
    scorer = LinkScorer(nodes, graph["adj"], graph["scorer"])
    rows = []
    for record in frame.to_dict(orient="records"):
        u = _position(index, record["source"], "source")
        target = record.get("target")
        if target is not None and not (isinstance(target, float) and np.isnan(target)) and str(target) != "":
            v = _position(index, target, "target")
            score = float(scorer.score(np.array([[u, v]]))[0])
            rows.append({"source": str(nodes[u]), "target": str(nodes[v]), "score": round(score, 6),
                         "already_linked": bool(graph["adj"][u, v] != 0)})
            continue
        k = record.get("k")
        try:
            k = DEFAULT_K if k is None or (isinstance(k, float) and np.isnan(k)) else int(k)
        except (TypeError, ValueError):
            raise BadRequest("k must be a whole number", code="invalid_input") from None
        k = max(1, min(k, MAX_K))
        links = [{"target": str(nodes[v]), "score": round(s, 6)} for v, s in scorer.top_k(u, k)]
        rows.append({"source": str(nodes[u]), "k": k, "links": links})
    return {"predictions": rows, "ignored_columns": [c for c in frame.columns if c not in ("source", "target", "k")]}
