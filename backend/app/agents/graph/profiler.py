"""
Graph Profiler (rules): which column pair holds the two ends of each edge, possible weights and
timestamps, the shape of the graph, and which other datasets of the workspace could be a node
table (a column whose values match the graph's node ids), with their label candidates.
"""

import re

import numpy as np
import pandas as pd

from app.agents.base import AgentSpec
from app.agents.graph import context
from app.agents.orchestrator.router import EDGE_END_KINDS, EDGE_PAIRS, edge_columns, id_overlap
from app.agents.schemas import EdgePair, GraphLabelCandidate, GraphProfile, NodeTableCandidate
from app.agents.tabular.context import load_profile
from app.ml.graph import nodes as N
from app.ml.graph.build import node_keys
from app.ml.graph.prep import facts, standard_edges


DIRECTIONAL = {"sender", "follower", "citing", "parent", "caller", "payer", "origin", "from", "source", "src", "head"}
LABEL_NAME = re.compile(r"(label|class|target|type|category|topic|group|fraud|is_|flag|status|role|segment)",
                        re.IGNORECASE)
ID_NAME = re.compile(r"(^id$|_id$|^id_|uuid|key$)", re.IGNORECASE)
TABLE_MIN_OVERLAP = 0.5
TABLE_MIN_UNIQUE = 0.95   # a node table has one row per node, so its id column is (nearly) unique
MAX_CLASSES = 50
MAX_LEVELS = 1_000
TEXT_CHARS = 50
UNNAMED_MIN_OVERLAP = 0.5


def column_kind(series: pd.Series) -> tuple[str | None, str | None]:
    """(numeric | categorical | None, reason when None)."""
    values = series.dropna()
    if values.empty:
        return None, "always empty"
    numbers = pd.to_numeric(values, errors="coerce")
    if numbers.notna().mean() >= 0.95:
        if ID_NAME.search(str(series.name)) and values.nunique() >= 0.95 * len(values):
            return None, "looks like an id: unique per row"
        return "numeric", None
    text = values.astype(str)
    if text.str.len().mean() > TEXT_CHARS:
        return None, "free text"
    dates = pd.to_datetime(text.head(500), errors="coerce", format="mixed")
    if dates.notna().mean() >= 0.9:
        return None, "date / time"
    if values.nunique() > MAX_LEVELS:
        return None, f"{values.nunique():,} different values: looks like an id"
    return "categorical", None


def label_candidate(column: str, values: pd.Series, graph_nodes: int) -> dict | None:
    present = values.dropna()
    if present.empty:
        return None
    numbers = pd.to_numeric(present, errors="coerce")
    distinct = present.astype(str).nunique()
    named = bool(LABEL_NAME.search(column))
    if numbers.notna().mean() >= 0.95 and distinct > 20:
        kind, classes = "regression", None
    elif 2 <= distinct <= MAX_CLASSES:
        kind, classes = "classification", int(distinct)
    else:
        return None
    share = round(len(present) / max(graph_nodes, 1), 4)
    reason = ("the name suggests a label; " if named else "") + \
        (f"{classes} classes" if classes else "numeric values") + f", known for {share:.0%} of the nodes"
    return {"column": column, "kind": kind, "classes": classes, "labelled_share": share, "named": named,
            "reason": reason}


def _pairs(frame: pd.DataFrame, kinds: dict[str, str]) -> list[dict]:
    out, seen = [], set()
    for a, b in edge_columns([c for c in frame.columns if kinds.get(c) in EDGE_END_KINDS]):
        out.append({"source": a, "target": b, "overlap": round(id_overlap(frame[a], frame[b]), 4), "named": True})
        seen.add((a, b))
    ids = [c for c in frame.columns if kinds.get(c) in ("identifier", "categorical", "numeric")][:8]
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if (a, b) in seen:
                continue
            share = id_overlap(frame[a], frame[b])
            if share >= UNNAMED_MIN_OVERLAP:
                out.append({"source": a, "target": b, "overlap": round(share, 4), "named": False})
    return sorted(out, key=lambda p: (not p["named"] or p["overlap"] < 0.3, -p["overlap"]))


def _reciprocity(edges: pd.DataFrame) -> float:
    complete = edges.dropna(subset=["source", "target"])
    complete = complete[complete["source"] != complete["target"]]
    if complete.empty:
        return 0.0
    forward = set(zip(complete["source"], complete["target"]))
    back = sum(1 for a, b in forward if (b, a) in forward)
    return round(back / len(forward), 4)


def id_column_ok(values: pd.Series) -> bool:
    """Can this column hold node ids? Counts and measures (repeated small numbers, fractions) cannot."""
    present = values.dropna()
    if present.empty:
        return False
    if pd.api.types.is_float_dtype(present) and not (present == present.round()).all():
        return False
    return present.astype(str).nunique() >= TABLE_MIN_UNIQUE * len(present)


def _node_tables(state, node_ids: set[str]) -> list[dict]:
    found = []
    for info in context.workspace_tables(state):
        if (info.get("size_bytes") or 0) > context.MAX_TABLE_BYTES:
            continue
        try:
            frame = context.read_node_table(info)
        except Exception:  # noqa: BLE001 - an unreadable dataset is simply not a candidate
            continue
        best = None
        for column in frame.columns:
            if not id_column_ok(frame[column]):
                continue
            o = N.overlap(node_ids, frame[column])
            share = max(o["share_of_graph"], o["matched"] / max(o["table_ids"], 1))
            if share >= TABLE_MIN_OVERLAP and (best is None or o["matched"] > best[1]["matched"]):
                best = (column, o)
        if best is None:
            continue
        id_column, o = best
        table, _ = N.keyed(frame, id_column)
        matched = table[table.index.isin(node_ids)]
        features, excluded, labels = {}, {}, []
        for column in matched.columns:
            kind, reason = column_kind(matched[column])
            if kind:
                features[column] = kind
            else:
                excluded[column] = reason
            label = label_candidate(column, matched[column], len(node_ids))
            if label:
                labels.append(label)
        labels.sort(key=lambda l: (not l["named"], -l["labelled_share"]))
        found.append({"dataset_id": info["dataset_id"], "name": info["name"], "version": info["version"],
                      "id_column": id_column, "overlap": o["share_of_graph"], "matched": o["matched"],
                      "table_share": round(o["matched"] / max(o["table_ids"], 1), 4),
                      "feature_columns": features, "excluded": excluded, "labels": labels})
    return sorted(found, key=lambda t: (-t["overlap"], -t["table_share"]))


def analyze(state) -> dict:
    eda = load_profile(state, "eda", None)
    kinds = {c["name"]: c["kind"] for c in eda.get("columns", [])}
    frame = context.load_edges(state)
    pairs = _pairs(frame, kinds)
    out = {"edge_pairs": pairs, "rows": len(frame), "kinds": kinds, "too_many_edges": len(frame) > context.max_edges(),
           "max_edges": context.max_edges()}
    used = {pairs[0]["source"], pairs[0]["target"]} if pairs else set()
    out["weight_options"] = [c for c, k in kinds.items() if k == "numeric" and c not in used]
    out["time_options"] = [c for c, k in kinds.items() if k == "datetime" and c not in used]
    if not pairs:
        out.update(nodes=0, edges=len(frame), reciprocity=0.0, directed_guess=False, facts={}, node_tables=[])
        return out
    best = pairs[0]
    edges = standard_edges(frame, best["source"], best["target"], None, None)
    reciprocity = _reciprocity(edges)
    base = re.sub(r"(_?id|_?node|_?key)$", "", best["source"].lower())
    named_direction = base in DIRECTIONAL or any(base == a for a, _ in EDGE_PAIRS if a in DIRECTIONAL)
    node_ids = set(pd.concat([edges["source"], edges["target"]]).dropna().astype(str))
    out.update(facts=facts(edges, False), nodes=len(node_ids), edges=len(frame), reciprocity=reciprocity,
               directed_guess=bool(named_direction and reciprocity < 0.5),
               node_tables=_node_tables(state, node_ids))
    return out


def fallback(state, evidence: dict) -> GraphProfile:
    return GraphProfile(
        edge_pairs=[EdgePair(**p) for p in evidence["edge_pairs"]], weight_options=evidence["weight_options"],
        time_options=evidence["time_options"], directed_guess=evidence["directed_guess"],
        reciprocity=evidence["reciprocity"], nodes=evidence["nodes"], edges=evidence["edges"],
        node_tables=[NodeTableCandidate(**{**t, "labels": [GraphLabelCandidate(**l) for l in t["labels"]]})
                     for t in evidence["node_tables"]])


def validate(state, evidence: dict, out: GraphProfile):
    if not out.edge_pairs:
        raise ValueError("No pair of columns that could be the two ends of an edge was found (for example "
                         "source / target or sender_id / receiver_id)")
    return out, []


SPEC = AgentSpec(name="graph_profiler", version=1, output_model=GraphProfile, analyze=analyze, fallback=fallback,
                 validate=validate)
