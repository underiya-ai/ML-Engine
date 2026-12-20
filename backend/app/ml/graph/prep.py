"""
Edge preparation (the approved plan, deterministic). The original table is never changed: the
result is a new version "graph_prepared" with columns source, target, weight (+ time).

Missing ends are always dropped (an edge needs two nodes). Duplicates are merged before any
split, so the same relationship can never be in both training and test.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.ml.graph.build import node_keys


WEIGHT_RULES = ("sum", "max", "count")


@dataclass
class PrepPlan:
    remove_self_loops: bool = True
    merge_duplicates: bool = True
    weight_rule: str = "sum"
    keep_isolated: bool = True
    largest_component_only: bool = False


def standard_edges(frame: pd.DataFrame, source: str, target: str, weight: str | None, time: str | None) -> pd.DataFrame:
    out = pd.DataFrame({"source": node_keys(frame[source]), "target": node_keys(frame[target])})
    out["weight"] = pd.to_numeric(frame[weight], errors="coerce") if weight else 1.0
    if time:
        out["time"] = pd.to_datetime(frame[time], errors="coerce", format="mixed", utc=True)
    return out


def facts(frame: pd.DataFrame, directed: bool) -> dict:
    """Counts the plan is based on (standard columns)."""
    complete = frame.dropna(subset=["source", "target"])
    loops = int((complete["source"] == complete["target"]).sum())
    pairs = _pair_keys(complete, directed)
    return {"edges": len(frame), "missing_ends": int(len(frame) - len(complete)), "self_loops": loops,
            "duplicates": int(pairs.duplicated().sum()),
            "nodes": int(pd.unique(pd.concat([complete["source"], complete["target"]])).size),
            "bad_weights": int(frame["weight"].isna().sum()) if "weight" in frame else 0}


def _pair_keys(edges: pd.DataFrame, directed: bool) -> pd.Series:
    a, b = edges["source"].astype(str), edges["target"].astype(str)
    if not directed:
        a, b = a.where(a <= b, b), b.where(a <= b, a)
    return a + "\x1f" + b


def prepare(frame: pd.DataFrame, plan: PrepPlan, directed: bool) -> tuple[pd.DataFrame, dict]:
    """frame: standard columns. Returns the prepared edges and a report of every change."""
    report = {"edges_in": len(frame)}
    edges = frame.dropna(subset=["source", "target"]).copy()
    report["missing_ends_dropped"] = report["edges_in"] - len(edges)
    edges["weight"] = edges["weight"].fillna(1.0).clip(lower=0)
    if plan.remove_self_loops:
        loops = edges["source"] == edges["target"]
        report["self_loops_removed"] = int(loops.sum())
        edges = edges[~loops]
    if plan.merge_duplicates:
        if not directed:  # one spelling per pair: a-b and b-a are the same relationship
            swap = edges["source"].astype(str) > edges["target"].astype(str)
            edges.loc[swap, ["source", "target"]] = edges.loc[swap, ["target", "source"]].to_numpy()
        before = len(edges)
        agg = {"weight": {"sum": "sum", "max": "max", "count": "size"}[plan.weight_rule]}
        if "time" in edges:
            agg["time"] = "min"  # when the relationship first appeared (time split uses it)
        edges = edges.groupby(["source", "target"], as_index=False, sort=False).agg(agg)
        report["duplicates_merged"] = before - len(edges)
    if plan.largest_component_only and len(edges):
        from app.ml.graph.build import components, from_edges

        g = from_edges(edges, directed=directed)
        labels = components(g)
        biggest = np.bincount(labels).argmax()
        keep_nodes = set(g.nodes[labels == biggest])
        inside = edges["source"].isin(keep_nodes) & edges["target"].isin(keep_nodes)
        report["outside_largest_component"] = {"edges": int((~inside).sum()),
                                               "nodes": int(g.n - len(keep_nodes))}
        edges = edges[inside]
    edges = edges.reset_index(drop=True)
    report["edges_out"] = len(edges)
    report["nodes_out"] = int(pd.unique(pd.concat([edges["source"], edges["target"]])).size) if len(edges) else 0
    return edges, report
