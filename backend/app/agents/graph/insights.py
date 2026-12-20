"""
Graph insights (no label): communities at several resolutions (modularity measured for each),
important nodes (PageRank), and bridges (nodes whose links spread over many communities).

graph_insights        rules: the scan, cards per community, a suggested resolution
graph_insight_output  the approved resolution and names: new version "graph_nodes"
Modularity says how cleanly the groups separate. It is not accuracy, and the UI says so.
"""

import numpy as np
import pandas as pd

from app.agents.base import step_run
from app.agents.graph import context
from app.core.json_utils import to_jsonable
from app.jobs import events
from app.ml.graph import communities as C, features as F, layout, nodes as N
from app.services.tabular_io import write_table


TOP_NODES = 5
TRAITS = 3
MIN_LIFT = 1.5
TOP_BRIDGES = 10


def _inputs(state):
    table, _, _ = context.node_table(state)
    g = context.graph(state, table=table)
    G = g.to_networkx()
    review = context.choice(state)
    features = review.get("node_features") or []
    attrs = N.align(table[features], g.nodes) if table is not None and features else None
    return g, G, attrs


def traits(attrs: pd.DataFrame | None, members: np.ndarray) -> list[dict]:
    """What makes a community different from the whole graph (node-table aggregates, no ids)."""
    if attrs is None or len(members) == 0:
        return []
    found = []
    inside = attrs.iloc[members]
    for column in attrs.columns:
        values = attrs[column]
        numbers = pd.to_numeric(values, errors="coerce")
        if numbers.notna().mean() >= 0.95 and values.notna().any():
            overall, here = float(numbers.mean()), float(pd.to_numeric(inside[column], errors="coerce").mean())
            spread = float(numbers.std() or 0)
            if spread > 0 and np.isfinite(here) and abs(here - overall) / spread >= 0.5:
                found.append({"column": column, "direction": "high" if here > overall else "low",
                              "text": f"{column} {'higher' if here > overall else 'lower'} than usual "
                                      f"(mean {here:.3g} vs {overall:.3g})",
                              "strength": abs(here - overall) / spread})
            continue
        share_all = values.astype(str).where(values.notna()).value_counts(normalize=True)
        share_in = inside[column].astype(str).where(inside[column].notna()).value_counts(normalize=True)
        if share_in.empty:
            continue
        value = share_in.index[0]
        lift = share_in.iloc[0] / max(share_all.get(value, 0), 1e-9)
        if lift >= MIN_LIFT and share_in.iloc[0] >= 0.3:
            found.append({"column": column, "value": str(value),
                          "text": f"{column} = {value} ({share_in.iloc[0]:.0%} vs {share_all.get(value, 0):.0%} overall)",
                          "strength": float(lift)})
    return sorted(found, key=lambda t: -t["strength"])[:TRAITS]


def cards(g, labels: np.ndarray, pagerank: np.ndarray, attrs, with_details: bool = True) -> list[dict]:
    adj = g.adjacency()
    coo = adj.tocoo()
    same = labels[coo.row] == labels[coo.col]
    internal = np.bincount(labels[coo.row][same], minlength=labels.max() + 1)
    total = np.bincount(labels[coo.row], minlength=labels.max() + 1)
    out = []
    for c in range(int(labels.max()) + 1):
        members = np.flatnonzero(labels == c)
        card = {"community": c, "size": int(len(members)),
                "internal_share": round(float(internal[c] / total[c]), 4) if total[c] else 0.0,
                "default_name": f"Community {c + 1}"}
        if with_details:
            found = traits(attrs, members)
            if found:
                first = found[0]
                name = f"{first['column']} = {first['value']}" if "value" in first else \
                    f"{first['direction'].capitalize()} {first['column']}"
                card["default_name"] = name[:60]
            card["traits"] = [t["text"] for t in found]
            top = members[np.argsort(-pagerank[members], kind="stable")[:TOP_NODES]]
            card["top_nodes"] = [str(g.nodes[i]) for i in top]
        out.append(card)
    return out


def bridges(adj, labels: np.ndarray) -> np.ndarray:
    """Participation: 1 - sum over communities of (links into it / all links)^2. 0 = all links in one group."""
    coo = adj.tocoo()
    k = np.asarray(adj.sum(axis=1)).ravel()
    counts = pd.DataFrame({"u": coo.row, "c": labels[coo.col]}).value_counts().reset_index(name="n")
    counts["share2"] = (counts["n"] / k[counts["u"]]) ** 2
    participation = 1 - counts.groupby("u")["share2"].sum()
    out = np.zeros(adj.shape[0])
    out[participation.index.to_numpy()] = participation.to_numpy()
    return out


def graph_insights(state) -> dict:
    with step_run("graph_insights", state) as step:
        g, G, attrs = _inputs(state)
        seed = context.seed(state)
        options = C.scan(g, seed, G=G)
        suggested = C.suggest(options)
        pagerank = F.pagerank(g) * g.n
        by_resolution = {}
        for option in options:
            detailed = option["resolution"] == suggested
            by_resolution[str(option["resolution"])] = cards(g, option["labels"], pagerank, attrs, detailed)
        scan = [{k: v for k, v in o.items() if k != "labels"} for o in options]
        best = next(o for o in scan if o["resolution"] == suggested)
        out = {"scan": scan, "suggested_resolution": suggested, "by_resolution": by_resolution, "nodes": g.n,
               "edges": g.m, "has_node_table": attrs is not None}
        events.emit_for(state, f"Communities: tried {len(scan)} resolutions, suggested {suggested} "
                               f"({best['communities']} communities, modularity {best['modularity']})",
                        step="graph_insights")
        step.output = {"scan": scan, "suggested_resolution": suggested}
    return {"agents": {"graph_insights": {"source": "rules", "output": to_jsonable(out)}}}


def graph_insight_output(state) -> dict:
    approved = context._approved(state, "graph_communities")
    resolution = float(approved["resolution"])
    names = {int(c): n for c, n in (approved.get("names") or {}).items()}
    with step_run("graph_insight_output", state) as step:
        g, G, attrs = _inputs(state)
        seed = context.seed(state)
        labels, modularity = C.louvain(G, g.n, resolution, seed)
        structural, info = F.structural(g, seed, labels, G=G)
        pagerank = structural["pagerank"].to_numpy()
        found = cards(g, labels, pagerank, attrs)
        for card in found:
            card["name"] = names.get(card["community"], card["default_name"])
        participation = bridges(g.adjacency(), labels)
        out = pd.DataFrame({"node": g.nodes.astype(str)})
        for column in ("degree", "in_degree", "out_degree", "weighted_degree", "pagerank", "clustering",
                       "core_number", "betweenness"):
            if column in structural:
                out[column] = np.round(structural[column].to_numpy(dtype=float), 6)
        out["community"] = labels
        out["community_name"] = [names.get(int(c), found[int(c)]["default_name"]) for c in labels]
        out["bridge_score"] = np.round(participation, 4)
        path = write_table(out, context.output_dir(state), context.NODES_STAGE)
        top = np.argsort(-pagerank, kind="stable")[:10]
        bridge_rank = np.argsort(-participation * np.log1p(structural["degree"].to_numpy()), kind="stable")
        picture = layout.picture(g, pagerank, labels, seed)
        findings = {
            "task": "insights", "resolution": resolution, "modularity": round(modularity, 4),
            "communities": found, "nodes": g.n, "edges": g.m,
            "important_nodes": [{"node": str(g.nodes[i]), "pagerank": round(float(pagerank[i]), 4),
                                 "degree": int(structural["degree"].iloc[i]),
                                 "community": out["community_name"].iloc[i]} for i in top],
            "bridges": [{"node": str(g.nodes[i]), "bridge_score": round(float(participation[i]), 4),
                         "degree": int(structural["degree"].iloc[i])} for i in bridge_rank[:TOP_BRIDGES]
                        if participation[i] > 0],
            "picture": picture, "notes": info["notes"],
            "prepared": (state.artifacts.get(context.PREPARED_STAGE) or {}).get("report"),
            "modularity_note": "Modularity (0 to 1) says how cleanly the groups separate. It is not accuracy: "
                               "there is no right answer to compare with.",
        }
        report = {"rows": len(out), "communities": len(found), "modularity": round(modularity, 4),
                  "columns_added": [c for c in out.columns if c != "node"]}
        summary = {"metric": "modularity", "lower_is_better": False, "problem_type": "graph_insights",
                   "leaderboard": [], "best": None, "importance": [], "notes": info["notes"],
                   "excluded_columns": {}, "new_features": [], "classes": None, "graph": findings}
        step.output = {"resolution": resolution, "communities": len(found), "modularity": round(modularity, 4)}
    return {"evaluation": to_jsonable(summary),
            "artifacts": to_jsonable({context.NODES_STAGE: {"path": str(path), "report": report}})}
