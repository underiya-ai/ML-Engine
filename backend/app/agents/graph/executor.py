"""
Graph preparation executor (deterministic): applies the approved plan and writes the new dataset
version "graph_prepared" (source, target, weight, time). Also reports the graph's shape and how
the node table joined.
"""

import numpy as np

from app.agents.base import step_run
from app.agents.graph import context
from app.core.json_utils import to_jsonable
from app.jobs import events
from app.ml.graph import build, nodes as N
from app.ml.graph.prep import prepare, standard_edges
from app.services.tabular_io import write_table


DEGREE_BINS = (0, 1, 2, 3, 5, 10, 20, 50, 100, 1_000, 10_000, np.inf)


def degree_histogram(degree: np.ndarray) -> list[dict]:
    counts, _ = np.histogram(degree, bins=DEGREE_BINS)
    out = []
    for low, high, count in zip(DEGREE_BINS[:-1], DEGREE_BINS[1:], counts):
        label = f"{int(low)}" if high - low == 1 else (f"{int(low)}+" if not np.isfinite(high) else
                                                        f"{int(low)}-{int(high) - 1}")
        out.append({"bin": label, "nodes": int(count)})
    return out


def stats(g: build.Graph) -> dict:
    adj = g.adjacency()
    degree = np.asarray(adj.sum(axis=1)).ravel()
    labels = build.components(g) if g.n else np.array([0])
    sizes = np.bincount(labels) if g.n else np.array([0])
    pairs = g.n * (g.n - 1) / (1 if g.directed else 2)
    return {"nodes": g.n, "edges": g.m, "directed": g.directed, "density": round(g.m / pairs, 6) if pairs else 0,
            "components": int(len(sizes)), "largest_component_share": round(float(sizes.max() / max(g.n, 1)), 4),
            "isolated_nodes": int((degree == 0).sum()), "mean_degree": round(float(degree.mean()), 3) if g.n else 0,
            "max_degree": int(degree.max()) if g.n else 0, "degree_histogram": degree_histogram(degree),
            "weighted": bool(np.any(g.weight != 1.0)), "timed": g.time is not None}


def graph_prep_executor(state) -> dict:
    review = context.choice(state)
    plan = context.prep_plan(state)
    with step_run("graph_prep_executor", state) as step:
        frame = context.load_edges(state)
        edges = standard_edges(frame, review["source"], review["target"], review.get("weight"), review.get("time"))
        prepared, report = prepare(edges, plan, bool(review.get("directed")))
        if len(prepared) < 2:
            raise ValueError(f"Only {len(prepared)} edge(s) are left after preparation: nothing to learn from")
        path = write_table(prepared, context.output_dir(state), context.PREPARED_STAGE)
        table, keyed_report, info = context.node_table(state)
        g = context.graph(state, prepared, table)
        report.update({"graph": stats(g), "plan": vars(plan), "columns": list(prepared.columns)})
        if table is not None:
            report["node_table"] = {"dataset_id": info["dataset_id"], "name": info["name"],
                                    "version": info["version"], "version_id": info["version_id"],
                                    **N.join_report(table, g.nodes, keyed_report)}
        events.emit_for(state, f"Graph prepared: {g.n:,} nodes, {g.m:,} edges "
                               f"({report.get('duplicates_merged', 0):,} duplicates merged, "
                               f"{report.get('self_loops_removed', 0):,} self-loops removed)",
                        step="graph_prep_executor")
        step.output = {k: v for k, v in report.items() if k != "graph"} | {"nodes": g.n, "edges": g.m}
    return {"artifacts": {context.PREPARED_STAGE: {"path": str(path), "report": to_jsonable(report)}}}
