"""
Graph Preparation agent: self-loops, duplicate edges (merged, with a weight rule), isolated nodes
from the node table, and whether to keep only the largest connected component. The executor
applies the approved plan; the original edge table is never changed.
"""

import numpy as np

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.graph import context
from app.agents.schemas import GraphPrepPlan
from app.ml.graph import build, nodes as N
from app.ml.graph.prep import facts, standard_edges


def analyze(state) -> dict:
    review = context.choice(state)
    frame = context.load_edges(state)
    edges = standard_edges(frame, review["source"], review["target"], review.get("weight"), review.get("time"))
    found = facts(edges, bool(review.get("directed")))
    complete = edges.dropna(subset=["source", "target"])
    g = build.from_edges(complete, directed=bool(review.get("directed")))
    labels = build.components(g)
    sizes = np.bincount(labels) if g.n else np.array([0])
    isolated = 0
    if review.get("node_table"):
        table, _, _ = context.node_table(state)
        isolated = int((~table.index.isin(set(g.nodes))).sum())
    return {**found, "components": int(len(sizes)), "largest_component_share": round(float(sizes.max() / max(g.n, 1)), 4),
            "isolated_in_node_table": isolated, "has_weight": bool(review.get("weight")),
            "task": review["graph_task"]}


def prompt(state, evidence: dict) -> str | None:
    if not (evidence["self_loops"] or evidence["duplicates"] or evidence["components"] > 1
            or evidence["isolated_in_node_table"]):
        return None  # nothing to decide: the defaults fit
    return f"""You are the Graph Preparation agent of an ML platform. Choose how to clean the edge list:
- remove_self_loops: drop edges from a node to itself (usually yes).
- merge_duplicates: merge repeated edges between the same two nodes into one (usually yes; required so the
  same link is never in both training and test). weight_rule: "sum" / "max" of the weight, or "count"
  (number of repeats) when there is no weight column.
- keep_isolated: keep node-table nodes that have no edge (useful for node prediction, they still have
  attributes).
- largest_component_only: keep only the biggest connected part (only when the rest is tiny noise).
{DATA_RULE}

{data_block(evidence)}

Reply with ONLY a JSON object:
{{"remove_self_loops": true, "merge_duplicates": true, "weight_rule": "sum", "keep_isolated": true,
  "largest_component_only": false, "reason": "one sentence"}}"""


def fallback(state, evidence: dict) -> GraphPrepPlan:
    rule = "sum" if evidence["has_weight"] else "count"
    reasons = []
    if evidence["self_loops"]:
        reasons.append(f"drop {evidence['self_loops']:,} self-loops")
    if evidence["duplicates"]:
        reasons.append(f"merge {evidence['duplicates']:,} repeated edges ({rule})")
    return GraphPrepPlan(weight_rule=rule, keep_isolated=evidence["task"] != "link_prediction",
                         reason="; ".join(reasons) or "the edge list is already clean")


def validate(state, evidence: dict, plan: GraphPrepPlan):
    rejected = []
    if not plan.merge_duplicates and evidence["task"] == "link_prediction" and evidence["duplicates"]:
        rejected.append({"item": {"merge_duplicates": False},
                         "reason": "repeated edges must be merged for link prediction (no link in train and test)"})
        plan.merge_duplicates = True
    if plan.weight_rule != "count" and not evidence["has_weight"]:
        plan.weight_rule = "count"
    return plan, rejected


SPEC = AgentSpec(name="graph_preparation", version=1, output_model=GraphPrepPlan, analyze=analyze, prompt=prompt,
                 fallback=fallback, validate=validate)
