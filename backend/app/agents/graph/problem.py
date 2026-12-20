"""
Graph Problem agent: what to do with the graph (predict a node label, predict new links, or find
communities and important nodes), which columns are the edge, weight and time, whether edges
have a direction, and which node table / label / node features to use.

The LLM sees column names, counts and candidate summaries; never node ids (they may be emails
or user names). The label is never a feature.
"""

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.graph import context
from app.agents.schemas import GraphProblem, NodeTableChoice
from app.agents.tabular.context import output
from app.ml.graph.splits import MIN_LINK_EDGES


WEIGHT_NAMES = ("weight", "amount", "count", "value", "score", "strength", "qty", "quantity")


def analyze(state) -> dict:
    profile = output(state, "graph_profiler")
    ev = context.evidence(state, "graph_profiler")
    return {"edge_pairs": profile["edge_pairs"], "weight_options": profile["weight_options"],
            "time_options": profile["time_options"], "directed_guess": profile["directed_guess"],
            "reciprocity": profile["reciprocity"], "nodes": profile["nodes"], "edges": profile["edges"],
            "node_tables": profile["node_tables"], "user_label": state.target_column,
            "too_many_edges": ev.get("too_many_edges", False)}


def prompt(state, evidence: dict) -> str | None:
    tables = [{"dataset_id": t["dataset_id"], "name": t["name"], "id_column": t["id_column"],
               "overlap": t["overlap"], "feature_columns": t["feature_columns"],
               "labels": [{k: l[k] for k in ("column", "kind", "classes", "labelled_share")} for l in t["labels"]]}
              for t in evidence["node_tables"]]
    facts = {"edge_pairs": evidence["edge_pairs"], "weight_options": evidence["weight_options"],
             "time_options": evidence["time_options"], "reciprocity": evidence["reciprocity"],
             "nodes": evidence["nodes"], "edges": evidence["edges"], "node_tables": tables}
    return f"""You are the Graph Problem agent of an ML platform. The data is an edge list: each row links two
nodes (people, accounts, papers, products...). Decide:
1. task: "node_prediction" (a node table has a label known for some nodes: predict it for the rest),
   "link_prediction" (predict which new links will appear: recommendations), or "insights"
   (no label: find communities and important nodes).
2. source / target: the edge columns (one pair from edge_pairs). weight: a numeric column measuring
   the strength of a link, or null. time: a timestamp column, or null.
3. directed: true when a link has a direction (sender -> receiver, follower -> followee); low
   reciprocity supports that.
4. node_table / label_column / node_features: only for node_prediction (or extra node information):
   a table from node_tables, its label (from its labels) and feature columns (never the label).
{DATA_RULE}

{data_block(facts)}

Reply with ONLY a JSON object:
{{"task": "node_prediction", "source": "col", "target": "col", "weight": null, "time": null, "directed": false,
  "node_table": {{"dataset_id": "id", "id_column": "col"}}, "label_column": "col or null",
  "node_features": ["col"], "reason": "one sentence"}}"""


def _table(evidence: dict, dataset_id: str | None) -> dict | None:
    return next((t for t in evidence["node_tables"] if t["dataset_id"] == dataset_id), None)


def _label(table: dict | None, column: str | None) -> dict | None:
    return next((l for l in (table or {}).get("labels", []) if l["column"] == column), None)


def fallback(state, evidence: dict) -> GraphProblem:
    pair = evidence["edge_pairs"][0]
    weight = next((w for w in evidence["weight_options"] if any(n in w.lower() for n in WEIGHT_NAMES)), None)
    time = evidence["time_options"][0] if evidence["time_options"] else None
    table, label = None, None
    for t in evidence["node_tables"]:
        found = _label(t, evidence["user_label"]) or next((l for l in t["labels"] if l["named"]), None)
        if found:
            table, label = t, found
            break
    if table is None and evidence["node_tables"]:
        table = evidence["node_tables"][0]
    features = [c for c in (table or {}).get("feature_columns", {}) if not label or c != label["column"]]
    task = "node_prediction" if label else "insights"
    reason = (f"'{label['column']}' in {table['name']} is known for {label['labelled_share']:.0%} of the nodes"
              if label else "no node label found: communities and important nodes")
    return GraphProblem(task=task, source=pair["source"], target=pair["target"], weight=weight, time=time,
                        directed=evidence["directed_guess"],
                        node_table=NodeTableChoice(dataset_id=table["dataset_id"], version=table["version"],
                                                   id_column=table["id_column"]) if table else None,
                        label_column=label["column"] if label else None, node_features=features, reason=reason)


def validate(state, evidence: dict, plan: GraphProblem):
    rejected = []
    rules = fallback(state, evidence)
    pairs = {(p["source"], p["target"]) for p in evidence["edge_pairs"]}
    if (plan.source, plan.target) not in pairs:
        rejected.append({"item": {"source": plan.source, "target": plan.target}, "reason": "not a detected edge pair"})
        plan.source, plan.target = rules.source, rules.target
    if plan.weight is not None and plan.weight not in evidence["weight_options"]:
        rejected.append({"item": {"weight": plan.weight}, "reason": "not a numeric column"})
        plan.weight = None
    if plan.time is not None and plan.time not in evidence["time_options"]:
        rejected.append({"item": {"time": plan.time}, "reason": "not a date / time column"})
        plan.time = None
    table = _table(evidence, plan.node_table.dataset_id) if plan.node_table else None
    if plan.node_table and table is None:
        rejected.append({"item": {"node_table": plan.node_table.model_dump()}, "reason": "not a candidate node table"})
        plan.node_table, plan.label_column, plan.node_features = rules.node_table, rules.label_column, \
            rules.node_features
        table = _table(evidence, plan.node_table.dataset_id) if plan.node_table else None
    if plan.node_table and table:
        plan.node_table.id_column, plan.node_table.version = table["id_column"], table["version"]
    if plan.label_column is not None and _label(table, plan.label_column) is None:
        rejected.append({"item": {"label_column": plan.label_column}, "reason": "not a label candidate of the table"})
        plan.label_column = None
    allowed = set((table or {}).get("feature_columns", {}))
    bad = [f for f in plan.node_features if f not in allowed]
    if bad:
        rejected.append({"item": {"node_features": bad}, "reason": "not a usable column of the node table"})
    plan.node_features = [f for f in dict.fromkeys(plan.node_features) if f in allowed]
    if plan.label_column in plan.node_features:
        rejected.append({"item": {"node_features": [plan.label_column]}, "reason": "the label can never be a feature"})
        plan.node_features.remove(plan.label_column)
    if plan.task == "node_prediction" and not plan.label_column:
        rejected.append({"item": {"task": plan.task}, "reason": "node prediction needs a node table with a label"})
        plan.task = rules.task if rules.task != "node_prediction" else "insights"
    if plan.task == "link_prediction" and evidence["edges"] < MIN_LINK_EDGES:
        rejected.append({"item": {"task": plan.task}, "reason": f"link prediction needs {MIN_LINK_EDGES}+ edges"})
        plan.task = "insights"
    return plan, rejected


SPEC = AgentSpec(name="graph_problem", version=1, output_model=GraphProblem, analyze=analyze, prompt=prompt,
                 fallback=fallback, validate=validate)
