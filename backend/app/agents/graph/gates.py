"""
Graph approval gates. Same contract as the other gates: approve, approve with edits, or reject;
an edit passes the same rules as an agent's plan.

    graph_review         task, edge / weight / time columns, direction, node table, label, node features
    graph_prep_plan      self-loops, duplicates (+ weight rule), isolated nodes, largest component
    graph_training_plan  models, metric, time budget
    graph_communities    resolution (how many communities) and their names
"""

import pandas as pd

from app.ml import hyperparams as HP
from app.agents.graph import context
from app.agents.graph.profiler import TABLE_MIN_UNIQUE, column_kind, id_column_ok, label_candidate
from app.agents.tabular import training_support as support
from app.services.remote_gpu import access as remote_access
from app.agents.tabular.context import output
from app.ml.graph import nodes as N
from app.ml.graph.build import node_keys
from app.ml.graph.prep import WEIGHT_RULES
from app.ml.graph.splits import MIN_LINK_EDGES


GATE_NODES = {
    "graph_review": "approve_graph_review",
    "graph_prep_plan": "approve_graph_prep",
    "graph_training_plan": "approve_graph_training",
    "graph_communities": "approve_graph_communities",
}
PLAN_AGENT = {"graph_review": "graph_problem", "graph_prep_plan": "graph_preparation",
              "graph_training_plan": "graph_model_selection", "graph_communities": "graph_community_namer"}
TASKS = ("node_prediction", "link_prediction", "insights")
MAX_NAME = 60


# --- review ----------------------------------------------------------------------------

REVIEW_KEYS = ("task", "source", "target", "weight", "time", "directed", "node_table", "label_column", "node_features")


def _base_review(state) -> dict:
    found = output(state, "graph_problem")
    return {k: found.get(k) for k in REVIEW_KEYS} | {"node_features": list(found.get("node_features") or [])}


def _candidate(state, chosen: dict | None) -> dict | None:
    if not chosen:
        return None
    return next((t for t in context.evidence(state, "graph_profiler").get("node_tables", [])
                 if t["dataset_id"] == chosen.get("dataset_id") and t["id_column"] == chosen.get("id_column")
                 and chosen.get("version") in (None, t["version"])), None)


def _table_facts(state, chosen: dict, plan: dict, errors: list) -> dict | None:
    """Kinds and label options of the chosen node table (from the profiler, or computed for another table)."""
    found = _candidate(state, chosen)
    if found:
        return {"version": found["version"], "features": found["feature_columns"],
                "labels": {l["column"]: l for l in found["labels"]}, "columns": set(found["feature_columns"])
                | set(found["excluded"]) | {l["column"] for l in found["labels"]}}
    info = context.resolve_table(state, chosen.get("dataset_id"), chosen.get("version"))
    if info is None:
        errors.append({"column": "node_table", "reason": "that dataset (or version) is not in this workspace"})
        return None
    frame = context.read_node_table(info)
    id_column = chosen.get("id_column")
    if id_column not in frame.columns:
        errors.append({"column": "node_table", "reason": f"'{id_column}' is not a column of {info['name']}"})
        return None
    if not id_column_ok(frame[id_column]):
        errors.append({"column": "node_table",
                       "reason": f"'{id_column}' cannot be a node id: a node table needs one row per node, but fewer than "
                                 f"{TABLE_MIN_UNIQUE:.0%} of its values are unique (or they are fractions)"})
        return None
    edges = context.load_edges(state)
    ids = set(pd.concat([node_keys(edges[plan["source"]]), node_keys(edges[plan["target"]])]).dropna().astype(str))
    o = N.overlap(ids, frame[id_column])
    if o["matched"] == 0:
        errors.append({"column": "node_table", "reason": f"no value of '{id_column}' matches a node of the graph"})
        return None
    table, _ = N.keyed(frame, id_column)
    matched = table[table.index.isin(ids)]
    features, labels = {}, {}
    for column in matched.columns:
        kind, _ = column_kind(matched[column])
        if kind:
            features[column] = kind
        label = label_candidate(column, matched[column], len(ids))
        if label:
            labels[column] = label
    return {"version": info["version"], "features": features, "labels": labels, "columns": set(matched.columns)}


def _check_review(state, plan: dict) -> tuple[dict, list[dict]]:
    errors = []
    profile = output(state, "graph_profiler")
    ev = context.evidence(state, "graph_profiler")
    columns = set((ev.get("kinds") or {}).keys())
    if plan["task"] not in TASKS:
        errors.append({"column": "task", "reason": f"task must be one of {list(TASKS)}"})
    for key in ("source", "target"):
        if plan.get(key) not in columns:
            errors.append({"column": key, "reason": f"'{plan.get(key)}' is not a column of this dataset"})
    if plan.get("source") == plan.get("target"):
        errors.append({"column": "target", "reason": "source and target must be different columns"})
    if plan.get("weight") and plan["weight"] not in profile["weight_options"]:
        errors.append({"column": "weight", "reason": f"'{plan['weight']}' is not a numeric column"})
    if plan.get("time") and plan["time"] not in profile["time_options"]:
        errors.append({"column": "time", "reason": f"'{plan['time']}' is not a date / time column"})
    plan["weight"], plan["time"] = plan.get("weight") or None, plan.get("time") or None
    plan["directed"] = bool(plan.get("directed"))
    if ev.get("too_many_edges"):
        errors.append({"column": "edges", "reason": f"{profile['edges']:,} edges: this server handles up to "
                                                    f"{ev.get('max_edges'):,} (GRAPH_MAX_EDGES)"})
    chosen = plan.get("node_table") or None
    facts = None
    if chosen and not errors:
        facts = _table_facts(state, chosen, plan, errors)
    if facts:
        plan["node_table"] = {"dataset_id": chosen["dataset_id"], "version": facts["version"],
                              "id_column": chosen["id_column"]}
    else:
        plan["node_table"] = None if not chosen else chosen
    label = plan.get("label_column") or None
    kinds = (facts or {}).get("features", {})
    features = list(dict.fromkeys(plan.get("node_features") or []))
    if label is not None:
        if facts is None:
            errors.append({"column": "label_column", "reason": "a label needs a node table"})
        elif label not in facts["labels"]:
            errors.append({"column": "label_column", "reason": f"'{label}' cannot be a label (2-50 classes or a "
                                                               "numeric value known for some nodes)"})
        if label in features:
            errors.append({"column": label, "reason": "the label can never be a node feature (that would leak "
                                                      "the answer)"})
    for name in features:
        if name not in kinds and name != label:
            errors.append({"column": name, "reason": f"'{name}' cannot be a node feature"})
    plan["label_column"], plan["node_features"] = label, features
    plan["feature_kinds"] = {f: kinds[f] for f in features if f in kinds}
    if plan["task"] == "node_prediction":
        if label is None:
            errors.append({"column": "task", "reason": "node prediction needs a node table with a label"})
        else:
            kind = (facts or {}).get("labels", {}).get(label, {}).get("kind", "classification")
            plan["graph_task"] = context.TASK_OF_LABEL[kind]
    elif plan["task"] == "link_prediction":
        plan["graph_task"] = "link_prediction"
        if profile["edges"] < MIN_LINK_EDGES:
            errors.append({"column": "task", "reason": f"link prediction needs at least {MIN_LINK_EDGES} edges"})
    else:
        plan["graph_task"] = "insights"
    plan.setdefault("graph_task", "insights")
    return plan, errors


def proposed_review(state) -> dict:
    return _check_review(state, _base_review(state))[0]


def review_payload(state) -> dict:
    profile = output(state, "graph_profiler")
    ev = context.evidence(state, "graph_profiler")
    return {"message": "Confirm what to do with the graph and which columns hold the edges",
            "tasks": list(TASKS), "edge_pairs": profile["edge_pairs"], "weight_options": profile["weight_options"],
            "time_options": profile["time_options"], "directed_guess": profile["directed_guess"],
            "reciprocity": profile["reciprocity"], "nodes": profile["nodes"], "edges": profile["edges"],
            "node_tables": profile["node_tables"], "facts": ev.get("facts", {}),
            "too_many_edges": ev.get("too_many_edges", False), "min_link_edges": MIN_LINK_EDGES,
            "agent_reason": output(state, "graph_problem").get("reason")}


def validate_review(state, edits: dict | None) -> tuple[dict, list[dict]]:
    plan = {**_base_review(state), **{k: v for k, v in (edits or {}).items() if k in REVIEW_KEYS}}
    return _check_review(state, plan)


# --- preparation -----------------------------------------------------------------------

PREP_KEYS = ("remove_self_loops", "merge_duplicates", "weight_rule", "keep_isolated", "largest_component_only")


def proposed_prep(state) -> dict:
    plan = output(state, "graph_preparation")
    return {k: plan.get(k) for k in PREP_KEYS}


def prep_payload(state) -> dict:
    return {"facts": context.evidence(state, "graph_preparation"), "weight_rules": list(WEIGHT_RULES),
            "agent_reason": output(state, "graph_preparation").get("reason")}


def validate_prep(state, edits: dict | None) -> tuple[dict, list[dict]]:
    plan = {**proposed_prep(state), **{k: v for k, v in (edits or {}).items() if k in PREP_KEYS and v is not None}}
    errors = []
    for key in ("remove_self_loops", "merge_duplicates", "keep_isolated", "largest_component_only"):
        if not isinstance(plan[key], bool):
            errors.append({"column": key, "reason": "must be true or false"})
    if plan["weight_rule"] not in WEIGHT_RULES:
        errors.append({"column": "weight_rule", "reason": f"must be one of {list(WEIGHT_RULES)}"})
    facts = context.evidence(state, "graph_preparation")
    if context.graph_task(state) == "link_prediction" and facts.get("duplicates") and not plan["merge_duplicates"]:
        errors.append({"column": "merge_duplicates", "reason": "repeated edges must be merged for link prediction, "
                                                               "or the same link could be in training and test"})
    return plan, errors


# --- training --------------------------------------------------------------------------

def _selection(state) -> tuple[dict, dict]:
    return output(state, "graph_model_selection"), context.evidence(state, "graph_model_selection")


REMOTE_SUGGEST_SECONDS = 300     # suggest the remote GPU when the CPU estimate is longer than this
WHERE = ("cpu", "kaggle")


def proposed_training(state) -> dict:
    out, evidence = _selection(state)
    return {"models": [m["algorithm"] for m in out.get("models", [])],
            "metric": out.get("metric") or evidence.get("default_metric"),
            "budget_minutes": support.DEFAULT_BUDGET_MINUTES, "where": {}, "remote_consent": False,
            "hyperparams": {}}


def _remote_payload(evidence: dict, enabled: bool) -> dict:
    gnns = [s for s in evidence.get("shortlist", []) if s["kind"] == "gnn" and not s["unavailable"]]
    return {"provider": "kaggle", "label": "Kaggle GPU", "workspace_enabled": enabled,
            "capable": [s["algorithm"] for s in gnns],
            "suggested": [s["algorithm"] for s in gnns if (s.get("estimate_seconds") or 0) > REMOTE_SUGGEST_SECONDS],
            "note": "Runs on your own Kaggle account (free GPU quota, about 30 hours a week). Only the training "
                    "part of the data is uploaded, to a private dataset that is deleted after the run; node ids "
                    "are replaced by row numbers. The returned model is scored here on data Kaggle never sees.",
            "off_reason": None if enabled else remote_access.REMOTE_OFF}


def training_payload(state) -> dict:
    out, evidence = _selection(state)
    chosen = {m["algorithm"]: m.get("reason") for m in out.get("models", [])}
    options = []
    for item in evidence.get("shortlist", []):
        warning = item["unavailable"] or (f"{item['excluded_reason']}; it may not finish within the time budget"
                                          if item["excluded_reason"] else None)
        options.append({**item, "selected": item["algorithm"] in chosen, "agent_reason": chosen.get(item["algorithm"]),
                        "warning": warning, "disabled": bool(item["unavailable"])})
    return {**proposed_training(state), "problem_type": evidence.get("problem_type"), "profile": evidence.get("profile"),
            "selection_reason": out.get("reason"),
            "model_options": HP.with_specs(options, "graph", evidence.get("problem_type")), "metrics": evidence.get("metrics", []),
            "budget_range": [support.MIN_BUDGET_MINUTES, support.MAX_BUDGET_MINUTES],
            "notes": evidence.get("notes", []), "remote": _remote_payload(evidence, remote_access.workspace_allows(state))}


def _validate_where(state, plan: dict, shortlist: dict, errors: list) -> None:
    where = plan.get("where") or {}
    if not isinstance(where, dict):
        errors.append({"column": "where", "reason": "where must map a model to 'cpu' or 'kaggle'"})
        plan["where"] = {}
        return
    clean = {}
    for key, value in where.items():
        if value not in WHERE:
            errors.append({"column": f"where.{key}", "reason": "must be 'cpu' or 'kaggle'"})
        elif key not in plan["models"]:
            continue                                   # a model that was unticked: ignore its choice
        elif value == "kaggle" and (shortlist.get(key) or {}).get("kind") != "gnn":
            errors.append({"column": f"where.{key}", "reason": "only graph neural networks can run on a remote GPU"})
        elif value == "kaggle":
            clean[key] = "kaggle"
    plan["where"] = clean
    consent = plan.get("remote_consent") is True
    plan["remote_consent"] = consent and bool(clean)
    if clean and not consent:
        errors.append({"column": "remote_consent",
                       "reason": "tick the box that allows uploading the training data to your Kaggle account"})
    if clean and not remote_access.workspace_allows(state):
        errors.append({"column": "where", "reason": remote_access.REMOTE_OFF})


def validate_training(state, edits: dict | None) -> tuple[dict, list[dict]]:
    keys = ("models", "metric", "budget_minutes", "where", "remote_consent", "hyperparams")
    plan = {**proposed_training(state), **{k: v for k, v in (edits or {}).items() if k in keys and v is not None}}
    _, evidence = _selection(state)
    shortlist = {s["algorithm"]: s for s in evidence.get("shortlist", [])}
    errors = []
    models = list(dict.fromkeys(plan["models"] or []))
    if not models:
        errors.append({"column": "models", "reason": "choose at least one model"})
    for key in models:
        if key not in shortlist:
            errors.append({"column": key, "reason": f"'{key}' is not a model for this graph task"})
        elif shortlist[key]["unavailable"]:
            errors.append({"column": key, "reason": f"{shortlist[key]['label']} cannot run: "
                                                    f"{shortlist[key]['unavailable']}"})
    plan["models"] = models
    if plan["metric"] not in evidence.get("metrics", []):
        errors.append({"column": "metric", "reason": f"metric must be one of {evidence.get('metrics', [])}"})
    budget = plan["budget_minutes"]
    if not isinstance(budget, (int, float)) or isinstance(budget, bool) or \
            not support.MIN_BUDGET_MINUTES <= budget <= support.MAX_BUDGET_MINUTES:
        errors.append({"column": "budget_minutes",
                       "reason": f"budget must be {support.MIN_BUDGET_MINUTES}-{support.MAX_BUDGET_MINUTES} minutes"})
    _validate_where(state, plan, shortlist, errors)
    HP.check_plan(plan, "graph", evidence.get("problem_type"), {k: s["label"] for k, s in shortlist.items()}, errors)
    return plan, errors


def uses_remote(plan: dict) -> bool:
    return any(v == "kaggle" for v in (plan.get("where") or {}).values())


# --- communities -----------------------------------------------------------------------

def _insights(state) -> dict:
    return output(state, "graph_insights")


def proposed_communities(state) -> dict:
    found = _insights(state)
    names = {str(n["community"]): n["name"] for n in output(state, "graph_community_namer").get("names", [])}
    return {"resolution": found["suggested_resolution"], "names": names}


def communities_payload(state) -> dict:
    found = _insights(state)
    return {"message": "Choose how finely to split the graph into communities, and name them", **found,
            "ai_names": proposed_communities(state)["names"],
            "note": "Modularity (0 to 1) says how cleanly the groups separate. It is not accuracy."}


def validate_communities(state, edits: dict | None) -> tuple[dict, list[dict]]:
    proposed = proposed_communities(state)
    edits = {k: v for k, v in (edits or {}).items() if k in ("resolution", "names") and v is not None}
    plan = {**proposed, **edits}
    found = _insights(state)
    options = {float(o["resolution"]): o for o in found["scan"]}
    errors = []
    try:
        resolution = float(plan["resolution"])
    except (TypeError, ValueError):
        resolution = None
    if resolution not in options:
        return plan, [{"column": "resolution", "reason": f"resolution must be one of {sorted(options)}"}]
    if resolution != float(proposed["resolution"]) and "names" not in edits:
        plan["names"] = {}  # the AI names belong to the suggested split; other splits start with default names
    count = options[resolution]["communities"]
    names = {}
    for key, name in (plan.get("names") or {}).items():
        if not str(key).isdigit() or int(key) >= count:
            errors.append({"column": f"names.{key}", "reason": f"there are {count} communities (0-{count - 1})"})
            continue
        clean = " ".join(str(name).split())[:MAX_NAME]
        if clean:
            names[str(int(key))] = clean
    plan["resolution"], plan["names"] = resolution, names
    return plan, errors


# --- dispatch --------------------------------------------------------------------------

_KINDS = {
    "graph_review": (proposed_review, review_payload, validate_review),
    "graph_prep_plan": (proposed_prep, prep_payload, validate_prep),
    "graph_training_plan": (proposed_training, training_payload, validate_training),
    "graph_communities": (proposed_communities, communities_payload, validate_communities),
}


def proposed_plan(kind: str, state) -> dict:
    return _KINDS[kind][0](state)


def payload(kind: str, state) -> dict:
    body = _KINDS[kind][1](state)
    plan_agent = state.agents.get(PLAN_AGENT[kind]) or {}
    return {"type": "approval", "kind": kind, "plan_source": plan_agent.get("source"),
            "target_column": (state.review or {}).get("label_column"), "proposed": proposed_plan(kind, state), **body}


def validate_edit(kind: str, state, edits: dict | None):
    return _KINDS[kind][2](state, edits)
