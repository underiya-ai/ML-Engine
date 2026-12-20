"""
Graph Model Selection: a rules shortlist for the task and graph size (with a time estimate), and
an LLM choice inside it. The user decides at the training approval and may still pick a left-out
model (with a warning), but never one that cannot run (e.g. GNNs without PyTorch).
"""

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.graph import context
from app.agents.schemas import ModelChoice, ModelSelection
from app.core.config import get_settings
from app.ml.graph import gnn
from app.ml.graph.models import for_task
from app.ml.graph.train import METRICS


# rough seconds per 100k edges (whole training, all folds / epochs)
SECONDS_PER_100K = {"baseline": 2, "heuristic": 2, "features": 20, "gnn": 60}
SLOW_FOREST_EDGES = 1_000_000


def _estimate(kind: str, edges: int) -> float:
    return round(max(SECONDS_PER_100K[kind] * edges / 100_000, 1), 1)


def analyze(state) -> dict:
    task = context.graph_task(state)
    report = (state.artifacts.get(context.PREPARED_STAGE) or {}).get("report") or {}
    shape = report.get("graph") or {}
    edges, nodes = int(shape.get("edges") or 0), int(shape.get("nodes") or 0)
    torch_missing = gnn.available()
    gnn_max = get_settings().graph_gnn_max_edges
    shortlist = []
    for algo in for_task(task):
        unavailable, excluded = None, None
        if algo.kind == "gnn" and torch_missing:
            unavailable = torch_missing
        elif algo.kind == "gnn" and edges > gnn_max:
            excluded = f"{edges:,} edges (GNNs are suggested up to {gnn_max:,} on CPU)"
        elif algo.key in ("graph_random_forest",) and edges > SLOW_FOREST_EDGES:
            excluded = f"slow on {edges:,} edges"
        elif algo.key == "graph_preferential_attachment":
            excluded = "usually weak; kept as an extra reference only"
        shortlist.append({"algorithm": algo.key, "label": algo.label, "family": algo.family, "kind": algo.kind,
                          "suggested": not unavailable and not excluded, "unavailable": unavailable,
                          "excluded_reason": excluded, "reasons": [algo.note],
                          "estimate_seconds": _estimate(algo.kind, edges), "tunable": algo.tunable})
    metrics = list(METRICS[task])
    notes = []
    if task == "link_prediction":
        notes.append("Models are compared on held-out edges that were removed from the graph before training; "
                     "a model only wins if it beats the no-training scores (Adamic-Adar, common neighbours)")
    else:
        notes.append("Label propagation is the no-training baseline; GNNs are scored on 20% of the training nodes")
    return {"problem_type": task, "shortlist": shortlist, "metrics": metrics, "default_metric": metrics[0],
            "edges": edges, "nodes": nodes, "notes": notes,
            "profile": {"level": "graph", "signals": {"nodes": nodes, "edges": edges, "task": task},
                        "reasons": [f"{nodes:,} nodes", f"{edges:,} edges", task.replace("_", " ")]}}


def prompt(state, evidence: dict) -> str | None:
    suggested = [{k: s[k] for k in ("algorithm", "label", "kind", "reasons", "estimate_seconds")}
                 for s in evidence["shortlist"] if s["suggested"]]
    if len(suggested) <= 4:
        return None
    facts = {k: evidence[k] for k in ("problem_type", "nodes", "edges", "metrics")}
    return f"""You are the Graph Model Selection agent of an ML platform.
Choose which of the allowed graph models to train (3 to 7) and the metric. Always keep at least one
no-training baseline (label propagation / a link heuristic such as Adamic-Adar) so the results show
whether learning helps. Mix a feature model (LightGBM / logistic regression) and a GNN when allowed.
Use the first metric unless another clearly fits better. Only use keys from allowed_models.
{DATA_RULE}

{data_block({**facts, "allowed_models": suggested})}

Reply with ONLY a JSON object:
{{"models": [{{"algorithm": "key", "reason": "short"}}], "metric": "one of metrics", "reason": "one sentence"}}"""


def fallback(state, evidence: dict) -> ModelSelection:
    return ModelSelection(models=[ModelChoice(algorithm=s["algorithm"], reason="; ".join(s["reasons"]))
                                  for s in evidence["shortlist"] if s["suggested"]],
                          metric=evidence["default_metric"], reason="all graph models the rules suggest for this size")


def validate(state, evidence: dict, plan: ModelSelection):
    allowed = {s["algorithm"] for s in evidence["shortlist"] if s["suggested"]}
    baselines = {s["algorithm"] for s in evidence["shortlist"] if s["kind"] in ("baseline", "heuristic")}
    models, rejected, seen = [], [], set()
    for item in plan.models:
        if item.algorithm not in allowed:
            rejected.append({"item": item.model_dump(), "reason": "not in the rules shortlist for this graph"})
        elif item.algorithm not in seen:
            seen.add(item.algorithm)
            models.append(item)
    metric = plan.metric
    if metric not in evidence["metrics"]:
        rejected.append({"item": {"metric": metric}, "reason": f"unknown metric; using {evidence['default_metric']}"})
        metric = evidence["default_metric"]
    if not models:
        return fallback(state, evidence), rejected
    if not seen & baselines:
        first = next((s for s in evidence["shortlist"] if s["algorithm"] in baselines & allowed), None)
        if first:
            models.insert(0, ModelChoice(algorithm=first["algorithm"], reason="baseline to beat (added by rules)"))
    return ModelSelection(models=models, metric=metric, reason=plan.reason), rejected


SPEC = AgentSpec(name="graph_model_selection", version=1, output_model=ModelSelection, analyze=analyze,
                 prompt=prompt, fallback=fallback, validate=validate)
