"""
Anomaly Problem agent: which columns describe a row, whether a label exists to check the
results with, and roughly how many rows are expected to be unusual.

The label is never a feature. The rules default uses a label only when its name says so
(is_fraud, anomaly, ...) or the user named it at start; the human confirms at the review.
"""

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.schemas import AnomalyProblem
from app.agents.tabular.context import output
from app.ml.anomaly import scores


DEFAULT_SHARE = 0.02


def analyze(state) -> dict:
    profile = output(state, "anomaly_profiler")
    evidence = (state.agents.get("anomaly_profiler") or {}).get("evidence") or {}
    return {"features": profile["features"], "labels": evidence.get("labels", []),
            "excluded": profile.get("excluded", {}), "user_label": state.target_column, "rows": profile["rows"]}


def prompt(state, evidence: dict) -> str | None:
    if evidence["user_label"] or (not evidence["labels"] and len(evidence["features"]) <= 3):
        return None  # nothing to decide
    facts = {k: evidence[k] for k in ("features", "labels", "rows")}
    return f"""You are the Anomaly Problem agent of an ML platform.
The user wants to find unusual rows. Decide:
1. features: which of the candidate columns describe a row. Drop columns that only identify a row
   (codes, running numbers) or that are a result of the anomaly itself.
2. label_column: a column from labels that already marks known anomalies (e.g. is_fraud), used ONLY
   to check the results, never to train. Use null if none of them is such a marker.
3. expected_share: the fraction of rows you expect to be unusual (0.001 to 0.2). With a label, use
   its share.
{DATA_RULE}

{data_block(facts)}

Reply with ONLY a JSON object:
{{"features": ["name"], "label_column": "name or null", "positive_value": "value or null",
  "expected_share": 0.02, "reason": "one sentence"}}"""


def _label(evidence: dict, column: str | None) -> dict | None:
    return next((l for l in evidence["labels"] if l["column"] == column), None)


def fallback(state, evidence: dict) -> AnomalyProblem:
    label = _label(evidence, evidence["user_label"]) or next((l for l in evidence["labels"] if l.get("named")), None)
    features = [f for f in evidence["features"] if not label or f != label["column"]]
    share = label["share"] if label else DEFAULT_SHARE
    return AnomalyProblem(features=features, label_column=label["column"] if label else None,
                          positive_value=label["positive_value"] if label else None,
                          expected_share=min(max(share, scores.MIN_SHARE), scores.MAX_SHARE),
                          reason=(f"'{label['column']}' marks known anomalies and is used only to check results"
                                  if label else "no label: models learn what normal rows look like"))


def validate(state, evidence: dict, plan: AnomalyProblem):
    rejected = []
    rules = fallback(state, evidence)
    unknown = [f for f in plan.features if f not in evidence["features"]]
    if unknown:
        rejected.append({"item": {"features": unknown}, "reason": "not a usable column"})
    plan.features = [f for f in dict.fromkeys(plan.features) if f in evidence["features"]]
    if plan.label_column is not None:
        label = _label(evidence, plan.label_column)
        if label is None:
            rejected.append({"item": {"label_column": plan.label_column}, "reason": "not a two-valued rare column"})
            plan.label_column, plan.positive_value = rules.label_column, rules.positive_value
        else:
            plan.positive_value = label["positive_value"]
    if evidence["user_label"] and plan.label_column != rules.label_column:
        rejected.append({"item": {"label_column": plan.label_column}, "reason": "the user named the label at start"})
        plan.label_column, plan.positive_value = rules.label_column, rules.positive_value
    if plan.label_column in plan.features:
        rejected.append({"item": {"features": [plan.label_column]}, "reason": "the label can never be a feature"})
        plan.features.remove(plan.label_column)
    if not plan.features:
        plan.features = rules.features
    return plan, rejected


SPEC = AgentSpec(name="anomaly_problem", version=1, output_model=AnomalyProblem, analyze=analyze, prompt=prompt,
                 fallback=fallback, validate=validate)
