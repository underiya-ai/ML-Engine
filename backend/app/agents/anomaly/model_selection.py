"""
Anomaly Model Selection: a rules shortlist (what fits this many rows and columns, with a time
estimate) and an LLM choice inside it. The user decides at the training approval and may still
pick a left-out model (with a warning), but never one that cannot run.
"""

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.anomaly import context
from app.agents.schemas import ModelChoice, ModelSelection
from app.agents.tabular.context import output
from app.ml.anomaly import models as ad_models, prep as ad_prep, scores, train as ad_train


# rough seconds per fit of 1,000 rows (x evaluations); quadratic ones grow with rows^2
FIT_SECONDS = {"ad_isolation_forest": 0.08, "ad_lof": 0.03, "ad_ocsvm": 0.05, "ad_robust_cov": 0.1,
               "ad_ecod": 0.01, "ad_copod": 0.01, "ad_hbos": 0.01}
QUADRATIC = {"ad_lof", "ad_ocsvm"}
ROWS_PER_COLUMN_FOR_COVARIANCE = 5


def _estimate(key: str, rows: int, evaluations: int) -> float:
    k = max(rows, 1) / 1000
    return round(FIT_SECONDS[key] * (k * k if key in QUADRATIC else k) * evaluations, 2)


def analyze(state) -> dict:
    review = context.choice(state)
    plan = context.prep_plan(state)
    numeric, categorical = context.split_features(state, review["features"])
    prep_facts = ((state.agents.get("anomaly_preparation") or {}).get("evidence") or {}).get("categorical") or {}
    levels = {c: v["levels"] for c, v in prep_facts.items()}
    rows = int(output(state, "anomaly_profiler").get("rows") or 0)
    fit_rows = min(rows, ad_train.FIT_CAP)
    width = ad_prep.encoded_width(numeric, categorical, levels, plan.categorical_encoding)
    labelled = bool(review.get("label_column"))
    evaluations = ad_train.FOLDS if labelled else ad_train.SUBSAMPLES
    shortlist = []
    for key, algo in ad_models.ALGORITHMS.items():
        unavailable, excluded, reasons = None, None, [algo.note]
        if not ad_models.available(key):
            unavailable = f"{algo.package} is not installed on this server"
        elif key == "ad_robust_cov" and fit_rows <= ROWS_PER_COLUMN_FOR_COVARIANCE * width:
            unavailable = f"needs more than {ROWS_PER_COLUMN_FOR_COVARIANCE} rows per prepared column ({width})"
        elif algo.max_rows and fit_rows > algo.max_rows:
            excluded = f"slow on {fit_rows:,} rows (suggested up to {algo.max_rows:,})"
        elif algo.max_width and width > algo.max_width:
            excluded = f"{width} prepared columns (works best up to {algo.max_width})"
        shortlist.append({"algorithm": key, "label": algo.label, "family": algo.family,
                          "suggested": not unavailable and not excluded, "unavailable": unavailable,
                          "excluded_reason": excluded, "reasons": reasons,
                          "estimate_seconds": _estimate(key, fit_rows, evaluations),
                          "tunable": algo.space is not None and labelled})
    metrics = list(scores.LABEL_METRICS if labelled else scores.NO_LABEL_METRICS)
    notes = []
    if not labelled:
        notes.append("No label: models are compared by stability (do they rank rows the same way on different "
                     "samples?). That is not accuracy, and no tuning runs.")
    if rows > ad_train.FIT_CAP:
        notes.append(f"Detectors learn from {ad_train.FIT_CAP:,} sampled rows; all {rows:,} rows are scored")
    return {"problem_type": "anomaly_detection", "shortlist": shortlist, "metrics": metrics,
            "default_metric": metrics[0], "labelled": labelled, "rows": rows, "width": width, "notes": notes,
            "profile": {"level": "anomaly detection",
                        "signals": {"rows": rows, "columns": len(review["features"]), "prepared_columns": width,
                                    "label": review.get("label_column")},
                        "reasons": [f"{rows:,} rows", f"{width} prepared columns",
                                    "label for checking" if labelled else "no label"]}}


def prompt(state, evidence: dict) -> str | None:
    suggested = [{k: s[k] for k in ("algorithm", "label", "family", "reasons", "estimate_seconds")}
                 for s in evidence["shortlist"] if s["suggested"]]
    if len(suggested) <= 3:
        return None
    facts = {k: evidence[k] for k in ("rows", "width", "labelled", "metrics")}
    return f"""You are the Anomaly Model Selection agent of an ML platform.
Choose which of the allowed anomaly detectors to train (3 to 7) and the metric. Mix families: a tree
model (Isolation Forest), a neighbour or kernel model when the data is not huge, and fast statistical
ones (ECOD, COPOD, HBOS). Use the first metric unless another one clearly fits better.
Only use algorithm keys from allowed_models and a metric from metrics.
{DATA_RULE}

{data_block({**facts, "allowed_models": suggested})}

Reply with ONLY a JSON object:
{{"models": [{{"algorithm": "key", "reason": "short"}}], "metric": "one of metrics", "reason": "one sentence"}}"""


def fallback(state, evidence: dict) -> ModelSelection:
    return ModelSelection(models=[ModelChoice(algorithm=s["algorithm"], reason="; ".join(s["reasons"]))
                                  for s in evidence["shortlist"] if s["suggested"]],
                          metric=evidence["default_metric"], reason="all detectors the rules suggest for this data")


def validate(state, evidence: dict, plan: ModelSelection):
    allowed = {s["algorithm"] for s in evidence["shortlist"] if s["suggested"]}
    models, rejected, seen = [], [], set()
    for item in plan.models:
        if item.algorithm not in allowed:
            rejected.append({"item": item.model_dump(), "reason": "not in the rules shortlist for this data"})
        elif item.algorithm not in seen:
            seen.add(item.algorithm)
            models.append(item)
    metric = plan.metric
    if metric not in evidence["metrics"]:
        rejected.append({"item": {"metric": metric}, "reason": f"unknown metric; using {evidence['default_metric']}"})
        metric = evidence["default_metric"]
    if not models:
        return fallback(state, evidence), rejected
    return ModelSelection(models=models, metric=metric, reason=plan.reason), rejected


SPEC = AgentSpec(name="anomaly_model_selection", version=1, output_model=ModelSelection, analyze=analyze,
                 prompt=prompt, fallback=fallback, validate=validate)
