"""
Model Selection Agent.

analyze (code): training data -> complexity profile (simple / moderate / complex, with the
evidence) -> rules shortlist (every algorithm of the problem type, suggested or left out,
with a time estimate). The LLM picks and explains within the suggested ones; the user has
the final say at the training approval and may also pick a left-out model (with a warning).
"""

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.schemas import ModelChoice, ModelSelection
from app.agents.tabular import training_support as support
from app.ml import complexity, metrics


def analyze(state) -> dict:
    data, pre = support.prepare(state, support.proposed_features(state), [])
    profile = complexity.profile(data, pre) if len(data.X_train) >= support.MIN_TRAIN_ROWS else {
        "level": "unknown", "reasons": ["too few rows to profile"], "signals": {"rows": len(data.X_train)},
        "unit_seconds": 0.01}
    folds = support.default_folds(len(data.X_train))
    shortlist = complexity.shortlist(profile, data.problem_type, folds)
    return {
        "problem_type": data.problem_type,
        "profile": profile,
        "shortlist": shortlist,
        "metrics": list(metrics.METRICS[data.problem_type]),
        "default_metric": metrics.default_metric(data.problem_type, profile["signals"].get("minority_share")),
        "folds": folds,
        "excluded_columns": data.excluded,
        "notes": data.notes,
        "too_small": (f"only {len(data.X_train)} training rows; training needs at least {support.MIN_TRAIN_ROWS} "
                      "and will be skipped") if len(data.X_train) < support.MIN_TRAIN_ROWS else None,
    }


def prompt(state, evidence: dict) -> str | None:
    suggested = [{k: s[k] for k in ("algorithm", "label", "family", "reasons", "estimate_seconds")}
                 for s in evidence["shortlist"] if s["suggested"]]
    if not suggested:
        return None
    facts = {"problem_type": evidence["problem_type"], "complexity": evidence["profile"]["level"],
             "complexity_reasons": evidence["profile"]["reasons"], "signals": evidence["profile"]["signals"],
             "allowed_models": suggested, "metrics": evidence["metrics"]}
    return f"""You are the Model Selection agent of an ML platform.
Choose which of the allowed models to train for this dataset and the metric to optimise.
Prefer variety (a simple linear model plus strong tree / boosting models), favour models that
fit the complexity signals, and skip models that add little. Choose between 3 and 8 models.
Only use algorithm keys from allowed_models and a metric from metrics.
{DATA_RULE}

{data_block(facts)}

Reply with ONLY a JSON object:
{{"models": [{{"algorithm": "key", "reason": "short"}}], "metric": "one of metrics", "reason": "one sentence"}}"""


def fallback(state, evidence: dict) -> ModelSelection:
    return ModelSelection(
        models=[ModelChoice(algorithm=s["algorithm"], reason="; ".join(s["reasons"]) or "suggested by the rules")
                for s in evidence["shortlist"] if s["suggested"]],
        metric=evidence["default_metric"], reason="all models the rules suggest for this data")


def validate(state, evidence: dict, plan: ModelSelection):
    allowed = {s["algorithm"] for s in evidence["shortlist"] if s["suggested"]}
    models, rejected, seen = [], [], set()
    for choice in plan.models:
        if choice.algorithm not in allowed:
            rejected.append({"item": choice.model_dump(), "reason": "not in the rules shortlist for this data"})
        elif choice.algorithm not in seen:
            seen.add(choice.algorithm)
            models.append(choice)
    metric = plan.metric
    if metric not in evidence["metrics"]:
        rejected.append({"item": {"metric": metric}, "reason": f"unknown metric; using {evidence['default_metric']}"})
        metric = evidence["default_metric"]
    if not models:
        return fallback(state, evidence), rejected
    return ModelSelection(models=models, metric=metric, reason=plan.reason), rejected


SPEC = AgentSpec(name="model_selection", version=1, output_model=ModelSelection, analyze=analyze, prompt=prompt,
                 fallback=fallback, validate=validate)
