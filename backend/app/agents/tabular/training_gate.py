"""
Training approval: the user decides which models to train (the agent only suggests), the
metric, the time budget, the CV folds, which proposed features to use and which columns to
leave out. Models the rules left out can still be chosen, with a warning.
"""

from app.agents import remote_plan
from app.agents.tabular import training_support as support
from app.agents.tabular.context import column_profiles, load_profile, output
from app.ml.features import output_names
from app.ml import hyperparams as HP
from app.ml.models import ALGORITHMS, for_problem
from app.services.remote_gpu import access as remote_access

# Phase 10: the search can run on the approver's own computer or Kaggle CPU; the final fit and the
# holdout score always run here
AWAY_OPTIONS = [{"value": "local", "label": "My computer"}, {"value": "kaggle", "label": "Kaggle CPU"}]
AWAY_NOTE = ("Only the training rows go there; the settings it finds come back, are checked here, and the "
             "final model is fitted and scored on this server, on test rows that never leave it.")


def _selection(state) -> tuple[dict, dict]:
    agent = state.agents.get("model_selection") or {}
    return agent.get("output") or {}, agent.get("evidence") or {}


def proposed(state) -> dict:
    out, evidence = _selection(state)
    return {
        "models": [m["algorithm"] for m in out.get("models", [])],
        "metric": out.get("metric") or evidence.get("default_metric"),
        "budget_minutes": support.DEFAULT_BUDGET_MINUTES,
        "cv_folds": evidence.get("folds", 5),
        "features": [n for a in support.proposed_features(state) for n in output_names(a)],
        "exclude_columns": [],
        "hyperparams": {},
        "where": {},
        "remote_consent": False,
    }


def _columns(state) -> list[str]:
    return sorted(set(column_profiles(load_profile(state, "eda", state.target_column))) - {state.target_column})


def payload(state) -> dict:
    out, evidence = _selection(state)
    chosen = {m["algorithm"]: m.get("reason") for m in out.get("models", [])}
    models = []
    for item in evidence.get("shortlist", []):
        warning = None
        if item["excluded_reason"]:
            warning = f"{item['excluded_reason']}; it may not finish within the time budget"
        models.append({**item, "selected": item["algorithm"] in chosen, "agent_reason": chosen.get(item["algorithm"]),
                       "warning": warning})
    features = [{"names": output_names(a), "op": a["op"], "columns": a["columns"], "reason": a.get("reason"),
                 "enabled": True} for a in support.proposed_features(state)]
    return {
        **proposed(state),
        "problem_type": evidence.get("problem_type"),
        "profile": evidence.get("profile"),
        "selection_reason": out.get("reason"),
        "model_options": HP.with_specs(models, "tabular", evidence.get("problem_type")),
        "metrics": evidence.get("metrics", []),
        "fold_options": list(support.FOLD_OPTIONS),
        "budget_range": [support.MIN_BUDGET_MINUTES, support.MAX_BUDGET_MINUTES],
        "feature_options": features,
        "columns": _columns(state),
        "auto_excluded_columns": evidence.get("excluded_columns", {}),
        "notes": evidence.get("notes", []),
        "warning": evidence.get("too_small"),
        "remote": remote_plan.payload([m["algorithm"] for m in models], [], AWAY_NOTE,
                                      remote_access.workspace_allows(state), AWAY_OPTIONS),
    }


def validate(state, edits: dict | None) -> tuple[dict, list[dict]]:
    """edits: any of {models, metric, budget_minutes, cv_folds, features, exclude_columns}; missing = as proposed."""
    plan = {**proposed(state), **{k: v for k, v in (edits or {}).items() if v is not None}}
    _, evidence = _selection(state)
    problem = evidence.get("problem_type")
    errors = []

    valid = {a.key for a in for_problem(problem)} if problem else set()
    models = list(dict.fromkeys(plan["models"] or []))
    if not models:
        errors.append({"column": "models", "reason": "choose at least one model"})
    for key in models:
        if key not in valid:
            label = ALGORITHMS[key].label if key in ALGORITHMS else key
            errors.append({"column": key, "reason": f"{label} is not a {problem} model"})
    plan["models"] = models

    if plan["metric"] not in evidence.get("metrics", []):
        errors.append({"column": "metric", "reason": f"metric must be one of {evidence.get('metrics', [])}"})
    budget = plan["budget_minutes"]
    if not isinstance(budget, (int, float)) or not support.MIN_BUDGET_MINUTES <= budget <= support.MAX_BUDGET_MINUTES:
        errors.append({"column": "budget_minutes",
                       "reason": f"budget must be {support.MIN_BUDGET_MINUTES}-{support.MAX_BUDGET_MINUTES} minutes"})
    if plan["cv_folds"] not in support.FOLD_OPTIONS:
        errors.append({"column": "cv_folds", "reason": f"CV folds must be one of {list(support.FOLD_OPTIONS)}"})

    known_features = {n for a in support.proposed_features(state) for n in output_names(a)}
    unknown = sorted(set(plan["features"] or []) - known_features)
    if unknown:
        errors.append({"column": "features", "reason": f"not a proposed feature: {', '.join(unknown)}"})
    bad = sorted(set(plan["exclude_columns"] or []) - set(_columns(state)))
    if bad:
        errors.append({"column": "exclude_columns", "reason": f"unknown column(s): {', '.join(bad)}"})
    if state.target_column in (plan["exclude_columns"] or []):
        errors.append({"column": state.target_column, "reason": "the target is not a feature; it cannot be excluded"})

    HP.check_plan(plan, "tabular", problem, {k: a.label for k, a in ALGORITHMS.items()}, errors)
    remote_plan.validate_where(state, plan, lambda k: k in ALGORITHMS, "these models", errors,
                               allowed=("cpu", "local", "kaggle"))

    if not errors:  # the data must still have something to learn from
        try:
            support.prepare(state, support.features_named(state, plan["features"]), plan["exclude_columns"])
        except ValueError as e:
            errors.append({"column": "features", "reason": str(e)})
    return plan, errors
