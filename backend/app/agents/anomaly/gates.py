"""
Anomaly approval gates. Same contract as the other gates: approve, approve with edits, or
reject; an edit passes the same rules as an agent's plan.

    anomaly_review         features, optional label (checking only), expected share
    anomaly_prep_plan      missing values, category encoding, scaling, log columns
    anomaly_training_plan  models, metric, time budget
    anomaly_threshold      share of rows flagged, over the real score distribution
"""

from app.ml import hyperparams as HP
from app.agents.anomaly import preparation
from app.agents.tabular import training_support as support
from app.agents.tabular.context import output
from app.ml.anomaly import prep as ad_prep, scores, train as ad_train


GATE_NODES = {
    "anomaly_review": "approve_anomaly_review",
    "anomaly_prep_plan": "approve_anomaly_prep",
    "anomaly_training_plan": "approve_anomaly_training",
    "anomaly_threshold": "approve_anomaly_threshold",
}
PLAN_AGENT = {"anomaly_review": "anomaly_problem", "anomaly_prep_plan": "anomaly_preparation",
              "anomaly_training_plan": "anomaly_model_selection", "anomaly_threshold": "anomaly_threshold"}


def _evidence(state, agent: str) -> dict:
    return (state.agents.get(agent) or {}).get("evidence") or {}


# --- review ----------------------------------------------------------------------------

def proposed_review(state) -> dict:
    found = output(state, "anomaly_problem")
    return {"features": list(found["features"]), "label_column": found.get("label_column"),
            "positive_value": found.get("positive_value"), "expected_share": found.get("expected_share")}


def review_payload(state) -> dict:
    profile = output(state, "anomaly_profiler")
    evidence = _evidence(state, "anomaly_profiler")
    return {"message": "Confirm which columns describe a row and whether a label exists to check the results",
            "feature_options": [{"name": f, "kind": evidence.get("kinds", {}).get(f)} for f in profile["features"]],
            "excluded": profile.get("excluded", {}), "label_options": evidence.get("labels", []),
            "share_range": [scores.MIN_SHARE, scores.MAX_SHARE], "rows": profile.get("rows"),
            "agent_reason": output(state, "anomaly_problem").get("reason")}


def validate_review(state, edits: dict | None) -> tuple[dict, list[dict]]:
    keys = ("features", "label_column", "positive_value", "expected_share")
    plan = {**proposed_review(state), **{k: v for k, v in (edits or {}).items() if k in keys}}
    profile = output(state, "anomaly_profiler")
    labels = {l["column"]: l for l in _evidence(state, "anomaly_profiler").get("labels", [])}
    errors = []
    features = list(dict.fromkeys(plan["features"] or []))
    for name in features:
        if name not in profile["features"]:
            reason = profile.get("excluded", {}).get(name, "not a column of this dataset")
            errors.append({"column": name, "reason": f"'{name}' cannot be used: {reason}"})
    label = plan.get("label_column") or None
    if label is not None:
        if label not in labels:
            errors.append({"column": "label_column", "reason": f"'{label}' is not a two-valued column with a rare value"})
        else:
            plan["positive_value"] = labels[label]["positive_value"]
        if label in features:
            errors.append({"column": label, "reason": "the label is only for checking results and can never be a "
                                                      "feature (that would leak the answer)"})
    else:
        plan["positive_value"] = None
    plan["label_column"], plan["features"] = label, features
    if not features:
        errors.append({"column": "features", "reason": "choose at least one column"})
    share = plan.get("expected_share")
    if not isinstance(share, (int, float)) or isinstance(share, bool) or \
            not scores.MIN_SHARE <= share <= scores.MAX_SHARE:
        errors.append({"column": "expected_share",
                       "reason": f"expected share must be {scores.MIN_SHARE}-{scores.MAX_SHARE}"})
    if (profile.get("rows") or 0) < ad_train.MIN_ROWS:
        errors.append({"column": "rows", "reason": f"at least {ad_train.MIN_ROWS} rows are needed"})
    return plan, errors


# --- preparation -----------------------------------------------------------------------

def proposed_prep(state) -> dict:
    plan = output(state, "anomaly_preparation")
    return {"numeric_missing": plan.get("numeric_missing", "median"),
            "categorical_encoding": plan.get("categorical_encoding", "auto"),
            "scaling": plan.get("scaling", "robust"), "log_columns": list(plan.get("log_columns", []))}


def prep_payload(state) -> dict:
    evidence = _evidence(state, "anomaly_preparation")
    return {"numeric_missing_options": list(ad_prep.NUMERIC_MISSING),
            "encoding_options": list(ad_prep.CATEGORICAL_ENCODINGS), "scaling_options": list(ad_prep.SCALERS),
            "numeric": evidence.get("numeric", {}), "categorical": evidence.get("categorical", {}),
            "skewed": evidence.get("skewed", []), "log_options": sorted(preparation.allowed_logs(evidence))
            if evidence else [], "onehot_max_levels": ad_prep.ONEHOT_MAX_LEVELS,
            "agent_reason": output(state, "anomaly_preparation").get("reason")}


def validate_prep(state, edits: dict | None) -> tuple[dict, list[dict]]:
    keys = ("numeric_missing", "categorical_encoding", "scaling", "log_columns")
    plan = {**proposed_prep(state), **{k: v for k, v in (edits or {}).items() if k in keys and v is not None}}
    errors = []
    for key, options in (("numeric_missing", ad_prep.NUMERIC_MISSING),
                         ("categorical_encoding", ad_prep.CATEGORICAL_ENCODINGS), ("scaling", ad_prep.SCALERS)):
        if plan[key] not in options:
            errors.append({"column": key, "reason": f"must be one of {list(options)}"})
    allowed = preparation.allowed_logs(_evidence(state, "anomaly_preparation"))
    logs = list(dict.fromkeys(plan["log_columns"] or []))
    for name in logs:
        if name not in allowed:
            errors.append({"column": name, "reason": f"'{name}' cannot be log-transformed (not a numeric feature "
                                                     "without negative values)"})
    plan["log_columns"] = logs
    return plan, errors


# --- training --------------------------------------------------------------------------

def _selection(state) -> tuple[dict, dict]:
    return output(state, "anomaly_model_selection"), _evidence(state, "anomaly_model_selection")


def proposed_training(state) -> dict:
    out, evidence = _selection(state)
    return {"models": [m["algorithm"] for m in out.get("models", [])],
            "metric": out.get("metric") or evidence.get("default_metric"),
            "budget_minutes": support.DEFAULT_BUDGET_MINUTES, "hyperparams": {}}


def training_payload(state) -> dict:
    out, evidence = _selection(state)
    chosen = {m["algorithm"]: m.get("reason") for m in out.get("models", [])}
    options = []
    for item in evidence.get("shortlist", []):
        warning = item["unavailable"] or (f"{item['excluded_reason']}; it may not finish within the time budget"
                                          if item["excluded_reason"] else None)
        options.append({**item, "selected": item["algorithm"] in chosen, "agent_reason": chosen.get(item["algorithm"]),
                        "warning": warning, "disabled": bool(item["unavailable"])})
    return {**proposed_training(state), "problem_type": "anomaly_detection", "profile": evidence.get("profile"),
            "selection_reason": out.get("reason"),
            "model_options": HP.with_specs(options, "anomaly", "anomaly_detection"), "metrics": evidence.get("metrics", []),
            "labelled": evidence.get("labelled", False), "rows": evidence.get("rows"),
            "budget_range": [support.MIN_BUDGET_MINUTES, support.MAX_BUDGET_MINUTES],
            "notes": evidence.get("notes", [])}


def validate_training(state, edits: dict | None) -> tuple[dict, list[dict]]:
    keys = ("models", "metric", "budget_minutes", "hyperparams")
    plan = {**proposed_training(state), **{k: v for k, v in (edits or {}).items() if k in keys and v is not None}}
    _, evidence = _selection(state)
    shortlist = {s["algorithm"]: s for s in evidence.get("shortlist", [])}
    errors = []
    models = list(dict.fromkeys(plan["models"] or []))
    if not models:
        errors.append({"column": "models", "reason": "choose at least one model"})
    for key in models:
        if key not in shortlist:
            errors.append({"column": key, "reason": f"'{key}' is not an anomaly detector"})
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
    HP.check_plan(plan, "anomaly", "anomaly_detection", {k: s["label"] for k, s in shortlist.items()}, errors)
    return plan, errors


# --- threshold -------------------------------------------------------------------------

def proposed_threshold(state) -> dict:
    return {"share": output(state, "anomaly_threshold")["suggested"]["share"]}


def threshold_payload(state) -> dict:
    out = output(state, "anomaly_threshold")
    return {"message": "Choose how many rows to flag as unusual", **out,
            "share_range": [scores.MIN_SHARE, scores.MAX_SHARE]}


def validate_threshold(state, edits: dict | None) -> tuple[dict, list[dict]]:
    plan = {**proposed_threshold(state), **{k: v for k, v in (edits or {}).items() if k == "share" and v is not None}}
    share = plan["share"]
    if not isinstance(share, (int, float)) or isinstance(share, bool) or \
            not scores.MIN_SHARE <= share <= scores.MAX_SHARE:
        return plan, [{"column": "share", "reason": f"share must be {scores.MIN_SHARE}-{scores.MAX_SHARE}"}]
    plan["share"] = round(float(share), 6)
    return plan, []


# --- dispatch --------------------------------------------------------------------------

_KINDS = {
    "anomaly_review": (proposed_review, review_payload, validate_review),
    "anomaly_prep_plan": (proposed_prep, prep_payload, validate_prep),
    "anomaly_training_plan": (proposed_training, training_payload, validate_training),
    "anomaly_threshold": (proposed_threshold, threshold_payload, validate_threshold),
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
