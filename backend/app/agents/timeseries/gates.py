"""
Time-series approval gates. Same contract as the tabular gates: approve, approve with
edits, or reject; an edit passes the same rules as an agent's plan.

    ts_review         timestamp, target, series filter / aggregation, horizon
    ts_cleaning_plan  gap filling and outlier smoothing
    ts_training_plan  models, metric, time budget, backtest windows
"""

import pandas as pd

from app.agents import remote_plan
from app.ml import hyperparams as HP
from app.agents.tabular import training_support as support
from app.agents.tabular.context import output
from app.agents.timeseries import context, model_selection, problem
from app.ml.timeseries import models as ts_models
from app.ml.timeseries import series as ts
from app.services.remote_gpu import access as remote_access
from app.services.tabular_io import read_table


GATE_NODES = {
    "ts_review": "approve_ts_review",
    "ts_cleaning_plan": "approve_ts_cleaning",
    "ts_training_plan": "approve_ts_training",
}
PLAN_AGENT = {"ts_review": "forecast_problem", "ts_cleaning_plan": "ts_cleaning",
              "ts_training_plan": "forecast_model_selection"}
MAX_SERIES_VALUES_SHOWN = 200

# Phase 10: the backtest search can run on the approver's own computer or Kaggle CPU; the holdout
# score and the final fit always run here. Prophet is left out (the runner does not install it).
AWAY_OPTIONS = [{"value": "local", "label": "My computer"}, {"value": "kaggle", "label": "Kaggle CPU"}]
AWAY_NOTE = ("Only the series before the holdout goes there; the settings it finds come back, are checked "
             "here, and the final model is fitted and scored on this server, on points that never leave it.")
NOT_AWAY = ("ts_prophet",)


def can_go_away(key: str) -> bool:
    algo = ts_models.ALGORITHMS.get(key)
    return algo is not None and algo.space is not None and key not in NOT_AWAY


# --- review ----------------------------------------------------------------------------

def _profile(state) -> dict:
    return output(state, "ts_profiler")


def proposed_review(state) -> dict:
    found = output(state, "forecast_problem")
    profile = _profile(state)
    timeline = next((t for t in profile["timestamps"] if t["column"] == found["timestamp_column"]),
                    profile["timestamps"][0])
    several = timeline.get("rows_per_timestamp", 1) > 1.5
    return {"timestamp_column": found["timestamp_column"], "target_column": found["target_column"],
            "series_column": None, "series_value": None, "aggregation": "sum" if several else None,
            "horizon": found["horizon"]}


def _series_values(state, column: str) -> list[str]:
    frame = read_table(state.file_path, encoding=state.file_encoding, nrows=200_000)
    counts = frame[column].astype(str).value_counts()
    return counts.index[:MAX_SERIES_VALUES_SHOWN].tolist()


def review_payload(state) -> dict:
    profile = _profile(state)
    found = output(state, "forecast_problem")
    series_options = [{**s, "top_values": _series_values(state, s["column"])} for s in profile.get("series_columns", [])]
    return {
        "message": "Confirm what to forecast, on which timeline, and how far ahead",
        "timestamp_options": profile["timestamps"],
        "target_options": profile["targets"],
        "series_options": series_options,
        "aggregation_options": list(ts.AGGREGATIONS),
        "horizon_range": [1, problem.max_horizon(int(profile["timestamps"][0]["points"]))],
        "agent_reason": found.get("reason"),
    }


def validate_review(state, edits: dict | None) -> tuple[dict, list[dict]]:
    plan = {**proposed_review(state), **{k: v for k, v in (edits or {}).items() if k in (
        "timestamp_column", "target_column", "series_column", "series_value", "aggregation", "horizon")}}
    profile = _profile(state)
    errors = []
    if plan["timestamp_column"] not in {t["column"] for t in profile["timestamps"]}:
        errors.append({"column": "timestamp_column", "reason": f"'{plan['timestamp_column']}' is not a timeline"})
    if plan["target_column"] not in profile["targets"]:
        errors.append({"column": "target_column", "reason": f"'{plan['target_column']}' is not a numeric measurement"})
    if state.target_column and plan["target_column"] != state.target_column:
        errors.append({"column": "target_column", "reason": "the target was chosen when the run started"})
    if plan["series_column"]:
        if plan["series_column"] not in {s["column"] for s in profile.get("series_columns", [])}:
            errors.append({"column": "series_column", "reason": f"'{plan['series_column']}' is not a series column"})
        elif plan["series_value"] in (None, ""):
            errors.append({"column": "series_value", "reason": "choose which series to forecast"})
        else:
            plan["series_value"] = str(plan["series_value"])
    else:
        plan["series_value"] = None
    if plan["aggregation"] is not None and plan["aggregation"] not in ts.AGGREGATIONS:
        errors.append({"column": "aggregation", "reason": f"aggregation must be one of {list(ts.AGGREGATIONS)}"})
    horizon = plan["horizon"]
    if isinstance(horizon, float) and horizon.is_integer():
        horizon = plan["horizon"] = int(horizon)
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        errors.append({"column": "horizon", "reason": "horizon must be a whole number of steps, at least 1"})
    if errors:
        return plan, errors

    try:  # the chosen series must really exist and be long enough
        raw, _ = context.load_raw(state, plan)
        regular = ts.regularize(raw, ts.infer_frequency(raw.index))
    except ValueError as e:
        return plan, [{"column": "series", "reason": str(e)}]
    points = int(regular.notna().sum())
    if points < context.MIN_POINTS:
        errors.append({"column": "series", "reason": f"the chosen series has {points} points; at least "
                                                     f"{context.MIN_POINTS} are needed"})
    elif horizon > problem.max_horizon(len(regular)):
        errors.append({"column": "horizon", "reason": f"horizon must be at most {problem.max_horizon(len(regular))} "
                                                      f"for a series of {len(regular)} points"})
    return plan, errors


# --- cleaning --------------------------------------------------------------------------

def proposed_cleaning(state) -> dict:
    plan = output(state, "ts_cleaning")
    return {"fill_method": plan.get("fill_method", "linear"), "outliers": plan.get("outliers", "keep")}


def cleaning_payload(state) -> dict:
    e = (state.agents.get("ts_analysis") or {}).get("evidence") or {}
    return {"fill_options": list(ts.FILL_METHODS), "outlier_options": list(ts.OUTLIER_ACTIONS),
            "missing_values": e.get("missing_values", 0), "missing_timestamps": e.get("missing_timestamps", 0),
            "outliers": e.get("outliers") or {}, "points": e.get("points"), "frequency": e.get("frequency"),
            "agent_reason": output(state, "ts_cleaning").get("reason")}


def validate_cleaning(state, edits: dict | None) -> tuple[dict, list[dict]]:
    plan = {**proposed_cleaning(state), **{k: v for k, v in (edits or {}).items() if k in ("fill_method", "outliers")}}
    errors = []
    if plan["fill_method"] not in ts.FILL_METHODS:
        errors.append({"column": "fill_method", "reason": f"must be one of {list(ts.FILL_METHODS)}"})
    if plan["outliers"] not in ts.OUTLIER_ACTIONS:
        errors.append({"column": "outliers", "reason": f"must be one of {list(ts.OUTLIER_ACTIONS)}"})
    return plan, errors


# --- training --------------------------------------------------------------------------

def _selection(state) -> tuple[dict, dict]:
    agent = state.agents.get("forecast_model_selection") or {}
    return agent.get("output") or {}, agent.get("evidence") or {}


def proposed_training(state) -> dict:
    out, evidence = _selection(state)
    return {"models": [m["algorithm"] for m in out.get("models", [])],
            "metric": out.get("metric") or evidence.get("default_metric"),
            "budget_minutes": support.DEFAULT_BUDGET_MINUTES,
            "backtest_windows": evidence.get("windows", model_selection.DEFAULT_WINDOWS), "hyperparams": {},
            "where": {}, "remote_consent": False}


def training_payload(state) -> dict:
    out, evidence = _selection(state)
    chosen = {m["algorithm"]: m.get("reason") for m in out.get("models", [])}
    options = []
    for item in evidence.get("shortlist", []):
        warning = item["unavailable"] or (f"{item['excluded_reason']}; it may not finish within the time budget"
                                          if item["excluded_reason"] else None)
        options.append({**item, "selected": item["algorithm"] in chosen, "agent_reason": chosen.get(item["algorithm"]),
                        "warning": warning, "disabled": bool(item["unavailable"])})
    return {**proposed_training(state), "problem_type": "forecasting", "profile": evidence.get("profile"),
            "selection_reason": out.get("reason"),
            "model_options": HP.with_specs(options, "timeseries", "forecasting"), "metrics": evidence.get("metrics", []),
            "window_options": list(model_selection.WINDOW_OPTIONS),
            "budget_range": [support.MIN_BUDGET_MINUTES, support.MAX_BUDGET_MINUTES],
            "horizon": evidence.get("horizon"), "points": evidence.get("points"), "notes": evidence.get("notes", []),
            "remote": remote_plan.payload([o["algorithm"] for o in options if can_go_away(o["algorithm"])], [],
                                          AWAY_NOTE, remote_access.workspace_allows(state), AWAY_OPTIONS)}


def validate_training(state, edits: dict | None) -> tuple[dict, list[dict]]:
    keys = ("models", "metric", "budget_minutes", "backtest_windows", "hyperparams", "where", "remote_consent")
    plan = {**proposed_training(state), **{k: v for k, v in (edits or {}).items() if k in keys and v is not None}}
    _, evidence = _selection(state)
    shortlist = {s["algorithm"]: s for s in evidence.get("shortlist", [])}
    errors = []
    models = list(dict.fromkeys(plan["models"] or []))
    if not models:
        errors.append({"column": "models", "reason": "choose at least one model"})
    for key in models:
        if key not in shortlist:
            errors.append({"column": key, "reason": f"'{key}' is not a forecasting model"})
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
    if plan["backtest_windows"] not in model_selection.WINDOW_OPTIONS:
        errors.append({"column": "backtest_windows",
                       "reason": f"backtest windows must be one of {list(model_selection.WINDOW_OPTIONS)}"})
    HP.check_plan(plan, "timeseries", "forecasting", {k: s["label"] for k, s in shortlist.items()}, errors)
    remote_plan.validate_where(state, plan, can_go_away, "tunable models (not Prophet)", errors,
                               allowed=("cpu", "local", "kaggle"))
    return plan, errors


# --- dispatch --------------------------------------------------------------------------

_KINDS = {
    "ts_review": (proposed_review, review_payload, validate_review),
    "ts_cleaning_plan": (proposed_cleaning, cleaning_payload, validate_cleaning),
    "ts_training_plan": (proposed_training, training_payload, validate_training),
}


def proposed_plan(kind: str, state) -> dict:
    return _KINDS[kind][0](state)


def payload(kind: str, state) -> dict:
    body = _KINDS[kind][1](state)
    plan_agent = state.agents.get(PLAN_AGENT[kind]) or {}
    return {"type": "approval", "kind": kind, "plan_source": plan_agent.get("source"),
            "target_column": state.target_column or proposed_review(state)["target_column"],
            "proposed": proposed_plan(kind, state), **body}


def validate_edit(kind: str, state, edits: dict | None):
    return _KINDS[kind][2](state, edits)
