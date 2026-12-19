"""
Forecast Model Selection: a rules shortlist (what fits this series and its length, with a
time estimate) and an LLM choice inside it. The user decides at the training approval and may
still pick a left-out model (with a warning), but never one that cannot run at all.
"""

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.schemas import ModelChoice, ModelSelection
from app.agents.timeseries import context
from app.ml.timeseries import backtest, models as ts_models


SARIMA_MAX_POINTS = 3_000
PROPHET_MAX_POINTS = 20_000
DEFAULT_WINDOWS = 3
WINDOW_OPTIONS = (2, 3, 5)
FIT_SECONDS = {"ts_naive": 0.001, "ts_seasonal_naive": 0.001, "ts_ets": 0.3, "ts_sarima": 1.5, "ts_prophet": 1.5,
               "ts_ridge_lags": 0.05, "ts_lightgbm_lags": 0.3, "ts_xgboost_lags": 0.5}


def _estimate(key: str, points: int, windows: int) -> float:
    return round(FIT_SECONDS[key] * max(1.0, points / 1000) * windows, 2)


def analyze(state) -> dict:
    series, note = context.trimmed(context.cleaned(state))
    horizon = int(context.choice(state)["horizon"])
    ctx = context.model_context(state, series.iloc[:-horizon])
    min_train = backtest.min_train_points(ctx)
    train_points = len(series) - horizon
    shortlist = []
    for key, algo in ts_models.ALGORITHMS.items():
        unavailable, excluded, reasons = None, None, []
        if not ts_models.available(key):
            unavailable = f"{algo.package} is not installed on this server"
        elif algo.needs_season and not ctx.season:
            unavailable = "no clear seasonal pattern was found"
        elif not backtest.windows(train_points, horizon, 1, min_train):
            unavailable = f"needs at least {min_train + 2 * horizon} points"
        elif key == "ts_sarima" and train_points > SARIMA_MAX_POINTS:
            excluded = f"slow on long series ({train_points:,} points)"
        elif key == "ts_prophet" and train_points > PROPHET_MAX_POINTS:
            excluded = f"slow on very long series ({train_points:,} points)"
        if algo.family == "baseline":
            reasons.append("baseline: every model must beat it")
        if key == "ts_ets" and ctx.season:
            reasons.append(f"captures the {ctx.season}-step season")
        if algo.family == "boosting":
            reasons.append("learns non-linear patterns from lags")
        if key == "ts_prophet" and ctx.trend:
            reasons.append("handles trend changes")
        shortlist.append({"algorithm": key, "label": algo.label, "family": algo.family,
                          "suggested": not unavailable and not excluded, "unavailable": unavailable,
                          "excluded_reason": excluded, "reasons": reasons,
                          "estimate_seconds": _estimate(key, train_points, DEFAULT_WINDOWS),
                          "tunable": algo.space is not None})
    mase_ok = backtest.mase_scale(series.to_numpy(dtype=float), ctx.season) is not None
    zeros = ((state.agents.get("ts_analysis") or {}).get("evidence") or {}).get("zeros_share", 0)
    metrics = [m for m in backtest.METRICS if (m != "mase" or mase_ok)]
    notes = [n for n in (note,) if n]
    if zeros > 0.05:
        notes.append(f"{zeros:.0%} of the values are zero: sMAPE is unreliable here")
    return {"problem_type": "forecasting", "shortlist": shortlist, "metrics": metrics,
            "default_metric": "mase" if mase_ok else "mae", "windows": DEFAULT_WINDOWS, "horizon": horizon,
            "points": len(series), "season": ctx.season, "trend": ctx.trend, "notes": notes,
            "profile": {"level": "time series", "signals": {"points": len(series), "season": ctx.season,
                                                            "trend": ctx.trend, "horizon": horizon},
                        "reasons": [f"{len(series)} points", f"horizon {horizon}",
                                    f"season {ctx.season}" if ctx.season else "no season"]},
            "too_small": None}


def prompt(state, evidence: dict) -> str | None:
    suggested = [{k: s[k] for k in ("algorithm", "label", "family", "reasons", "estimate_seconds")}
                 for s in evidence["shortlist"] if s["suggested"]]
    if len(suggested) <= 2:
        return None
    facts = {k: evidence[k] for k in ("points", "season", "trend", "horizon", "metrics")}
    return f"""You are the Forecast Model Selection agent of an ML platform.
Choose which of the allowed forecasting models to train and the metric to optimise. Always keep a
baseline (naive or seasonal naive) for comparison, add statistical models (ETS, SARIMA, Prophet)
and at least one model on lags. Choose between 3 and 8 models. Prefer MASE as the metric.
Only use algorithm keys from allowed_models and a metric from metrics.
{DATA_RULE}

{data_block({**facts, "allowed_models": suggested})}

Reply with ONLY a JSON object:
{{"models": [{{"algorithm": "key", "reason": "short"}}], "metric": "one of metrics", "reason": "one sentence"}}"""


def fallback(state, evidence: dict) -> ModelSelection:
    return ModelSelection(models=[ModelChoice(algorithm=s["algorithm"], reason="; ".join(s["reasons"]) or
                                              "suggested by the rules")
                                  for s in evidence["shortlist"] if s["suggested"]],
                          metric=evidence["default_metric"], reason="all models the rules suggest for this series")


def validate(state, evidence: dict, plan: ModelSelection):
    allowed = {s["algorithm"] for s in evidence["shortlist"] if s["suggested"]}
    models, rejected, seen = [], [], set()
    for item in plan.models:
        if item.algorithm not in allowed:
            rejected.append({"item": item.model_dump(), "reason": "not in the rules shortlist for this series"})
        elif item.algorithm not in seen:
            seen.add(item.algorithm)
            models.append(item)
    metric = plan.metric
    if metric not in evidence["metrics"]:
        rejected.append({"item": {"metric": metric}, "reason": f"unknown metric; using {evidence['default_metric']}"})
        metric = evidence["default_metric"]
    if not models:
        return fallback(state, evidence), rejected
    baselines = [s["algorithm"] for s in evidence["shortlist"] if s["family"] == "baseline" and s["suggested"]]
    if baselines and not seen & set(baselines):  # a forecast without a baseline cannot show it adds value
        models.insert(0, ModelChoice(algorithm=baselines[-1], reason="baseline added by the rules"))
    return ModelSelection(models=models, metric=metric, reason=plan.reason), rejected


SPEC = AgentSpec(name="forecast_model_selection", version=1, output_model=ModelSelection, analyze=analyze,
                 prompt=prompt, fallback=fallback, validate=validate)
