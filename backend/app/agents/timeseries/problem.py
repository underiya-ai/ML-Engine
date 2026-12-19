"""
Forecast Problem agent: which number to forecast, on which timeline, how far ahead.

The LLM picks among the profiler's candidates; the rules default is the user's target (if
given at start) or the first measurement, and a horizon that fits the frequency. The human
confirms or changes everything at the review.
"""

import re

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.schemas import ForecastProblem
from app.agents.tabular.context import output
from app.ml.timeseries.series import _STEPS


BUSINESS_NAMES = re.compile(r"(sales|demand|revenue|amount|qty|quantity|count|volume|value|price|load|visits|"
                            r"orders|units|close|usage|traffic|temp)", re.IGNORECASE)


def max_horizon(points: int) -> int:
    return max(1, min(365, points // 4))


def default_horizon(frequency: str, points: int) -> int:
    base = next((s[4] for s in _STEPS if s[2] == frequency), 10)
    return max(1, min(base, max_horizon(points)))


def analyze(state) -> dict:
    profile = output(state, "ts_profiler")
    timeline = profile["timestamps"][0]
    points = int(timeline["points"])
    return {"timestamps": profile["timestamps"], "targets": profile["targets"],
            "series_columns": profile.get("series_columns", []), "user_target": state.target_column,
            "default_horizon": default_horizon(timeline["frequency"], points), "max_horizon": max_horizon(points)}


def prompt(state, evidence: dict) -> str | None:
    if evidence["user_target"] or (len(evidence["targets"]) == 1 and len(evidence["timestamps"]) == 1):
        return None  # nothing to decide
    facts = {k: evidence[k] for k in ("timestamps", "targets", "series_columns", "default_horizon", "max_horizon")}
    return f"""You are the Forecast Problem agent of an ML platform.
Choose the timestamp column (from timestamps), the column a business would want to forecast
(from targets), and a forecast horizon in steps of the timeline (1 to max_horizon; default_horizon
is a sensible start). Prefer business measures (sales, demand, load) over technical columns.
{DATA_RULE}

{data_block(facts)}

Reply with ONLY a JSON object:
{{"timestamp_column": "name", "target_column": "name", "horizon": 14, "reason": "one sentence"}}"""


def fallback(state, evidence: dict) -> ForecastProblem:
    targets = evidence["targets"]
    target = evidence["user_target"] if evidence["user_target"] in targets else \
        next((t for t in targets if BUSINESS_NAMES.search(t)), targets[0])
    reason = "chosen at start" if target == evidence["user_target"] else "first business-like measurement"
    return ForecastProblem(timestamp_column=evidence["timestamps"][0]["column"], target_column=target,
                           horizon=evidence["default_horizon"], reason=reason)


def validate(state, evidence: dict, plan: ForecastProblem):
    rejected = []
    rules = fallback(state, evidence)
    if plan.timestamp_column not in {t["column"] for t in evidence["timestamps"]}:
        rejected.append({"item": {"timestamp_column": plan.timestamp_column}, "reason": "not a timeline column"})
        plan.timestamp_column = rules.timestamp_column
    if plan.target_column not in evidence["targets"]:
        rejected.append({"item": {"target_column": plan.target_column}, "reason": "not a numeric measurement"})
        plan.target_column = rules.target_column
    if evidence["user_target"] and plan.target_column != evidence["user_target"]:
        rejected.append({"item": {"target_column": plan.target_column}, "reason": "the user chose the target"})
        plan.target_column = evidence["user_target"]
    if not 1 <= plan.horizon <= evidence["max_horizon"]:
        rejected.append({"item": {"horizon": plan.horizon},
                         "reason": f"horizon must be 1-{evidence['max_horizon']} for this series"})
        plan.horizon = evidence["default_horizon"]
    return plan, rejected


SPEC = AgentSpec(name="forecast_problem", version=1, output_model=ForecastProblem, analyze=analyze, prompt=prompt,
                 fallback=fallback, validate=validate)
