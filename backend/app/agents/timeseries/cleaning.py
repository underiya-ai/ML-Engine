"""
Time-Series Cleaning agent: how to fill the gaps of the regular timeline and whether to
smooth unusual values. The executor (deterministic pandas) only runs the approved plan.
"""

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.schemas import TsCleaningPlan
from app.agents.tabular.context import output


SMOOTH_MAX_SHARE = 0.02


def analyze(state) -> dict:
    e = (state.agents.get("ts_analysis") or {}).get("evidence") or {}
    return {"frequency": e.get("frequency"), "points": e.get("points"), "missing_values": e.get("missing_values", 0),
            "missing_share": e.get("missing_share", 0), "outliers": (e.get("outliers") or {}).get("count", 0),
            "outlier_share": (e.get("outliers") or {}).get("share", 0), "zeros_share": e.get("zeros_share", 0),
            "season_period": output(state, "ts_analysis").get("season_period")}


def prompt(state, evidence: dict) -> str | None:
    if not evidence["missing_values"] and not evidence["outliers"]:
        return None  # nothing to decide
    return f"""You are the Time-Series Cleaning agent of an ML platform.
Choose how to fill missing points of a regular timeline: "linear" (interpolate between neighbours,
for smooth measurements), "ffill" (repeat the last value, for levels that stay until they change),
or "zero" (no record means nothing happened, e.g. sales or counts). Then choose "smooth" (replace
unusual values with the local median) only if they look like recording errors and are few; otherwise
"keep" them, because real spikes (holidays, promotions) carry information.
{DATA_RULE}

{data_block(evidence)}

Reply with ONLY a JSON object:
{{"fill_method": "linear|ffill|zero", "outliers": "keep|smooth", "reason": "one sentence"}}"""


def fallback(state, evidence: dict) -> TsCleaningPlan:
    smooth = 0 < evidence["outlier_share"] <= SMOOTH_MAX_SHARE
    return TsCleaningPlan(fill_method="linear", outliers="smooth" if smooth else "keep",
                          reason="interpolate gaps; " + ("few unusual values are smoothed" if smooth
                                                         else "unusual values are kept"))


def validate(state, evidence: dict, plan: TsCleaningPlan):
    return plan, []  # every Literal value is allowed for every series


SPEC = AgentSpec(name="ts_cleaning", version=1, output_model=TsCleaningPlan, analyze=analyze, prompt=prompt,
                 fallback=fallback, validate=validate)
