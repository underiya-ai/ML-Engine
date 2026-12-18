"""Scaling Agent: one scaler per numeric feature of the encoded data (binary 0/1 columns are skipped)."""

import pandas as pd

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.guards import split_target_actions
from app.agents.schemas import ScalingAction, ScalingPlan
from app.agents.tabular.context import output
from app.services.analysis.stats import iqr_bounds
from app.services.tabular_io import read_table

ROBUST_OUTLIER_PCT = 5.0


def analyze(state) -> dict:
    df = read_table(state.artifacts["encoded"]["path"])
    roles = {c["column"]: c["role"] for c in output(state, "column_roles").get("columns", [])}
    columns = []
    for name in df.columns:
        series = df[name]
        if (name == state.target_column or roles.get(name) in ("identifier",)
                or not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series)):
            continue
        values = series.dropna()
        if values.nunique() <= 2:
            continue  # one-hot / binary flags stay 0/1
        _, _, outliers = iqr_bounds(values)
        columns.append({"column": name, "min": float(values.min()), "max": float(values.max()),
                        "std": round(float(values.std()), 4), "skewness": round(float(values.skew()), 2),
                        "outlier_pct": round(100 * outliers / max(len(values), 1), 2)})
    return {"columns": columns}


def prompt(state, evidence: dict) -> str | None:
    if not evidence["columns"]:
        return None
    return f"""You are the Scaling agent of an ML platform.
Choose ONE scaler for each numeric column:
- standard: (x - mean) / std, roughly symmetric data
- robust: median and IQR, data with outliers
- minmax: range 0-1
- maxabs: range -1..1, keeps zeros (sparse data)
- keep: do not scale
{DATA_RULE}

{data_block(evidence["columns"])}

Reply with ONLY a JSON object:
{{"actions": [{{"column": "name", "method": "standard|robust|minmax|maxabs|keep", "reason": "short"}}]}}"""


def _default(column: dict) -> ScalingAction:
    if column["outlier_pct"] > ROBUST_OUTLIER_PCT:
        return ScalingAction(column=column["column"], method="robust", reason="many outliers")
    return ScalingAction(column=column["column"], method="standard", reason="default scaler")


def fallback(state, evidence: dict) -> ScalingPlan:
    return ScalingPlan(actions=[_default(c) for c in evidence["columns"]])


def validate(state, evidence: dict, plan: ScalingPlan):
    columns = {c["column"]: c for c in evidence["columns"]}
    allowed, rejected = split_target_actions([a.model_dump() for a in plan.actions], state.target_column, "method")
    actions, seen = [], set()
    for raw in allowed:
        action = ScalingAction(**raw)
        if action.column not in columns:
            rejected.append({"item": raw, "reason": "not a numeric feature of the encoded data"})
            continue
        if action.column in seen:
            continue
        seen.add(action.column)
        actions.append(action)
    for name, column in columns.items():
        if name not in seen:
            default = _default(column)
            default.reason = f"default policy: {default.reason}"
            actions.append(default)
    return ScalingPlan(actions=actions), rejected


SPEC = AgentSpec(name="scaling", version=1, output_model=ScalingPlan, analyze=analyze, prompt=prompt,
                 fallback=fallback, validate=validate)
