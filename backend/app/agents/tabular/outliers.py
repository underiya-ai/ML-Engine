"""Outlier Detection Agent: IQR evidence per numeric feature; the LLM picks a treatment."""

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.guards import split_target_actions
from app.agents.schemas import OutlierAction, OutlierPlan
from app.agents.tabular.context import load_profile, output, removed_columns

HIGH_SKEW = 2.0
MIN_OUTLIER_PCT = 1.0


def analyze(state) -> dict:
    eda = load_profile(state, "eda", state.target_column)
    removed = removed_columns(state)
    roles = {c["column"]: c["role"] for c in output(state, "column_roles").get("columns", [])}
    columns = []
    for c in eda.get("columns", []):
        name = c["name"]
        if (c["kind"] != "numeric" or name in removed or name == state.target_column
                or roles.get(name) in ("identifier", "constant")):
            continue
        stats, outliers = c.get("stats") or {}, c.get("outliers") or {}
        skew = round(stats.get("skewness") or 0, 2)
        pct = outliers.get("percentage") or 0
        if pct < MIN_OUTLIER_PCT and abs(skew) < 1:
            continue
        columns.append({"column": name, "outlier_pct": pct, "skewness": skew, "min": stats.get("min"),
                        "max": stats.get("max"), "has_negatives": (stats.get("negatives") or 0) > 0})
    return {"columns": columns}


def prompt(state, evidence: dict) -> str | None:
    if not evidence["columns"]:
        return None
    return f"""You are the Outlier Detection agent of an ML platform.
For each numeric column choose ONE treatment:
- clip_iqr: cap values at the IQR fences (keeps every row)
- log1p: log(1 + x) to reduce strong right skew; ONLY if the column has no negative values
- keep: values are plausible (for example counts or prices with real extremes)
{DATA_RULE}

{data_block(evidence["columns"])}

Reply with ONLY a JSON object:
{{"actions": [{{"column": "name", "treatment": "clip_iqr|log1p|keep", "reason": "short"}}]}}"""


def _default(column: dict) -> OutlierAction:
    if abs(column["skewness"]) >= HIGH_SKEW and not column["has_negatives"] and (column["min"] or 0) >= 0:
        return OutlierAction(column=column["column"], treatment="log1p", reason="strong right skew, no negatives")
    if column["outlier_pct"] >= MIN_OUTLIER_PCT:
        return OutlierAction(column=column["column"], treatment="clip_iqr", reason="IQR outliers present")
    return OutlierAction(column=column["column"], treatment="keep", reason="no strong outliers")


def fallback(state, evidence: dict) -> OutlierPlan:
    return OutlierPlan(actions=[_default(c) for c in evidence["columns"]])


def validate(state, evidence: dict, plan: OutlierPlan):
    columns = {c["column"]: c for c in evidence["columns"]}
    allowed, rejected = split_target_actions([a.model_dump() for a in plan.actions], state.target_column, "treatment")
    actions, seen = [], set()

    for raw in allowed:
        action = OutlierAction(**raw)
        column = columns.get(action.column)
        reason = None
        if column is None:
            reason = "not a numeric feature with outliers or skew"
        elif action.treatment == "log1p" and (column["has_negatives"] or (column["min"] or 0) < 0):
            reason = "log1p cannot be used on negative values"
        if reason or action.column in seen:
            if reason:
                rejected.append({"item": raw, "reason": reason})
            continue
        seen.add(action.column)
        actions.append(action)

    for name, column in columns.items():
        if name not in seen:
            default = _default(column)
            default.reason = f"default policy: {default.reason}"
            actions.append(default)
    return OutlierPlan(actions=actions), rejected


SPEC = AgentSpec(name="outliers", version=1, output_model=OutlierPlan, analyze=analyze, prompt=prompt,
                 fallback=fallback, validate=validate)
