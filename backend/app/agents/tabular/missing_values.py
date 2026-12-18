"""Missing Value Agent: one fill strategy per column with missing values."""

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.guards import split_target_actions
from app.agents.schemas import MissingValueAction, MissingValuePlan
from app.agents.tabular.context import load_profile, removed_columns

MAX_DROP_ROWS_PCT = 5.0   # dropping rows is only allowed when few rows are affected


def analyze(state) -> dict:
    eda = load_profile(state, "eda", state.target_column)
    removed = removed_columns(state)
    columns = []
    for c in eda.get("columns", []):
        if not c.get("missing") or c["name"] in removed:
            continue
        item = {"column": c["name"], "kind": c["kind"], "missing_pct": c.get("missing_percentage"),
                "unique": c.get("unique"), "is_target": c["name"] == state.target_column}
        if c.get("stats"):
            item["skewness"] = round(c["stats"].get("skewness") or 0, 2)
        columns.append(item)
    return {"columns": columns}


def prompt(state, evidence: dict) -> str | None:
    if not evidence["columns"]:
        return None
    return f"""You are the Missing Value agent of an ML platform.
Choose ONE strategy for each column below:
- median: numeric columns, robust to outliers and skew
- mean: numeric columns with a symmetric distribution
- mode: categorical / boolean columns
- constant: fill with a fixed value (give "value"), e.g. "Unknown" for categories
- drop_rows: remove rows where this column is missing (only when very few rows are missing)
- keep: leave missing values as they are
For the target column (is_target=true) use only drop_rows or keep: never fill a target.
{DATA_RULE}

{data_block(evidence["columns"])}

Reply with ONLY a JSON object:
{{"actions": [{{"column": "name", "strategy": "median|mean|mode|constant|drop_rows|keep", "value": null, "reason": "short"}}]}}"""


def _default(column: dict) -> MissingValueAction:
    if column["is_target"]:
        return MissingValueAction(column=column["column"], strategy="drop_rows",
                                  reason="unlabelled rows cannot be used for training")
    if column["kind"] == "numeric":
        return MissingValueAction(column=column["column"], strategy="median", reason="numeric: median is robust")
    return MissingValueAction(column=column["column"], strategy="mode", reason="most frequent value")


def fallback(state, evidence: dict) -> MissingValuePlan:
    return MissingValuePlan(actions=[_default(c) for c in evidence["columns"]])


def validate(state, evidence: dict, plan: MissingValuePlan):
    columns = {c["column"]: c for c in evidence["columns"]}
    allowed, rejected = split_target_actions([a.model_dump() for a in plan.actions], state.target_column, "strategy")
    actions, seen = [], set()

    for raw in allowed:
        action = MissingValueAction(**raw)
        column = columns.get(action.column)
        reason = None
        if column is None:
            reason = "column has no missing values or was removed"
        elif action.strategy in ("median", "mean") and column["kind"] != "numeric":
            reason = f"{action.strategy} needs a numeric column"
        elif action.strategy == "constant" and action.value in (None, ""):
            reason = "strategy constant needs a value"
        elif action.strategy == "drop_rows" and not column["is_target"] and (column["missing_pct"] or 0) > MAX_DROP_ROWS_PCT:
            reason = f"dropping rows would remove {column['missing_pct']}% of the data"
        if reason or action.column in seen:
            if reason:
                rejected.append({"item": raw, "reason": reason})
            continue
        seen.add(action.column)
        actions.append(action)

    for name, column in columns.items():  # rejected or forgotten columns get the default policy
        if name not in seen:
            default = _default(column)
            default.reason = f"default policy: {default.reason}"
            actions.append(default)
    return MissingValuePlan(actions=actions), rejected


SPEC = AgentSpec(name="missing_values", version=1, output_model=MissingValuePlan, analyze=analyze, prompt=prompt,
                 fallback=fallback, validate=validate)
