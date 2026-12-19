"""Encoding Agent: one encoding method per non-numeric feature of the cleaned data."""

import pandas as pd

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.guards import split_target_actions
from app.agents.schemas import EncodingAction, EncodingPlan
from app.agents.tabular.context import output
from app.services.tabular_io import read_table

ONE_HOT_MAX_UNIQUE = 10      # default policy
ONE_HOT_HARD_LIMIT = 50      # above this one-hot is rejected (too many new columns)
KEEP_ROLES = ("datetime", "text")  # handled by feature engineering or left out of training


def analyze(state) -> dict:
    df = read_table(state.artifacts["cleaned"]["path"])
    roles = {c["column"]: c["role"] for c in output(state, "column_roles").get("columns", [])}
    columns = []
    for name in df.columns:
        if name == state.target_column or pd.api.types.is_numeric_dtype(df[name]):
            continue
        values = df[name].dropna()
        columns.append({"column": name, "role": roles.get(name), "unique": int(values.nunique()),
                        "samples": [str(v) for v in values.unique()[:5]]})
    return {"columns": columns}


def prompt(state, evidence: dict) -> str | None:
    if not evidence["columns"]:
        return None
    return f"""You are the Encoding agent of an ML platform.
Choose ONE encoding for each non-numeric column:
- one_hot: few categories with no order (at most {ONE_HOT_HARD_LIMIT} unique values)
- ordinal: categories with a natural order (low < medium < high)
- label: integer codes, for tree models
- frequency: many categories; replace each value with its frequency
- binary: many categories, compact binary columns
- keep: leave as is (ONLY for datetime or free-text columns)
{DATA_RULE}

{data_block(evidence["columns"])}

Reply with ONLY a JSON object:
{{"actions": [{{"column": "name", "method": "one_hot|ordinal|label|frequency|binary|keep", "reason": "short"}}]}}"""


def _default(column: dict) -> EncodingAction:
    if column["unique"] <= ONE_HOT_MAX_UNIQUE:
        return EncodingAction(column=column["column"], method="one_hot", reason="few categories")
    return EncodingAction(column=column["column"], method="frequency", reason="many categories")


def fallback(state, evidence: dict) -> EncodingPlan:
    return EncodingPlan(actions=[_default(c) for c in evidence["columns"]])


def validate(state, evidence: dict, plan: EncodingPlan):
    columns = {c["column"]: c for c in evidence["columns"]}
    allowed, rejected = split_target_actions([a.model_dump() for a in plan.actions], state.target_column, "method")
    actions, seen = [], set()
    for raw in allowed:
        action = EncodingAction(**raw)
        column = columns.get(action.column)
        reason = None
        if column is None:
            reason = "not a non-numeric feature of the cleaned data"
        elif action.method == "one_hot" and column["unique"] > ONE_HOT_HARD_LIMIT:
            reason = f"one_hot would create {column['unique']} columns"
        elif action.method == "keep" and column.get("role") not in KEEP_ROLES:
            # Models need numbers: a categorical column left as text would break training
            reason = "a categorical column must be encoded to numbers ('keep' is only for datetime / text columns)"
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
    return EncodingPlan(actions=actions), rejected


SPEC = AgentSpec(name="encoding", version=1, output_model=EncodingPlan, analyze=analyze, prompt=prompt,
                 fallback=fallback, validate=validate)
