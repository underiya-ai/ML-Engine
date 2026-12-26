"""
Feature Engineering Agent: proposes a few new columns from simple, row-wise formulas.

The LLM only proposes (which op, which columns, why). Every proposal is checked: columns
exist and are features (never the target), arithmetic only on numeric columns, unique
names, at most MAX_FEATURES. Execution is deterministic (app/ml/features.py) and the user
can switch each feature off at the training approval.
"""

import re

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.schemas import FeatureAction, FeaturePlan
from app.agents.tabular.context import column_profiles, load_profile, output
from app.ml.features import output_names


MAX_FEATURES = 20
NAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,59}$")


def _usable_columns(state) -> dict[str, dict]:
    profiles = column_profiles(load_profile(state, "eda", state.target_column))
    removed = set((state.review or {}).get("columns_to_remove") or [])
    removed |= {a.get("column") for a in (state.approved.get("cleaning_plan") or {}).get("actions", [])
                if a.get("action") == "drop_column"}
    for kind in ("encoding_plan", "scaling_plan"):
        removed |= {a.get("column") for a in (state.approved.get(kind) or {}).get("actions", [])
                    if a.get("method") == "drop"}
    roles = {c["column"]: c["role"] for c in output(state, "column_roles").get("columns", [])}
    return {name: {**p, "role": roles.get(name)} for name, p in profiles.items()
            if name not in removed and name != state.target_column}


def analyze(state) -> dict:
    columns = []
    for name, p in _usable_columns(state).items():
        stats = p.get("stats") or {}
        columns.append({"column": name, "kind": p.get("kind"), "role": p.get("role"),
                        "unique": p.get("unique"), "min": stats.get("min"), "max": stats.get("max")})
    return {"columns": columns, "target": state.target_column,
            "problem_type": (state.review or {}).get("problem_type")}


def prompt(state, evidence: dict) -> str | None:
    if not evidence["columns"]:
        return None
    return f"""You are the Feature Engineering agent of an ML platform.
Propose at most 8 NEW feature columns that are likely to help predict "{evidence['target']}"
({evidence['problem_type']}). Only these operations exist:
- date_parts: one datetime column -> year, month, day, day of week
- ratio / difference / sum / product: two NUMERIC columns -> one new column
Rules: never use the target column; give each arithmetic feature a short snake_case name;
propose nothing if no formula makes sense (an empty list is a good answer).
{DATA_RULE}

{data_block(evidence["columns"])}

Reply with ONLY a JSON object:
{{"actions": [{{"op": "date_parts|ratio|difference|sum|product", "columns": ["a", "b"], "name": "new_name", "reason": "short"}}]}}"""


def fallback(state, evidence: dict) -> FeaturePlan:
    """Without an LLM: only the safe, obvious one (date parts of datetime columns)."""
    return FeaturePlan(actions=[FeatureAction(op="date_parts", columns=[c["column"]], reason="datetime column")
                                for c in evidence["columns"] if c["kind"] == "datetime"])


def validate(state, evidence: dict, plan: FeaturePlan):
    columns = {c["column"]: c for c in evidence["columns"]}
    taken = set(columns) | {state.target_column}
    actions, rejected = [], []
    for action in plan.actions:
        raw = action.model_dump()
        reason = None
        unknown = [c for c in action.columns if c not in columns]
        if state.target_column in action.columns:
            reason = "uses the target column (leakage)"
        elif unknown:
            reason = f"unknown or removed column(s): {', '.join(unknown)}"
        elif action.op == "date_parts":
            if len(action.columns) != 1 or columns[action.columns[0]]["kind"] != "datetime":
                reason = "date_parts needs exactly one datetime column"
        else:
            if len(action.columns) != 2 or action.columns[0] == action.columns[1]:
                reason = f"{action.op} needs two different columns"
            elif any(columns[c]["kind"] != "numeric" for c in action.columns):
                reason = f"{action.op} needs numeric columns"
            elif not action.name or not NAME_PATTERN.match(action.name):
                reason = "needs a short name: letters, digits, underscore"
        if reason is None:
            names = output_names(raw)
            if taken & set(names):
                reason = f"name already used: {', '.join(sorted(taken & set(names)))}"
            elif len(actions) >= MAX_FEATURES:
                reason = f"at most {MAX_FEATURES} features"
        if reason:
            rejected.append({"item": raw, "reason": reason})
            continue
        taken |= set(output_names(raw))
        actions.append(action)
    return FeaturePlan(actions=actions), rejected


SPEC = AgentSpec(name="feature_engineering", version=1, output_model=FeaturePlan, analyze=analyze, prompt=prompt,
                 fallback=fallback, validate=validate)
