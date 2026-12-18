"""Column Roles Agent: the LLM labels every column; rules check and complete the answer."""

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.schemas import ColumnRoleItem, ColumnRoles
from app.agents.tabular.context import column_profiles, load_profile
from app.agents.tabular.rules import kind_to_role

MAX_COLUMNS_IN_PROMPT = 120


def analyze(state) -> dict:
    eda = load_profile(state, "eda", state.target_column)
    return {"columns": [
        {"name": c["name"], "kind": c["kind"], "dtype": c.get("dtype"), "unique_pct": c.get("unique_percentage"),
         "missing_pct": c.get("missing_percentage"), "samples": (c.get("sample_values") or [])[:3]}
        for c in eda.get("columns", [])
    ]}


def prompt(state, evidence: dict) -> str | None:
    if not evidence["columns"] or len(evidence["columns"]) > MAX_COLUMNS_IN_PROMPT:
        return None  # very wide tables use the kind-based rules (prompt would be too large)
    target_note = (f"The target column is '{state.target_column}': give it role \"target\"."
                   if state.target_column else "No target is known yet: do not use the role \"target\".")
    return f"""You are the Column Roles agent of an ML platform.
Give every column exactly one role:
identifier (row/entity ids, names, free-form keys), numerical_feature, categorical_feature,
datetime, text (long free text), boolean, constant, target.
{target_note}
{DATA_RULE}

{data_block(evidence["columns"])}

Reply with ONLY a JSON object:
{{"columns": [{{"column": "name", "role": "one of the roles", "confidence": "high|medium|low", "reason": "short"}}],
  "warnings": ["optional short warnings"]}}"""


def fallback(state, evidence: dict) -> ColumnRoles:
    items = [ColumnRoleItem(column=c["name"], role="target" if c["name"] == state.target_column else kind_to_role(c["kind"]),
                            confidence="medium", reason=f"detected kind: {c['kind']}")
             for c in evidence["columns"]]
    return ColumnRoles(columns=items)


def validate(state, evidence: dict, output: ColumnRoles):
    known = {c["name"]: c for c in evidence["columns"]}
    rejected, seen, items = [], set(), []

    for item in output.columns:
        if item.column not in known:
            rejected.append({"item": item.model_dump(), "reason": "column does not exist"})
            continue
        if item.column in seen:
            continue
        if item.role == "target" and item.column != state.target_column:
            rejected.append({"item": item.model_dump(),
                             "reason": "the target is decided by problem identification and the user"})
            item = ColumnRoleItem(column=item.column, role=kind_to_role(known[item.column]["kind"]),
                                  confidence="medium", reason="kind-based role")
        if item.column == state.target_column and item.role != "target":
            item = ColumnRoleItem(column=item.column, role="target", confidence="high", reason="selected target")
        seen.add(item.column)
        items.append(item)

    for name, column in known.items():  # every column must have a role
        if name not in seen:
            items.append(ColumnRoleItem(column=name, role="target" if name == state.target_column else kind_to_role(column["kind"]),
                                        confidence="low", reason="not labelled by the LLM; kind-based default"))

    order = list(known)
    items.sort(key=lambda i: order.index(i.column))
    return ColumnRoles(columns=items, warnings=output.warnings[:10]), rejected


SPEC = AgentSpec(name="column_roles", version=1, output_model=ColumnRoles, analyze=analyze, prompt=prompt,
                 fallback=fallback, validate=validate)
