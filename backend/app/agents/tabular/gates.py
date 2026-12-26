"""
Approval gates: the workflow stops before every executor and asks a human.

Each gate offers approve, approve with edits, or reject. Edits go through the same rules
as LLM plans (target guard, method fits the column, column exists), so a person cannot
do through the UI what an agent is not allowed to do. The service validates an edit
BEFORE resuming (400 with reasons); the gate validates it again after resuming.
"""

import math

from langgraph.types import interrupt

from app.agents.base import step_run
from app.agents.guards import split_target_actions
from app.agents.schemas import EncodingPlan, ScalingPlan
from app.agents.tabular import encoding, scaling, training_gate
from app.agents.tabular.context import column_profiles, load_profile, output


GATE_NODES = {
    "cleaning_plan": "approve_cleaning",
    "encoding_plan": "approve_encoding",
    "scaling_plan": "approve_scaling",
    "training_plan": "approve_training",
}
PLAN_AGENT = {"cleaning_plan": "data_cleaning", "encoding_plan": "encoding", "scaling_plan": "scaling",
              "training_plan": "model_selection"}
OUTLIER_ACTIONS = {"iqr_clip": "handle_outliers", "log1p": "transform_skewness"}
ENCODING_METHODS = ["one_hot", "ordinal", "label", "frequency", "binary", "keep", "drop"]
SCALING_METHODS = ["standard", "robust", "minmax", "maxabs", "keep", "drop"]


# --- cleaning ----------------------------------------------------------------------

DROP = "drop_column"   # a method choice too: instead of fixing a column, remove it


def _cleaning_options(step: dict, profiles: dict) -> list[str]:
    """Methods the user may pick for this step ([] = only enable / disable)."""
    profile = profiles.get(step.get("column") or "", {})
    if step["action"] == "fill_missing":
        fills = ["median", "mean", "mode", "constant"] if profile.get("kind") == "numeric" else ["mode", "constant"]
        return fills + [DROP]
    if step["action"] in ("handle_outliers", "transform_skewness"):
        stats = profile.get("stats") or {}
        no_negatives = (stats.get("negatives") or 0) == 0 and (stats.get("min") or 0) >= 0
        return (["iqr_clip", "log1p"] if no_negatives else ["iqr_clip"]) + [DROP]
    return []


def _cleaning_impact(step: dict, profiles: dict, overview: dict) -> str:
    profile = profiles.get(step.get("column") or "", {})
    action = step["action"]
    if action == "fill_missing":
        return f"{profile.get('missing', 0)} cells filled"
    if action == "drop_missing_rows":
        return f"up to {profile.get('missing', 0)} rows removed"
    if action == "drop_duplicates":
        return f"{overview.get('duplicate_rows', 0)} duplicate rows removed"
    if action == "handle_outliers":
        return f"{(profile.get('outliers') or {}).get('count', 0)} values capped"
    if action == "transform_skewness":
        return "every value becomes log(1 + x)"
    if action == "drop_column":
        return "column removed (decided at review)"
    return ""


def cleaning_payload(state) -> dict:
    eda = load_profile(state, "eda", state.target_column)
    profiles, overview = column_profiles(eda), eda.get("overview", {})
    steps = []
    for index, step in enumerate(output(state, "data_cleaning").get("actions", [])):
        steps.append({
            **step,
            "index": index,
            "options": _cleaning_options(step, profiles),
            "locked": step["action"] == "drop_column",
            "impact": _cleaning_impact(step, profiles, overview),
        })
    return {"steps": steps, "rows": overview.get("rows"), "columns": overview.get("columns")}


def validate_cleaning(state, edits: dict | None) -> tuple[list[dict], list[dict]]:
    """edits = {"steps": [{"index", "enabled", "method", "value"}]}; unlisted steps stay as proposed."""

    steps = output(state, "data_cleaning").get("actions", [])
    profiles = column_profiles(load_profile(state, "eda", state.target_column))
    changes = {e.get("index"): e for e in (edits or {}).get("steps", [])}
    final, errors = [], []

    for index, step in enumerate(steps):
        change = changes.pop(index, None)
        if change is None:
            final.append(step)
            continue
        where = {"index": index, "column": step.get("column"), "action": step["action"]}

        if change.get("enabled", True) is False:
            if step["action"] == "drop_column":
                errors.append({**where, "reason": "column removal was decided at review; it cannot be undone here"})
                final.append(step)
            continue

        method = change.get("method", step.get("method"))
        value = change.get("value", step.get("value"))
        updated = dict(step)
        if method != step.get("method"):
            options = _cleaning_options(step, profiles)
            if method not in options:
                errors.append({**where, "reason": f"method '{method}' is not allowed here (allowed: {options or 'none'})"})
                final.append(step)
                continue
            if method == DROP:
                final.append({"action": DROP, "column": step.get("column"), "method": None, "value": None,
                              "source": "user", "reason": "dropped at approval"})
                continue
            updated.update(method=method, source="user", reason="changed at approval")
            if step["action"] in ("handle_outliers", "transform_skewness"):
                updated["action"] = OUTLIER_ACTIONS[method]
        if updated["action"] == "fill_missing" and updated.get("method") == "constant":
            if value in (None, ""):
                errors.append({**where, "reason": "a constant fill needs a value"})
                final.append(step)
                continue
            updated["value"] = str(value)
        final.append(updated)

    for index in changes:
        errors.append({"index": index, "reason": "unknown step"})

    # A dropped column needs no other step (they would act on a column that is gone); one drop each
    dropped, kept = set(), []
    for step in final:
        if step["action"] == DROP:
            if step.get("column") not in dropped:
                dropped.add(step.get("column"))
                kept.append(step)
    final = kept + [s for s in final if s["action"] != DROP and s.get("column") not in dropped] \
        if dropped else final

    final, rejected = split_target_actions(final, state.target_column, "action")
    errors += [{"column": r["item"].get("column"), "action": r["item"].get("action"), "reason": r["reason"]}
               for r in rejected]
    return final, errors


# --- encoding / scaling ------------------------------------------------------------

def _method_gate(kind: str):
    spec, model, methods = {
        "encoding_plan": (encoding.SPEC, EncodingPlan, ENCODING_METHODS),
        "scaling_plan": (scaling.SPEC, ScalingPlan, SCALING_METHODS),
    }[kind]
    return spec, model, methods


def _droppable(kind: str, state) -> set[str]:
    """Columns a person may drop at this gate: the dataset's own columns (scaling also sees columns
    made by one-hot / binary encoding, which are not columns of the data the model is trained on)."""
    original = set(column_profiles(load_profile(state, "eda", state.target_column)))
    return original - {state.target_column}


def method_payload(kind: str, state) -> dict:
    spec, _, methods = _method_gate(kind)
    evidence = {c["column"]: c for c in spec.analyze(state)["columns"]}
    droppable = _droppable(kind, state)
    actions = []
    for action in output(state, PLAN_AGENT[kind]).get("actions", []):
        info = evidence.get(action["column"], {})
        new_columns = 0
        if kind == "encoding_plan" and info:
            unique = info.get("unique", 0)
            new_columns = {"one_hot": unique, "binary": math.ceil(math.log2(unique + 1)) if unique else 0}.get(
                action["method"], 0)
        options = methods if action["column"] in droppable else [m for m in methods if m != "drop"]
        actions.append({**action, "options": options, "evidence": info, "new_columns": new_columns})
    return {"actions": actions}


def validate_methods(kind: str, state, edits: dict | None) -> tuple[list[dict], list[dict]]:
    """edits = {"actions": [{"column", "method"}]}; unlisted columns stay as proposed."""

    spec, model, methods = _method_gate(kind)
    proposed = output(state, PLAN_AGENT[kind]).get("actions", [])
    changes = {e.get("column"): e for e in (edits or {}).get("actions", [])}
    errors = [{"column": c, "reason": f"method '{e.get('method')}' is not one of {methods}"}
              for c, e in changes.items() if e.get("method") not in methods]
    if errors:
        return proposed, errors

    # "drop": only a person removes a column here (agents never propose it); target stays protected
    drops = [c for c, e in changes.items() if e.get("method") == "drop"]
    plan_columns = {a["column"] for a in proposed}
    for column in drops:
        if column == state.target_column:
            errors.append({"column": column, "reason": "the target column cannot be dropped"})
        elif column not in plan_columns:
            errors.append({"column": column, "reason": "column is not part of this plan"})
        elif column not in _droppable(kind, state):
            errors.append({"column": column, "reason": "this column was made by the encoding step; drop the "
                                                       "original column at the encoding approval instead"})
    if errors:
        return proposed, errors
    for column in drops:
        changes.pop(column)

    merged = []
    for action in proposed:
        if action["column"] in drops:
            continue
        change = changes.pop(action["column"], None)
        if change and change["method"] != action["method"]:
            merged.append({**action, "method": change["method"], "reason": "changed at approval"})
        else:
            merged.append(action)
    errors += [{"column": c, "reason": "column is not part of this plan"} for c in changes]

    plan, rejected = spec.validate(state, spec.analyze(state), model.model_validate({"actions": merged}))
    errors += [{"column": r["item"].get("column"), "reason": r["reason"]} for r in rejected]
    final = [a.model_dump() for a in plan.actions if a.column not in drops]   # the rules re-add defaults
    final += [{"column": c, "method": "drop", "reason": "dropped at approval", "source": "user"} for c in drops]
    return final, errors


# --- shared --------------------------------------------------------------------------

def proposed_plan(kind: str, state):
    """What the agents proposed for this gate (to tell whether the human edited it)."""
    if kind == "training_plan":
        return training_gate.proposed(state)
    return output(state, PLAN_AGENT[kind]).get("actions", [])


def payload(kind: str, state) -> dict:
    if kind == "training_plan":
        body = training_gate.payload(state)
    else:
        body = cleaning_payload(state) if kind == "cleaning_plan" else method_payload(kind, state)
    return {"type": "approval", "kind": kind, "plan_source": (state.agents.get(PLAN_AGENT[kind]) or {}).get("source"),
            "target_column": state.target_column, **body}


def validate_edit(kind: str, state, edits: dict | None) -> tuple[list[dict], list[dict]]:
    if kind == "cleaning_plan":
        return validate_cleaning(state, edits)
    if kind == "training_plan":
        return training_gate.validate(state, edits)
    return validate_methods(kind, state, edits)


def require_decision(decision, kind: str) -> None:
    """
    A gate only passes on an explicit human decision made for THIS gate. Defence in depth:
    the service resumes by interrupt id, so a value meant for one gate can never be replayed
    into the next one (LangGraph reuses the last resume value after a failed subgraph is
    re-entered if resume values are not keyed by interrupt id).
    """
    if not isinstance(decision, dict) or decision.get("action") not in ("approve", "reject") \
            or decision.get("kind") != kind:
        raise ValueError(f"No valid human decision for the {kind} approval; the workflow will not continue")


def gate_node(kind: str):
    name = GATE_NODES[kind]

    def node(state) -> dict:
        decision = interrupt(payload(kind, state))
        require_decision(decision, kind)
        comment = decision.get("comment")
        with step_run(name, state, source="human") as step:
            if decision.get("action") == "reject":
                step.output = {"action": "reject", "comment": comment}
                return {"cancelled": {"at": kind, "comment": comment}}

            final, errors = validate_edit(kind, state, decision.get("plan"))
            if errors:  # the service validates first, so this only happens if the data changed in between
                raise ValueError(f"Approval edit for {kind} is invalid: {errors}")
            edited = final != proposed_plan(kind, state)
            step.output = {"action": "approve", "edited": edited, "actions": final, "comment": comment}
        return {"approved": {kind: {"actions": final, "edited": edited, "comment": comment}}}

    node.__name__ = name
    return node


def route_after(kind: str, next_node: str):
    def route(state) -> str:
        return "__end__" if state.cancelled else next_node
    route.__name__ = f"after_{GATE_NODES[kind]}"
    return route
