"""
Tabular Lead Agent (LangGraph subgraph).

START → data_profiler → data_quality → column_roles → problem_identification
      → human_review (⏸ target + columns to remove)
      → missing_values ┐ (parallel)
      → outliers       ┘
      → data_cleaning → approve_cleaning (⏸) → cleaning_executor
      → encoding      → approve_encoding (⏸) → encoding_executor
      → scaling       → approve_scaling  (⏸) → scaling_executor
      → feature_engineering → model_selection (complexity profile + shortlist)
      → approve_training (⏸ the user picks the models, budget, metric, features)
      → training (CV + Optuna, live leaderboard) → evaluation (holdout) → recommendation → END

Agents only plan (validated Pydantic output); executors are deterministic pandas / sklearn
and run only the plan a human approved (possibly edited). Rejecting at any gate ends the
subgraph and the workflow becomes "cancelled".
"""

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agents.base import run_agent, step_run
from app.core.json_utils import to_jsonable
from app.agents.categorical_executor import categorical_handling_node
from app.agents.guards import check_target_preserved
from app.agents.scaling_executor import scaling_executor_node
from app.agents.schemas import ReviewDecision
from app.agents.tabular import (cleaning, column_roles, encoding, features, gates, missing_values,
                                model_selection, outliers, problem, profiler, quality, recommendation, scaling,
                                training)
from app.agents.tabular.context import column_profiles, load_profile, output
from app.agents.tabular.rules import HIGH_MISSING_PCT, can_be_target, problem_type_for
from app.services.cleaning import clean_dataset
from app.services.tabular_io import table_columns
from app.workflows.ml_state import WorkflowState


REVIEW_NODE = "human_review"
SPECS = {spec.name: spec for spec in (profiler.SPEC, quality.SPEC, column_roles.SPEC, problem.SPEC,
                                      missing_values.SPEC, outliers.SPEC, cleaning.SPEC, encoding.SPEC,
                                      scaling.SPEC, features.SPEC, model_selection.SPEC, recommendation.SPEC)}
# Agents whose evidence the next step needs (the training approval shows the complexity profile)
KEEP_EVIDENCE = {"model_selection"}


def agent_node(name: str):
    def node(state: WorkflowState) -> dict:
        outcome = run_agent(SPECS[name], state)
        result = outcome.as_state()
        if name in KEEP_EVIDENCE:
            result["evidence"] = to_jsonable(outcome.evidence)
        return {"agents": {name: result}}
    node.__name__ = name
    return node


# --- human review --------------------------------------------------------------

def review_payload(state: WorkflowState) -> dict:
    roles = output(state, "column_roles").get("columns", [])
    found = output(state, "problem_identification")
    profiles = column_profiles(load_profile(state, "eda", state.target_column))
    target = found.get("target_column")

    suggested = []
    for item in roles:
        name, profile = item["column"], profiles.get(item["column"], {})
        if name == target:
            continue
        if item["role"] in ("identifier", "constant"):
            suggested.append({"column": name, "reason": f"role: {item['role']}"})
        elif (profile.get("missing_percentage") or 0) >= HIGH_MISSING_PCT:
            suggested.append({"column": name, "reason": f"{profile['missing_percentage']}% missing"})

    return {
        "type": "review",
        "message": "Confirm the target column and choose the columns to remove",
        "columns": roles,
        "suggested_removals": suggested,
        "target": {
            "current": target,
            "source": state.target_source or ("agent" if target else None),
            "problem_type": found.get("problem_type"),
            "candidates": found.get("candidates", []),
            "allowed": [name for name, p in profiles.items() if can_be_target(p)],
        },
    }


def human_review(state: WorkflowState) -> dict:
    payload = review_payload(state)
    decision = interrupt(payload)
    gates.require_decision(decision, "review")

    if decision.get("action") == "reject":
        with step_run(REVIEW_NODE, state, source="human") as step:
            step.output = {"action": "reject", "comment": decision.get("comment")}
        return {"cancelled": {"at": "review", "comment": decision.get("comment")}}
    current = payload["target"]["current"]
    target = decision["target_column"] if "target_column" in decision else current
    target = target or None
    columns = [c for c in dict.fromkeys(decision.get("columns_to_remove") or []) if c != target]

    profiles = column_profiles(load_profile(state, "eda", state.target_column))
    result = ReviewDecision(
        columns_to_remove=columns,
        target_column=target,
        problem_type=problem_type_for(profiles.get(target)) if target else "clustering",
        target_changed_by_user=target != current,
    )
    with step_run(REVIEW_NODE, state, source="human") as step:
        step.output = {"action": "approve", **result.model_dump(), "comment": decision.get("comment")}

    if target == state.target_column and state.target_source == "user":
        source = "user"
    else:
        source = "user" if result.target_changed_by_user else ("agent_confirmed" if target else None)
    return {"review": result.model_dump(), "target_column": target, "target_source": source}


# --- executors (deterministic) ----------------------------------------------

def _columns(path: str, encoding: str | None = None) -> list[str]:
    return table_columns(path, encoding=encoding)


def _public(report: dict) -> dict:
    return {k: v for k, v in report.items() if not k.endswith("_file_path")}


def _approved(state: WorkflowState, kind: str) -> dict:
    """The plan a human approved at the gate; executors never run an unapproved plan."""
    plan = state.approved.get(kind)
    if plan is None:
        raise RuntimeError(f"No approved {kind}: the executor cannot run")
    return {"actions": plan["actions"]}


def cleaning_executor(state: WorkflowState) -> dict:
    roles = output(state, "column_roles").get("columns", [])
    with step_run("cleaning_executor", state) as step:
        before = _columns(state.file_path, state.file_encoding)
        report = clean_dataset(
            file_path=state.file_path,
            cleaning_plan=_approved(state, "cleaning_plan"),
            column_identifier={"columns": [{"column": r["column"], "role": r["role"]} for r in roles]},
            output_dir=state.output_dir,
            encoding=state.file_encoding,
        )
        check_target_preserved(before, _columns(report["cleaned_file_path"]), state.target_column)
        step.output = _public(report)
    return {"artifacts": {"cleaned": {"path": report["cleaned_file_path"], "report": _public(report)}}}


def encoding_executor(state: WorkflowState) -> dict:
    source = state.artifacts["cleaned"]["path"]
    with step_run("encoding_executor", state) as step:
        result = categorical_handling_node({
            "cleaned_file_path": source,
            "categorical_encoding_plan": _approved(state, "encoding_plan"),
            "output_dir": state.output_dir,
        })
        check_target_preserved(_columns(source), _columns(result["encoded_file_path"]), state.target_column)
        step.output = _public(result["categorical_handling_state"])
    return {"artifacts": {"encoded": {"path": result["encoded_file_path"], "report": step.output}}}


def scaling_executor(state: WorkflowState) -> dict:
    source = state.artifacts["encoded"]["path"]
    with step_run("scaling_executor", state) as step:
        result = scaling_executor_node({
            "encoded_file_path": source,
            "scaling_plan": _approved(state, "scaling_plan"),
            "output_dir": state.output_dir,
        })
        check_target_preserved(_columns(source), _columns(result["scaled_file_path"]), state.target_column)
        step.output = _public(result["scaling_state"])
    return {"artifacts": {"scaled": {"path": result["scaled_file_path"], "report": step.output}}}


# --- graph ------------------------------------------------------------------------

def after_review(state: WorkflowState):
    return END if state.cancelled else ["missing_values", "outliers"]


def build_tabular_graph():
    graph = StateGraph(WorkflowState)
    for name in SPECS:
        graph.add_node(name, agent_node(name))
    graph.add_node(REVIEW_NODE, human_review)
    for kind, node in gates.GATE_NODES.items():
        graph.add_node(node, gates.gate_node(kind))
    graph.add_node("training", training.training)
    graph.add_node("evaluation", training.evaluation)
    graph.add_node("cleaning_executor", cleaning_executor)
    graph.add_node("encoding_executor", encoding_executor)
    graph.add_node("scaling_executor", scaling_executor)

    graph.add_edge(START, "data_profiler")
    graph.add_edge("data_profiler", "data_quality")
    graph.add_edge("data_quality", "column_roles")
    graph.add_edge("column_roles", "problem_identification")
    graph.add_edge("problem_identification", REVIEW_NODE)
    # fan-out after the review (both run in the same step), or stop if the user rejected
    graph.add_conditional_edges(REVIEW_NODE, after_review, ["missing_values", "outliers", END])
    graph.add_edge(["missing_values", "outliers"], "data_cleaning")  # join: waits for both

    for plan_node, kind, executor, following in (
        ("data_cleaning", "cleaning_plan", "cleaning_executor", "encoding"),
        ("encoding", "encoding_plan", "encoding_executor", "scaling"),
        ("scaling", "scaling_plan", "scaling_executor", "feature_engineering"),
        ("model_selection", "training_plan", "training", "evaluation"),
    ):
        gate = gates.GATE_NODES[kind]
        graph.add_edge(plan_node, gate)
        graph.add_conditional_edges(gate, gates.route_after(kind, executor), [executor, END])
        graph.add_edge(executor, following)
    graph.add_edge("feature_engineering", "model_selection")
    graph.add_edge("evaluation", "recommendation")
    graph.add_edge("recommendation", END)

    return graph.compile()  # the parent graph's checkpointer is used
