"""
Tabular Lead Agent (LangGraph subgraph).

START → data_profiler → data_quality → column_roles → problem_identification
      → human_review (⏸ interrupt: target + columns to remove)
      → missing_values ┐ (parallel)
      → outliers       ┘
      → data_cleaning → cleaning_executor → encoding → encoding_executor
      → scaling → scaling_executor → END

Agents only plan (validated Pydantic output); executors are deterministic pandas / sklearn.
"""

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agents.base import record_rules_step, run_agent, step_run
from app.agents.categorical_executor import categorical_handling_node
from app.agents.guards import check_target_preserved
from app.agents.scaling_executor import scaling_executor_node
from app.agents.schemas import ReviewDecision
from app.agents.tabular import (cleaning, column_roles, encoding, missing_values, outliers, problem, profiler,
                                quality, scaling)
from app.agents.tabular.context import column_profiles, load_profile, output
from app.agents.tabular.rules import HIGH_MISSING_PCT, can_be_target, problem_type_for
from app.services.cleaning import clean_dataset
from app.services.tabular_io import table_columns
from app.workflows.ml_state import WorkflowState


REVIEW_NODE = "human_review"
SPECS = {spec.name: spec for spec in (profiler.SPEC, quality.SPEC, column_roles.SPEC, problem.SPEC,
                                      missing_values.SPEC, outliers.SPEC, cleaning.SPEC, encoding.SPEC,
                                      scaling.SPEC)}


def agent_node(name: str):
    def node(state: WorkflowState) -> dict:
        return {"agents": {name: run_agent(SPECS[name], state).as_state()}}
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

    if isinstance(decision, list):  # old clients send only the column list
        decision = {"columns_to_remove": decision}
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
    record_rules_step(REVIEW_NODE, state, result.model_dump())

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


def cleaning_executor(state: WorkflowState) -> dict:
    roles = output(state, "column_roles").get("columns", [])
    with step_run("cleaning_executor", state) as step:
        before = _columns(state.file_path, state.file_encoding)
        report = clean_dataset(
            file_path=state.file_path,
            cleaning_plan=output(state, "data_cleaning"),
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
            "categorical_encoding_plan": output(state, "encoding"),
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
            "scaling_plan": output(state, "scaling"),
            "output_dir": state.output_dir,
        })
        check_target_preserved(_columns(source), _columns(result["scaled_file_path"]), state.target_column)
        step.output = _public(result["scaling_state"])
    return {"artifacts": {"scaled": {"path": result["scaled_file_path"], "report": step.output}}}


# --- graph ------------------------------------------------------------------------

def build_tabular_graph():
    graph = StateGraph(WorkflowState)
    for name in SPECS:
        graph.add_node(name, agent_node(name))
    graph.add_node(REVIEW_NODE, human_review)
    graph.add_node("cleaning_executor", cleaning_executor)
    graph.add_node("encoding_executor", encoding_executor)
    graph.add_node("scaling_executor", scaling_executor)

    graph.add_edge(START, "data_profiler")
    graph.add_edge("data_profiler", "data_quality")
    graph.add_edge("data_quality", "column_roles")
    graph.add_edge("column_roles", "problem_identification")
    graph.add_edge("problem_identification", REVIEW_NODE)
    graph.add_edge(REVIEW_NODE, "missing_values")      # fan-out: both run in the same step
    graph.add_edge(REVIEW_NODE, "outliers")
    graph.add_edge(["missing_values", "outliers"], "data_cleaning")  # join: waits for both
    graph.add_edge("data_cleaning", "cleaning_executor")
    graph.add_edge("cleaning_executor", "encoding")
    graph.add_edge("encoding", "encoding_executor")
    graph.add_edge("encoding_executor", "scaling")
    graph.add_edge("scaling", "scaling_executor")
    graph.add_edge("scaling_executor", END)

    return graph.compile()  # the parent graph's checkpointer is used
