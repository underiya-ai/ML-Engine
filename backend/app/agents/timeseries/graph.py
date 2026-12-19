"""
Time-Series Lead Agent (LangGraph subgraph).

START → ts_profiler → forecast_problem → approve_ts_review (⏸ timestamp, target, series, horizon)
      → ts_analysis → ts_cleaning → approve_ts_cleaning (⏸) → ts_cleaning_executor (new dataset version)
      → forecast_model_selection → approve_ts_training (⏸ models, metric, budget, backtest windows)
      → ts_training (rolling-origin backtest + Optuna) → ts_evaluation (holdout, intervals, saved models)
      → recommendation → END

Agents only plan; the executor and the trainers are deterministic and run only what a human
approved. Rejecting at any gate ends the subgraph and the workflow becomes "cancelled".
"""

from langgraph.graph import END, START, StateGraph

from app.agents import approval_gates
from app.agents.base import run_agent, step_run
from app.agents.tabular import recommendation
from app.agents.timeseries import analysis, cleaning, context, model_selection, problem, profiler, training
from app.agents.timeseries.gates import GATE_NODES
from app.core.json_utils import to_jsonable
from app.ml.timeseries import series as ts
from app.services.tabular_io import write_table
from app.workflows.ml_state import WorkflowState


SPECS = {spec.name: spec for spec in (profiler.SPEC, problem.SPEC, analysis.SPEC, cleaning.SPEC,
                                      model_selection.SPEC, recommendation.SPEC)}
KEEP_EVIDENCE = {"ts_analysis", "forecast_model_selection"}  # later steps and the UI read them


def agent_node(name: str):
    def node(state: WorkflowState) -> dict:
        outcome = run_agent(SPECS[name], state)
        result = outcome.as_state()
        if name in KEEP_EVIDENCE:
            result["evidence"] = to_jsonable(outcome.evidence)
        return {"agents": {name: result}}
    node.__name__ = name
    return node


def after_review(state, plan: dict) -> dict:
    """The review decides the target, like the tabular review does."""
    source = "user" if state.target_column and state.target_column == plan["target_column"] and \
        state.target_source == "user" else "agent_confirmed"
    review = {"problem_type": "forecasting", "target_column": plan["target_column"], "columns_to_remove": [],
              "timestamp_column": plan["timestamp_column"], "horizon": plan["horizon"],
              "series_column": plan.get("series_column"), "series_value": plan.get("series_value"),
              "target_changed_by_user": False}
    return {"review": review, "target_column": plan["target_column"], "target_source": source}


def ts_cleaning_executor(state: WorkflowState) -> dict:
    plan = state.approved.get("ts_cleaning_plan")
    if plan is None:
        raise RuntimeError("No approved ts_cleaning_plan: the executor cannot run")
    actions = plan["actions"]
    choice = context.choice(state)
    with step_run("ts_cleaning_executor", state) as step:
        raw, notes = context.load_raw(state)
        freq = ts.infer_frequency(raw.index)
        regular = ts.regularize(raw, freq)
        gaps = int(regular.isna().sum())
        filled = ts.fill_gaps(regular, actions["fill_method"])
        smoothed = 0
        if actions["outliers"] == "smooth":
            season = (state.agents.get("ts_analysis") or {}).get("output", {}).get("season_period")
            filled, smoothed = ts.smooth_outliers(filled, min(season or 7, 51))
        if filled.isna().any() or len(filled) < context.MIN_POINTS:
            raise ValueError("The cleaned series still has gaps or is too short")
        frame = filled.rename(choice["target_column"]).rename_axis(choice["timestamp_column"]).reset_index()
        path = write_table(frame, context.output_dir(state), "ts_cleaned")
        report = {"points": len(filled), "frequency": freq.name, "freq_alias": freq.alias, "gaps_filled": gaps,
                  "fill_method": actions["fill_method"], "outliers_smoothed": smoothed,
                  "start": filled.index[0].isoformat(), "end": filled.index[-1].isoformat(), "notes": notes,
                  "columns": [choice["timestamp_column"], choice["target_column"]]}
        step.output = report
    return {"artifacts": {context.CLEANED_STAGE: {"path": str(path), "report": report}}}


def _route(kind: str, next_node: str):
    def route(state) -> str:
        return END if state.cancelled else next_node
    route.__name__ = f"after_{GATE_NODES[kind]}"
    return route


def build_time_series_graph():
    graph = StateGraph(WorkflowState)
    for name in SPECS:
        graph.add_node(name, agent_node(name))
    graph.add_node(GATE_NODES["ts_review"], approval_gates.gate_node("ts_review", after_review))
    graph.add_node(GATE_NODES["ts_cleaning_plan"], approval_gates.gate_node("ts_cleaning_plan"))
    graph.add_node(GATE_NODES["ts_training_plan"], approval_gates.gate_node("ts_training_plan"))
    graph.add_node("ts_cleaning_executor", ts_cleaning_executor)
    graph.add_node("ts_training", training.ts_training)
    graph.add_node("ts_evaluation", training.ts_evaluation)

    graph.add_edge(START, "ts_profiler")
    graph.add_edge("ts_profiler", "forecast_problem")
    graph.add_edge("forecast_problem", GATE_NODES["ts_review"])
    for kind, plan_node, after in (("ts_review", None, "ts_analysis"),
                                   ("ts_cleaning_plan", "ts_cleaning", "ts_cleaning_executor"),
                                   ("ts_training_plan", "forecast_model_selection", "ts_training")):
        if plan_node:
            graph.add_edge(plan_node, GATE_NODES[kind])
        graph.add_conditional_edges(GATE_NODES[kind], _route(kind, after), [after, END])
    graph.add_edge("ts_analysis", "ts_cleaning")
    graph.add_edge("ts_cleaning_executor", "forecast_model_selection")
    graph.add_edge("ts_training", "ts_evaluation")
    graph.add_edge("ts_evaluation", "recommendation")
    graph.add_edge("recommendation", END)
    return graph.compile()
