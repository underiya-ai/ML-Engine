"""
Anomaly Detection Lead Agent (LangGraph subgraph).

START → anomaly_profiler → anomaly_problem → approve_anomaly_review (⏸ features, label, share)
      → anomaly_preparation → approve_anomaly_prep (⏸) → anomaly_model_selection
      → approve_anomaly_training (⏸ models, metric, budget) → anomaly_training
      → anomaly_threshold → approve_anomaly_threshold (⏸ share flagged)
      → anomaly_evaluation (holdout metrics, saved models, new dataset version) → recommendation → END

Agents only plan; trainers and executors are deterministic and run only what a human
approved. Rejecting at any gate ends the subgraph and the workflow becomes "cancelled".
"""

from langgraph.graph import END, START, StateGraph

from app.agents import approval_gates
from app.agents.anomaly import model_selection, preparation, problem, profiler, training
from app.agents.anomaly.gates import GATE_NODES
from app.agents.base import run_agent
from app.agents.tabular import recommendation
from app.core.json_utils import to_jsonable
from app.workflows.ml_state import WorkflowState


SPECS = {spec.name: spec for spec in (profiler.SPEC, problem.SPEC, preparation.SPEC, model_selection.SPEC,
                                      recommendation.SPEC)}
KEEP_EVIDENCE = {"anomaly_profiler", "anomaly_preparation", "anomaly_model_selection"}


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
    review = {"problem_type": "anomaly_detection", "target_column": None, "columns_to_remove": [],
              "features": plan["features"], "label_column": plan.get("label_column"),
              "positive_value": plan.get("positive_value"), "expected_share": plan["expected_share"],
              "target_changed_by_user": False}
    return {"review": review}


def _route(kind: str, next_node: str):
    def route(state) -> str:
        return END if state.cancelled else next_node
    route.__name__ = f"after_{GATE_NODES[kind]}"
    return route


def build_anomaly_graph():
    graph = StateGraph(WorkflowState)
    for name in SPECS:
        graph.add_node(name, agent_node(name))
    graph.add_node(GATE_NODES["anomaly_review"], approval_gates.gate_node("anomaly_review", after_review))
    for kind in ("anomaly_prep_plan", "anomaly_training_plan", "anomaly_threshold"):
        graph.add_node(GATE_NODES[kind], approval_gates.gate_node(kind))
    graph.add_node("anomaly_training", training.anomaly_training)
    graph.add_node("anomaly_threshold", training.anomaly_threshold)
    graph.add_node("anomaly_evaluation", training.anomaly_evaluation)

    graph.add_edge(START, "anomaly_profiler")
    graph.add_edge("anomaly_profiler", "anomaly_problem")
    for kind, plan_node, after in (("anomaly_review", "anomaly_problem", "anomaly_preparation"),
                                   ("anomaly_prep_plan", "anomaly_preparation", "anomaly_model_selection"),
                                   ("anomaly_training_plan", "anomaly_model_selection", "anomaly_training"),
                                   ("anomaly_threshold", "anomaly_threshold", "anomaly_evaluation")):
        graph.add_edge(plan_node, GATE_NODES[kind])
        graph.add_conditional_edges(GATE_NODES[kind], _route(kind, after), [after, END])
    graph.add_edge("anomaly_training", "anomaly_threshold")
    graph.add_edge("anomaly_evaluation", "recommendation")
    graph.add_edge("recommendation", END)
    return graph.compile()
