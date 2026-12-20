"""
Graph Lead Agent (LangGraph subgraph).

START → graph_profiler → graph_problem → approve_graph_review (⏸ task, columns, direction, node table, label)
      → graph_preparation → approve_graph_prep (⏸) → graph_prep_executor (new version "graph_prepared")
      ├─ insights: graph_insights → graph_community_namer → approve_graph_communities (⏸ resolution, names)
      │            → graph_insight_output (new version "graph_nodes") → END
      └─ node / link prediction: graph_model_selection → approve_graph_training (⏸) → graph_training
                   → graph_evaluation ("graph_nodes" or "graph_links") → recommendation → END

Agents only plan; executors and trainers are deterministic and run only what a human approved.
Rejecting at any gate ends the subgraph and the workflow becomes "cancelled".
"""

from langgraph.graph import END, START, StateGraph

from app.agents import approval_gates
from app.agents.base import run_agent
from app.agents.graph import community_namer, executor, insights, model_selection, preparation, problem, profiler
from app.agents.graph import training
from app.agents.graph.gates import GATE_NODES
from app.agents.tabular import recommendation
from app.core.json_utils import to_jsonable
from app.workflows.ml_state import WorkflowState


SPECS = {spec.name: spec for spec in (profiler.SPEC, problem.SPEC, preparation.SPEC, model_selection.SPEC,
                                      community_namer.SPEC, recommendation.SPEC)}
KEEP_EVIDENCE = {"graph_profiler", "graph_preparation", "graph_model_selection"}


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
    review = {"problem_type": f"graph_{plan['graph_task']}", "modality": "graph", "task": plan["task"],
              "graph_task": plan["graph_task"], "target_column": plan.get("label_column"), "columns_to_remove": [],
              "source": plan["source"], "target": plan["target"], "weight": plan.get("weight"),
              "time": plan.get("time"), "directed": plan["directed"], "node_table": plan.get("node_table"),
              "label_column": plan.get("label_column"), "node_features": plan.get("node_features") or [],
              "target_changed_by_user": False}
    updates = {"review": review}
    if plan.get("label_column"):
        updates.update(target_column=plan["label_column"], target_source="agent_confirmed")
    return updates


def _after_gate(kind: str, next_node: str):
    def route(state) -> str:
        return END if state.cancelled else next_node
    route.__name__ = f"after_{GATE_NODES[kind]}"
    return route


def after_prep_executor(state) -> str:
    return "graph_insights" if (state.review or {}).get("graph_task") == "insights" else "graph_model_selection"


def build_graph_graph():
    graph = StateGraph(WorkflowState)
    for name in SPECS:
        graph.add_node(name, agent_node(name))
    graph.add_node(GATE_NODES["graph_review"], approval_gates.gate_node("graph_review", after_review))
    for kind in ("graph_prep_plan", "graph_training_plan", "graph_communities"):
        graph.add_node(GATE_NODES[kind], approval_gates.gate_node(kind))
    graph.add_node("graph_prep_executor", executor.graph_prep_executor)
    graph.add_node("graph_insights", insights.graph_insights)
    graph.add_node("graph_insight_output", insights.graph_insight_output)
    graph.add_node("graph_training", training.graph_training)
    graph.add_node("graph_evaluation", training.graph_evaluation)

    graph.add_edge(START, "graph_profiler")
    graph.add_edge("graph_profiler", "graph_problem")
    for kind, plan_node, after in (("graph_review", "graph_problem", "graph_preparation"),
                                   ("graph_prep_plan", "graph_preparation", "graph_prep_executor"),
                                   ("graph_training_plan", "graph_model_selection", "graph_training"),
                                   ("graph_communities", "graph_community_namer", "graph_insight_output")):
        graph.add_edge(plan_node, GATE_NODES[kind])
        graph.add_conditional_edges(GATE_NODES[kind], _after_gate(kind, after), [after, END])
    graph.add_conditional_edges("graph_prep_executor", after_prep_executor,
                                ["graph_insights", "graph_model_selection"])
    graph.add_edge("graph_insights", "graph_community_namer")
    graph.add_edge("graph_training", "graph_evaluation")
    graph.add_edge("graph_evaluation", "recommendation")
    graph.add_edge("recommendation", END)
    graph.add_edge("graph_insight_output", END)
    return graph.compile()
