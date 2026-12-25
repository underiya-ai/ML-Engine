"""
Vision (Images) Lead Agent (LangGraph subgraph).

START → vision_profiler → vision_problem → approve_vision_review (⏸ task, classes, backbones, duplicates)
      → approve_vision_prepare (⏸ augmented copies, shrink large images, hidden test split; Phase 7e3)
      → vision_prepare (new version "images_prepared") → vision_features (embeddings, duplicate groups)
      ├─ classification: vision_model_selection → approve_vision_training (⏸) → vision_training
      │                  → vision_evaluation → recommendation → END
      └─ explore: vision_explore → approve_vision_clusters (⏸ k, names, odd share) → vision_explore_output → END

Agents only plan (rules; images never go to an LLM); executors and trainers are deterministic and
run only what a human approved. Rejecting at any gate ends the subgraph ("cancelled").
"""

from langgraph.graph import END, START, StateGraph

from app.agents import approval_gates
from app.agents.base import run_agent
from app.agents.tabular import recommendation
from app.agents.vision import executor, model_selection, problem, profiler, training
from app.agents.vision.gates import GATE_NODES
from app.core.json_utils import to_jsonable
from app.workflows.ml_state import WorkflowState


SPECS = {spec.name: spec for spec in (profiler.SPEC, problem.SPEC, model_selection.SPEC, recommendation.SPEC)}
KEEP_EVIDENCE = {"vision_profiler", "vision_model_selection"}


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
    review = {"problem_type": "classification" if plan["task"] == "classification" else "clustering",
              "modality": "image", "task": plan["task"], "target_column": "label" if plan["task"] == "classification"
              else None, "columns_to_remove": [], "classes": plan["classes"], "backbones": plan["backbones"],
              "target_changed_by_user": False}
    updates = {"review": review}
    if plan["task"] == "classification":
        updates.update(target_column="label", target_source="agent_confirmed")
    return updates


def _after_gate(kind: str, next_node: str):
    def route(state) -> str:
        return END if state.cancelled else next_node
    route.__name__ = f"after_{GATE_NODES[kind]}"
    return route


def after_features(state) -> str:
    task = (state.approved.get("vision_review") or {}).get("actions", {}).get("task")
    return "vision_model_selection" if task == "classification" else "vision_explore"


def build_vision_graph():
    graph = StateGraph(WorkflowState)
    for name in SPECS:
        graph.add_node(name, agent_node(name))
    graph.add_node(GATE_NODES["vision_review"], approval_gates.gate_node("vision_review", after_review))
    for kind in ("vision_prepare_plan", "vision_training_plan", "vision_clusters"):
        graph.add_node(GATE_NODES[kind], approval_gates.gate_node(kind))
    graph.add_node("vision_prepare", executor.vision_prepare)
    graph.add_node("vision_features", executor.vision_features)
    graph.add_node("vision_training", training.vision_training)
    graph.add_node("vision_evaluation", training.vision_evaluation)
    graph.add_node("vision_explore", training.vision_explore)
    graph.add_node("vision_explore_output", training.vision_explore_output)

    graph.add_edge(START, "vision_profiler")
    graph.add_edge("vision_profiler", "vision_problem")
    graph.add_conditional_edges(GATE_NODES["vision_review"], _after_gate("vision_review", GATE_NODES["vision_prepare_plan"]),
                                [GATE_NODES["vision_prepare_plan"], END])
    graph.add_edge("vision_problem", GATE_NODES["vision_review"])
    graph.add_conditional_edges(GATE_NODES["vision_prepare_plan"], _after_gate("vision_prepare_plan", "vision_prepare"),
                                ["vision_prepare", END])
    for kind, plan_node, after in (("vision_training_plan", "vision_model_selection", "vision_training"),
                                   ("vision_clusters", "vision_explore", "vision_explore_output")):
        graph.add_edge(plan_node, GATE_NODES[kind])
        graph.add_conditional_edges(GATE_NODES[kind], _after_gate(kind, after), [after, END])
    graph.add_edge("vision_prepare", "vision_features")
    graph.add_conditional_edges("vision_features", after_features, ["vision_model_selection", "vision_explore"])
    graph.add_edge("vision_training", "vision_evaluation")
    graph.add_edge("vision_evaluation", "recommendation")
    graph.add_edge("recommendation", END)
    graph.add_edge("vision_explore_output", END)
    return graph.compile()
