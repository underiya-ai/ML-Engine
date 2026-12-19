"""
NLP (Text) Lead Agent (LangGraph subgraph).

START → nlp_profiler → nlp_problem → approve_nlp_review (⏸ task, text columns, target, extras, model)
      → nlp_preparation → approve_nlp_prep (⏸) → nlp_prep_executor (new version "text_prepared")
      ├─ llm_labeling: nlp_labeling → approve_nlp_labeling (⏸ human corrects) ─┐
      ├─ classification / regression ──────────────────────────────────────────┤
      │      nlp_model_selection → approve_nlp_training (⏸) → nlp_training → nlp_evaluation
      │      → recommendation → END
      └─ topics: nlp_topics → nlp_topic_namer → approve_nlp_topics (⏸ k, names) → nlp_topic_output → END

Agents only plan; executors and trainers are deterministic and run only what a human approved.
Rejecting at any gate ends the subgraph and the workflow becomes "cancelled".
"""

from langgraph.graph import END, START, StateGraph

from app.agents import approval_gates
from app.agents.base import run_agent
from app.agents.nlp import (executor, labeling, model_selection, preparation, problem, profiler, topic_namer,
                            training)
from app.agents.nlp.gates import GATE_NODES
from app.agents.tabular import recommendation
from app.core.json_utils import to_jsonable
from app.workflows.ml_state import WorkflowState


SPECS = {spec.name: spec for spec in (profiler.SPEC, problem.SPEC, preparation.SPEC, model_selection.SPEC,
                                      topic_namer.SPEC, recommendation.SPEC)}
KEEP_EVIDENCE = {"nlp_profiler", "nlp_preparation", "nlp_model_selection"}
PROBLEM_OF_TASK = {"classification": "classification", "regression": "regression", "llm_labeling": "classification",
                   "topics": "clustering"}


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
    target = plan.get("target_column") or ("label" if plan["task"] == "llm_labeling" else None)
    review = {"problem_type": PROBLEM_OF_TASK[plan["task"]], "modality": "text", "task": plan["task"],
              "target_column": target, "columns_to_remove": [], "text_columns": plan["text_columns"],
              "extra_features": plan.get("extra_features") or [], "class_names": plan.get("class_names") or [],
              "target_changed_by_user": False}
    updates = {"review": review}
    if plan.get("target_column"):
        source = "user" if state.target_column == plan["target_column"] and state.target_source == "user" \
            else "agent_confirmed"
        updates.update(target_column=plan["target_column"], target_source=source)
    return updates


def _after_gate(kind: str, next_node: str):
    def route(state) -> str:
        return END if state.cancelled else next_node
    route.__name__ = f"after_{GATE_NODES[kind]}"
    return route


def after_prep_executor(state) -> str:
    task = (state.approved.get("nlp_review") or {}).get("actions", {}).get("task")
    return {"llm_labeling": "nlp_labeling", "topics": "nlp_topics"}.get(task, "nlp_model_selection")


def build_nlp_graph():
    graph = StateGraph(WorkflowState)
    for name in SPECS:
        graph.add_node(name, agent_node(name))
    graph.add_node(GATE_NODES["nlp_review"], approval_gates.gate_node("nlp_review", after_review))
    for kind in ("nlp_prep_plan", "nlp_labeling", "nlp_training_plan", "nlp_topics"):
        graph.add_node(GATE_NODES[kind], approval_gates.gate_node(kind))
    graph.add_node("nlp_prep_executor", executor.nlp_prep_executor)
    graph.add_node("nlp_labeling", labeling.nlp_labeling)
    graph.add_node("nlp_training", training.nlp_training)
    graph.add_node("nlp_evaluation", training.nlp_evaluation)
    graph.add_node("nlp_topics", training.nlp_topics)
    graph.add_node("nlp_topic_output", training.nlp_topic_output)

    graph.add_edge(START, "nlp_profiler")
    graph.add_edge("nlp_profiler", "nlp_problem")
    for kind, plan_node, after in (("nlp_review", "nlp_problem", "nlp_preparation"),
                                   ("nlp_prep_plan", "nlp_preparation", "nlp_prep_executor"),
                                   ("nlp_labeling", "nlp_labeling", "nlp_model_selection"),
                                   ("nlp_training_plan", "nlp_model_selection", "nlp_training"),
                                   ("nlp_topics", "nlp_topic_namer", "nlp_topic_output")):
        graph.add_edge(plan_node, GATE_NODES[kind])
        graph.add_conditional_edges(GATE_NODES[kind], _after_gate(kind, after), [after, END])
    graph.add_conditional_edges("nlp_prep_executor", after_prep_executor,
                                ["nlp_labeling", "nlp_topics", "nlp_model_selection"])
    graph.add_edge("nlp_topics", "nlp_topic_namer")
    graph.add_edge("nlp_training", "nlp_evaluation")
    graph.add_edge("nlp_evaluation", "recommendation")
    graph.add_edge("recommendation", END)
    graph.add_edge("nlp_topic_output", END)
    return graph.compile()
