"""
Master ML Orchestrator (parent LangGraph).

START → modality_router ─┬─ tabular      → tabular_lead (subgraph)      → final_report → END
                         ├─ time_series  → time_series_lead (subgraph)  → final_report → END
                         ├─ anomaly      → anomaly_lead (subgraph)      → final_report → END
                         ├─ text         → nlp_lead (subgraph)          → final_report → END
                         ├─ graph        → graph_lead (subgraph)        → final_report → END
                         ├─ image        → vision_lead (subgraph)       → final_report → END
                         └─ other / none → unsupported                  → final_report → END

Phase 7 adds the other specialists as more subgraphs and more router branches.
"""

from langgraph.graph import END, START, StateGraph

from app.agents.anomaly.graph import build_anomaly_graph
from app.agents.base import step_run
from app.agents.graph.graph import build_graph_graph
from app.agents.nlp.graph import build_nlp_graph
from app.agents.orchestrator import router
from app.agents.tabular.graph import build_tabular_graph
from app.agents.timeseries.graph import build_time_series_graph
from app.agents.vision.graph import build_vision_graph
from app.workflows.ml_state import WorkflowState


SPECIALISTS = {"tabular": "tabular_lead", "time_series": "time_series_lead", "anomaly": "anomaly_lead",
               "text": "nlp_lead", "graph": "graph_lead", "image": "vision_lead"}


def modality_router(state: WorkflowState) -> dict:
    with step_run("modality_router", state) as step:
        routing = router.detect(state)
        step.output = routing
    return {"routing": routing}


def _has_images(state: WorkflowState) -> bool:
    """True only for an uploaded image ZIP (its manifest), not a CSV that lists file names."""
    try:
        import pyarrow.parquet as pq
        return str(state.file_path).lower().endswith(".parquet") and {"image", "sha256"} <= set(
            pq.read_schema(state.file_path).names)
    except Exception:  # noqa: BLE001 - unreadable means not an image upload
        return False


def choose_specialist(state: WorkflowState) -> str:
    modality = state.routing["modality"]
    if modality == "image" and not _has_images(state):
        return "unsupported"
    return SPECIALISTS.get(modality, "unsupported")


def unsupported(state: WorkflowState) -> dict:
    modality = state.routing["modality"]
    if modality == "image":
        message = ("This table lists image file names, but the images themselves were not uploaded. "
                   "Upload a ZIP of the images (one folder per class) to use the image agent. "
                   "Nothing was changed.")
    else:
        message = (f"This dataset looks like '{modality}' data. The {modality} specialist agent is not "
                   f"available yet, so nothing was changed.")
    return {"report": {"status": "unsupported", "modality": modality, "message": message}}


def final_report(state: WorkflowState) -> dict:
    if state.report:  # unsupported already wrote it
        return {}
    if state.cancelled:
        with step_run("final_report", state) as step:
            report = {"status": "cancelled", "modality": state.routing["modality"],
                      "cancelled_at": state.cancelled.get("at"), "comment": state.cancelled.get("comment"),
                      "stages": {stage: data.get("report") for stage, data in state.artifacts.items()},
                      "message": f"Rejected at the {state.cancelled.get('at', '').replace('_', ' ')} approval."}
            step.output = report
        return {"report": report}
    agents = {
        name: {"source": data.get("source"), "rejected": len(data.get("rejected") or []),
               "model": data.get("model")}
        for name, data in state.agents.items()
    }
    review = state.review or {}
    with step_run("final_report", state) as step:
        report = {
            "status": "completed",
            "modality": state.routing["modality"],
            "suggestions": state.routing.get("suggestions", []),
            "target_column": state.target_column,
            "target_source": state.target_source,
            "problem_type": review.get("problem_type"),
            "columns_removed": review.get("columns_to_remove", []),
            "agents": agents,
            "llm_agents": sorted(n for n, a in agents.items() if a["source"] == "llm"),
            "fallback_agents": sorted(n for n, a in agents.items() if a["source"] == "fallback"),
            "rejected_items": sum(a["rejected"] for a in agents.values()),
            "stages": {stage: data.get("report") for stage, data in state.artifacts.items()},
            "training": state.training,
            "evaluation": state.evaluation,
            "recommendation": (state.agents.get("recommendation") or {}).get("output"),
        }
        step.output = report
    return {"report": report}


def build_ml_graph(checkpointer):
    graph = StateGraph(WorkflowState)
    graph.add_node("modality_router", modality_router)
    graph.add_node("tabular_lead", build_tabular_graph())
    graph.add_node("time_series_lead", build_time_series_graph())
    graph.add_node("anomaly_lead", build_anomaly_graph())
    graph.add_node("nlp_lead", build_nlp_graph())
    graph.add_node("graph_lead", build_graph_graph())
    graph.add_node("vision_lead", build_vision_graph())
    graph.add_node("unsupported", unsupported)
    graph.add_node("final_report", final_report)

    graph.add_edge(START, "modality_router")
    graph.add_conditional_edges("modality_router", choose_specialist, [*SPECIALISTS.values(), "unsupported"])
    for node in SPECIALISTS.values():
        graph.add_edge(node, final_report.__name__)
    graph.add_edge("unsupported", "final_report")
    graph.add_edge("final_report", END)
    return graph.compile(checkpointer=checkpointer)
