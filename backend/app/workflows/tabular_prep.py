"""
Tabular data-preparation workflow (LangGraph).

START → profile_extractor → summary_agent → column_identifier → human_column_selection (⏸ interrupt)
      → cleaning_agent → cleaning_executor → categorical_plan → categorical_handling
      → scaling_plan → scaling_executor → END

LLM sirf *plan* banate hain; executors deterministic pandas / sklearn code hain.
"""

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agents.categorical_executor import categorical_handling_node
from app.agents.categorical_plan_agent import categorical_handle_plan_node
from app.agents.cleaning_executor import cleaning_executor
from app.agents.cleaning_plan_agent import cleaning_plan_agent
from app.agents.column_identifier_agent import column_identifier_node
from app.agents.profile_extractor_agent import profile_extractor_node
from app.agents.scaling_executor import scaling_executor_node
from app.agents.scaling_plan_agent import scaled_plan_node
from app.agents.summary_agent import summary_agent
from app.workflows.state import MLState


APPROVAL_NODE = "human_column_selection"

STEP_ORDER = [
    "profile_extractor",
    "summary_agent",
    "column_identifier",
    APPROVAL_NODE,
    "cleaning_agent",
    "cleaning_executor",
    "categorical_plan",
    "categorical_handling",
    "scaling_plan",
    "scaling_executor",
]


def human_column_selection_node(state: MLState):
    columns = state.get("column_identifier_state", {}).get("columns", [])

    user_input = interrupt({
        "type": "column_selection",
        "message": "Select columns you want to remove",
        "columns": columns,
    })

    return {"selected_columns_to_remove": user_input}


def build_graph(checkpointer):
    # Node functions module globals se liye jaate hain -> tests unhe fake se badal sakte hain
    g = globals()
    nodes = {
        "profile_extractor": g["profile_extractor_node"],
        "summary_agent": g["summary_agent"],
        "column_identifier": g["column_identifier_node"],
        APPROVAL_NODE: g["human_column_selection_node"],
        "cleaning_agent": g["cleaning_plan_agent"],
        "cleaning_executor": g["cleaning_executor"],
        "categorical_plan": g["categorical_handle_plan_node"],
        "categorical_handling": g["categorical_handling_node"],
        "scaling_plan": g["scaled_plan_node"],
        "scaling_executor": g["scaling_executor_node"],
    }

    graph = StateGraph(MLState)
    for name, fn in nodes.items():
        graph.add_node(name, fn)

    graph.add_edge(START, STEP_ORDER[0])
    for a, b in zip(STEP_ORDER, STEP_ORDER[1:]):
        graph.add_edge(a, b)
    graph.add_edge(STEP_ORDER[-1], END)

    return graph.compile(checkpointer=checkpointer)
