from app.core.llm import get_gemini_llm
from app.agents.prompts.summary_prompt import SUMMARY_PROMPT
from app.workflows.state import MLState
from app.workflows.state import SummaryState


NO_KIND = {"kind": "unknown", "note": "not detected for this call"}


def summary_agent(state: MLState) -> dict:
    """Analyze profile state and generate dataset summary. Optional state keys: dataset_name and
    data_kind (app.services.data_kind.describe), so the summary fits the kind of data."""

    prompt = SUMMARY_PROMPT.format(
        dataset_name=state.get("dataset_name") or state["profile_state"].get("dataset_name"),
        data_kind=state.get("data_kind") or NO_KIND,
        profile_state=state["profile_state"],
    )

    structured_llm = get_gemini_llm().with_structured_output(
        SummaryState
    )

    response = structured_llm.invoke(prompt)

    return {
        "summary_state": response.model_dump()
    }