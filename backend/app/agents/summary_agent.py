from app.core.llm import get_gemini_llm
from app.agents.prompts.summary_prompt import SUMMARY_PROMPT
from app.workflows.state import MLState
from app.workflows.state import SummaryState


def summary_agent(state: MLState) -> dict:
    """Analyze profile state and generate dataset summary."""

    prompt = SUMMARY_PROMPT.format(
        profile_state=state["profile_state"]
    )

    structured_llm = get_gemini_llm().with_structured_output(
        SummaryState
    )

    response = structured_llm.invoke(prompt)

    return {
        "summary_state": response.model_dump()
    }