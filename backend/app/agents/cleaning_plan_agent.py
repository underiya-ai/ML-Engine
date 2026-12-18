from app.core.llm import get_groq_llm
from app.core.json_utils import parse_llm_json
from app.agents.prompts.cleaning_prompt import CLEANING_PROMPT
from app.workflows.state import MLState


def cleaning_plan_agent(state: MLState) -> dict:

    prompt = CLEANING_PROMPT.format(
        file_path=state["file_path"],
        profile_state=state["profile_state"],
        summary_state=state["summary_state"],
        column_identifier_state=state["column_identifier_state"],
        selected_columns_to_remove=state.get("selected_columns_to_remove", [])
    )

    response = get_groq_llm().invoke(prompt)

    cleaning_plan = parse_llm_json(response.content)

    return {
        "cleaning_plan": cleaning_plan
    }
