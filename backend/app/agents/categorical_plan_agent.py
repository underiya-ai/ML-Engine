from app.workflows.state import MLState

from app.core.llm import get_gemini_llm
from app.core.json_utils import parse_llm_json
from app.agents.prompts.categorical_plan_prompt import CATEGORICAL_PLAN_PROMPT


def categorical_handle_plan_node(state: MLState) -> dict:

    prompt = CATEGORICAL_PLAN_PROMPT.format(
        profile_state=state["profile_state"],
        column_identifier_state=state["column_identifier_state"],
        cleaning_state=state["cleaning_state"]
    )

    response = get_gemini_llm().invoke(prompt)

    try:
        plan = parse_llm_json(response.content)
    except ValueError as e:
        raise ValueError(f"Invalid categorical encoding plan: {e}")

    return {
        "categorical_encoding_plan": plan
    }
