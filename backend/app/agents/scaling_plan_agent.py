from app.core.llm import get_groq_llm
from app.core.json_utils import parse_llm_json
from app.workflows.state import MLState
from app.agents.prompts.scaling_plan_prompt import SCALING_PLAN_PROMPT


def scaled_plan_node(state: MLState) -> dict:

    prompt = SCALING_PLAN_PROMPT.format(
        profile_state=state["profile_state"],
        column_identifier_state=state["column_identifier_state"],
        categorical_encoding_plan=state["categorical_encoding_plan"]
    )

    response = get_groq_llm().invoke(prompt)

    try:
        plan = parse_llm_json(response.content)
    except ValueError as e:
        raise ValueError(f"Invalid scaling plan: {e}")

    return {
        "scaling_plan": plan
    }
