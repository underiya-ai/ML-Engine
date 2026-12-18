from app.core.json_utils import parse_llm_json

from app.core.llm import get_groq_llm
from app.agents.prompts.column_identifier_prompt import COLUMN_IDENTIFIER_PROMPT

from app.workflows.state import MLState
from app.workflows.state import ColumnIdentifierState


def column_identifier_node(state: MLState) -> dict:

    prompt = COLUMN_IDENTIFIER_PROMPT.format(
        profile_state=state["profile_state"],
        summary_state=state["summary_state"]
    )

    response = get_groq_llm().invoke(prompt)

    result = parse_llm_json(response.content)

    # LLM sometimes returns a direct list
    if isinstance(result, list):
        result = {
            "columns": result,
            "important_warnings": [],
            "summary": "Columns identified successfully."
        }

    validated = ColumnIdentifierState.model_validate(result)

    return {
        "column_identifier_state": validated.model_dump()
    }