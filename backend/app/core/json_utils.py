import json
import math
import re

import numpy as np
import pandas as pd


def llm_content_to_text(content) -> str:
    """LLM response.content kabhi string hota hai, kabhi list of parts (Gemini)."""

    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )

    return str(content).strip()


def parse_llm_json(content):
    """
    LLM ka output JSON me parse karo.
    ```json ... ``` fences aur aage-peeche ka extra text hata deta hai.
    """

    text = llm_content_to_text(content)

    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Pehle '{' / '[' se last '}' / ']' tak ka hissa try karo
        starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
        if not starts:
            raise
        start = min(starts)
        end = max(text.rfind("}"), text.rfind("]"))
        return json.loads(text[start:end + 1])


def to_jsonable(value):
    """numpy / pandas values ko JSON-safe Python values me convert karo (NaN/inf -> None)."""

    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        value = float(value)
        return None if math.isnan(value) or math.isinf(value) else value

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(value)

    if value is pd.NaT:
        return None

    return value
