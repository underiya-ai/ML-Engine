"""Data Profiler Agent: the numbers come from the saved EDA profile; the LLM only explains them."""

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.schemas import ProfileNarrative
from app.agents.tabular.context import load_profile

MAX_COLUMNS_IN_PROMPT = 60


def analyze(state) -> dict:
    eda = load_profile(state, "eda", state.target_column)
    overview = eda.get("overview", {})
    columns = []
    for c in eda.get("columns", [])[:MAX_COLUMNS_IN_PROMPT]:
        item = {"name": c["name"], "kind": c["kind"], "missing_pct": c.get("missing_percentage"),
                "unique": c.get("unique")}
        if c.get("stats"):
            item["skewness"] = round(c["stats"].get("skewness") or 0, 2)
        if c.get("outliers"):
            item["outlier_pct"] = c["outliers"].get("percentage")
        columns.append(item)
    return {
        "overview": {k: overview.get(k) for k in ("rows", "columns", "missing_percentage", "duplicate_rows",
                                                  "complete_rows", "kind_counts")},
        "columns": columns,
        "insights": [f"[{i['level']}] {i['title']}: {i['detail']}" for i in eda.get("insights", [])[:15]],
    }


def prompt(state, evidence: dict) -> str | None:
    if not evidence["columns"]:
        return None
    return f"""You are the Data Profiler agent of an ML platform.
Explain this dataset to a data scientist using ONLY the statistics given. Do not invent numbers.
{DATA_RULE}

{data_block(evidence)}

Reply with ONLY a JSON object:
{{"summary": "3-5 sentences: what the data looks like and its overall quality",
  "key_findings": ["at most 8 short, specific findings"]}}"""


def fallback(state, evidence: dict) -> ProfileNarrative:
    o = evidence["overview"]
    summary = (f"{o.get('rows')} rows and {o.get('columns')} columns; "
               f"{o.get('missing_percentage')}% of cells are missing and {o.get('duplicate_rows')} rows are duplicates.")
    return ProfileNarrative(summary=summary, key_findings=evidence["insights"][:8])


def validate(state, evidence: dict, output: ProfileNarrative):
    output.key_findings = [f[:300] for f in output.key_findings[:8]]
    return output, []


SPEC = AgentSpec(name="data_profiler", version=1, output_model=ProfileNarrative, analyze=analyze,
                 prompt=prompt, fallback=fallback, validate=validate)
