"""
Data Cleaning Agent: composes the cleaning plan WITHOUT an LLM.

Inputs are already-validated decisions: the user's column removals (review), the Missing
Value and Outlier agents' plans, and the quality findings (duplicates, category variants).
The pandas executor (services.cleaning) then applies the plan.
"""

from app.agents.base import AgentSpec
from app.agents.guards import split_target_actions
from app.agents.schemas import CleaningPlan, CleaningStep
from app.agents.tabular.context import load_profile, output, removed_columns

FILL = {"median", "mean", "mode", "constant"}


def analyze(state) -> dict:
    quality = load_profile(state, "quality", state.target_column)
    removed = removed_columns(state)
    findings = quality.get("findings", [])
    return {
        "removed": sorted(removed),
        "duplicates": any(f["rule"] == "duplicate_rows" for f in findings),
        "text_variants": sorted({f["column"] for f in findings
                                 if f["rule"] == "category_variants" and f.get("column") not in removed}),
        "missing": output(state, "missing_values").get("actions", []),
        "outliers": output(state, "outliers").get("actions", []),
    }


def fallback(state, ev: dict) -> CleaningPlan:
    steps = [CleaningStep(action="drop_column", column=c, reason="removed at review", source="review")
             for c in ev["removed"]]
    if ev["duplicates"]:
        steps.append(CleaningStep(action="drop_duplicates", reason="duplicate rows found", source="data_quality"))
    steps += [CleaningStep(action="standardize_text", column=c, reason="trim whitespace in category values",
                           source="data_quality") for c in ev["text_variants"]]

    for a in ev["missing"]:
        if a["strategy"] in FILL:
            steps.append(CleaningStep(action="fill_missing", column=a["column"], method=a["strategy"],
                                      value=a.get("value"), reason=a.get("reason", ""), source="missing_values"))
        elif a["strategy"] == "drop_rows":
            steps.append(CleaningStep(action="drop_missing_rows", column=a["column"], reason=a.get("reason", ""),
                                      source="missing_values"))

    for a in ev["outliers"]:
        if a["treatment"] == "clip_iqr":
            steps.append(CleaningStep(action="handle_outliers", column=a["column"], method="iqr_clip",
                                      reason=a.get("reason", ""), source="outliers"))
        elif a["treatment"] == "log1p":
            steps.append(CleaningStep(action="transform_skewness", column=a["column"], method="log1p",
                                      reason=a.get("reason", ""), source="outliers"))
    return CleaningPlan(actions=steps)


def validate(state, ev: dict, plan: CleaningPlan):
    allowed, rejected = split_target_actions([s.model_dump() for s in plan.actions], state.target_column, "action")
    return CleaningPlan(actions=[CleaningStep(**s) for s in allowed]), rejected


SPEC = AgentSpec(name="data_cleaning", version=1, output_model=CleaningPlan, analyze=analyze, fallback=fallback,
                 validate=validate)
