"""Data Quality Agent: rules only. Wraps the saved Phase 2 quality report (no LLM)."""

from collections import Counter

from app.agents.base import AgentSpec
from app.agents.schemas import QualityFindingBrief, QualitySummary
from app.agents.tabular.context import load_profile

MAX_FINDINGS = 40
SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}


def analyze(state) -> dict:
    return load_profile(state, "quality", state.target_column)


def fallback(state, report: dict) -> QualitySummary:
    findings = sorted(report.get("findings", []), key=lambda f: SEVERITY_ORDER.get(f["severity"], 3))
    counts = Counter(f["severity"] for f in findings)
    return QualitySummary(
        score=int(report.get("score", 0)),
        critical=counts["critical"], warning=counts["warning"], info=counts["info"],
        findings=[QualityFindingBrief(rule=f["rule"], severity=f["severity"], column=f.get("column"),
                                      message=f["message"]) for f in findings[:MAX_FINDINGS]],
    )


def validate(state, report: dict, output: QualitySummary):
    return output, []


SPEC = AgentSpec(name="data_quality", version=1, output_model=QualitySummary, analyze=analyze,
                 fallback=fallback, validate=validate)
