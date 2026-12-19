"""
Recommendation Agent: explains which model to use and why.

The choice is rule-checked: it must be a trained model whose cross-validated score is
within one standard deviation of the best (a statistical tie). The LLM may prefer a simpler
or faster model inside that tie and say why. Its text may only contain numbers that appear
in the results; otherwise the whole answer is rejected and the rules answer is used.
"""

import re

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.schemas import Recommendation


NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
SMALL_INTEGERS = 100  # counts like "5 folds", "3 models" are fine
BASIS = {"forecasting": "backtest", "anomaly_detection": "measured"}  # how each problem's score was obtained


def analyze(state) -> dict:
    ev = state.evaluation or {}
    board = ev.get("leaderboard", [])
    if not board:
        return {"leaderboard": [], "near_best": [], "metric": ev.get("metric")}
    lower = ev.get("lower_is_better", False)
    best = board[0]
    tolerance = best.get("cv_std") or 0.0
    near = [r["algorithm"] for r in board
            if (r["cv_mean"] <= best["cv_mean"] + tolerance if lower else r["cv_mean"] >= best["cv_mean"] - tolerance)]
    return {"metric": ev.get("metric"), "lower_is_better": lower, "leaderboard": board, "near_best": near,
            "best": best["algorithm"], "problem_type": ev.get("problem_type")}


def prompt(state, evidence: dict) -> str | None:
    if len(evidence["near_best"]) < 1:
        return None
    return f"""You are the Model Recommendation agent of an ML platform.
Recommend ONE model from near_best (models whose {BASIS.get(evidence.get('problem_type'), 'cross-validated')} {evidence['metric']} is statistically
tied with the best). Prefer the best score; prefer a simpler or faster model only if it is in near_best.
Explain briefly for a business user. Only use numbers that appear in the data below; never invent one.
{DATA_RULE}

{data_block({k: evidence[k] for k in ("metric", "lower_is_better", "leaderboard", "near_best")})}

Reply with ONLY a JSON object:
{{"algorithm": "key from near_best", "summary": "2 sentences", "reasons": ["short"], "tradeoffs": ["short"]}}"""


def _row(evidence, algorithm):
    return next(r for r in evidence["leaderboard"] if r["algorithm"] == algorithm)


def fallback(state, evidence: dict) -> Recommendation:
    if not evidence["leaderboard"]:
        return Recommendation(algorithm="", summary="No model was trained.")
    best = _row(evidence, evidence["best"])
    metric = evidence["metric"]
    held = best["holdout"].get(metric)
    basis = BASIS.get(evidence.get("problem_type"), "cross-validated")
    summary = (f"{best['label']} has the best {basis} {metric}: {best['cv_mean']:.4f} "
               f"(± {best['cv_std'] or 0:.4f})." + (f" On the holdout set it scored {held:.4f}." if held is not None
                                                     else ""))
    others = [r["label"] for r in evidence["leaderboard"] if r["algorithm"] in evidence["near_best"]
              and r["algorithm"] != best["algorithm"]]
    tradeoffs = [f"Statistically tied with: {', '.join(others)}"] if others else []
    return Recommendation(algorithm=best["algorithm"], summary=summary,
                          reasons=[f"highest {basis} score"], tradeoffs=tradeoffs)


def _known_numbers(evidence) -> list[float]:
    numbers = []
    for row in evidence["leaderboard"]:
        for value in (row.get("cv_mean"), row.get("cv_std"), row.get("fit_seconds"), row.get("trials"),
                      *row.get("holdout", {}).values()):
            if isinstance(value, (int, float)):
                numbers.append(float(value))
    return numbers


def _invented(text: str, known: list[float]) -> list[str]:
    bad = []
    for token in NUMBER.findall(text):
        value = float(token)
        if value.is_integer() and abs(value) <= SMALL_INTEGERS:
            continue
        decimals = len(token.split(".")[1]) if "." in token else 0
        tolerance = 0.6 * 10 ** -decimals if decimals else 0.5
        if not any(abs(value - k) <= tolerance or abs(value - 100 * k) <= tolerance for k in known):
            bad.append(token)
    return bad


def validate(state, evidence: dict, plan: Recommendation):
    rejected = []
    if not evidence["leaderboard"]:
        return fallback(state, evidence), rejected
    if plan.algorithm not in evidence["near_best"]:
        rejected.append({"item": {"algorithm": plan.algorithm},
                         "reason": "not a trained model tied with the best score"})
        return fallback(state, evidence), rejected
    text = " ".join([plan.summary, *plan.reasons, *plan.tradeoffs])
    invented = _invented(text, _known_numbers(evidence))
    if invented:
        rejected.append({"item": {"numbers": invented}, "reason": "the text mentions numbers that are not in the results"})
        return fallback(state, evidence), rejected
    return plan, rejected


SPEC = AgentSpec(name="recommendation", version=1, output_model=Recommendation, analyze=analyze, prompt=prompt,
                 fallback=fallback, validate=validate)
