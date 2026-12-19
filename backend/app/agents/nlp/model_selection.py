"""
NLP Model Selection: a rules shortlist (what can run: pretrained model installed? how many
rows? rough time) and an LLM choice inside it. The user decides at the training approval and
may pick a left-out model (with a warning), never one that cannot run.
"""

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.nlp import context
from app.agents.schemas import ModelChoice, ModelSelection
from app.core.config import get_settings
from app.ml import metrics as M
from app.ml.nlp import featurize, models as text_models, pretrained


FOLDS = 3
SETFIT_DEFAULT_MAX_ROWS = 3_000   # where fine-tuning helps most: few labels
EMBED_SECONDS_PER_ROW = 1 / 120   # measured on CPU (~100-180 texts per second)


def _rows(state) -> int:
    review = context.choice(state)
    if review["task"] == "llm_labeling":
        return sum(1 for v in context._approved(state, "nlp_labeling")["labels"].values() if v)
    return int((state.artifacts.get(context.PREPARED_STAGE) or {}).get("report", {}).get("rows") or 0)


def _estimate(algo, rows: int) -> float:
    fits = FOLDS + 1
    if algo.representation == "setfit":
        return round(featurize.setfit_seconds(int(rows * (FOLDS - 1) / FOLDS)) * fits, 1)
    embed = rows * EMBED_SECONDS_PER_ROW if algo.representation == "embedding" else 0
    per_fit = rows / 1000 * (0.3 if algo.family != "boosting" else 2.0)
    return round(embed + per_fit * fits, 1)


def analyze(state) -> dict:
    review = context.choice(state)
    problem = context.problem_type(state)
    settings = get_settings()
    rows = _rows(state)
    key = review.get("embed_model") or "minilm_en"
    installed = pretrained.available(key)
    shortlist = []
    for algo in text_models.for_problem(problem):
        unavailable = excluded = None
        if algo.needs and not installed:
            unavailable = pretrained.missing_reason(key)
        elif algo.representation == "embedding" and rows > settings.nlp_embed_max_rows:
            excluded = f"embedding {rows:,} texts on CPU is slow (suggested up to {settings.nlp_embed_max_rows:,})"
        elif algo.representation == "setfit" and rows > settings.nlp_setfit_max_rows:
            excluded = f"fine-tuning on {rows:,} rows is slow on CPU (suggested up to {settings.nlp_setfit_max_rows:,})"
        shortlist.append({"algorithm": algo.key, "label": algo.label, "family": algo.family,
                          "representation": algo.representation, "suggested": not unavailable and not excluded,
                          "unavailable": unavailable, "excluded_reason": excluded, "reasons": [algo.note],
                          "estimate_seconds": _estimate(algo, rows), "tunable": algo.tunable})
    metrics = list(M.METRICS[problem])
    default = "f1_macro" if problem == "classification" else "rmse"
    notes = []
    if not installed:
        notes.append(f"The {pretrained.EMBEDDERS[key].label} model is not installed, so only TF-IDF models can run "
                     "(an admin can run `python -m scripts.download_models`).")
    if review["task"] == "llm_labeling":
        notes.append(f"Models learn only from the {rows:,} rows you approved at the labelling step.")
    return {"problem_type": problem, "shortlist": shortlist, "metrics": metrics, "default_metric": default,
            "rows": rows, "embed_model": key, "notes": notes,
            "profile": {"level": "text", "signals": {"rows": rows, "text_columns": len(review["text_columns"]),
                                                     "extra_columns": len(review.get("extra_features") or [])},
                        "reasons": [f"{rows:,} rows", f"{len(review['text_columns'])} text column(s)",
                                    pretrained.EMBEDDERS[key].label if installed else "TF-IDF only"]}}


def prompt(state, evidence: dict) -> str | None:
    suggested = [{k: s[k] for k in ("algorithm", "label", "representation", "reasons", "estimate_seconds")}
                 for s in evidence["shortlist"] if s["suggested"]]
    if len(suggested) <= 2:
        return None
    facts = {k: evidence[k] for k in ("problem_type", "rows", "metrics")}
    return f"""You are the NLP Model Selection agent of an ML platform.
Choose which of the allowed text models to train (2 to 6) and the metric. Mix representations:
TF-IDF models (fast, strong on specific words), embedding models (meaning, synonyms) and, with
few rows, the fine-tuned model. Keep the total estimate_seconds reasonable (about 10 minutes).
Only use algorithm keys from allowed_models and a metric from metrics.
{DATA_RULE}

{data_block({**facts, "allowed_models": suggested})}

Reply with ONLY a JSON object:
{{"models": [{{"algorithm": "key", "reason": "short"}}], "metric": "one of metrics", "reason": "one sentence"}}"""


def fallback(state, evidence: dict) -> ModelSelection:
    chosen = []
    for s in evidence["shortlist"]:
        if not s["suggested"]:
            continue
        if s["representation"] == "setfit" and evidence["rows"] > SETFIT_DEFAULT_MAX_ROWS:
            continue
        chosen.append(ModelChoice(algorithm=s["algorithm"], reason="; ".join(s["reasons"])))
    return ModelSelection(models=chosen, metric=evidence["default_metric"],
                          reason="TF-IDF and embedding models; fine-tuning when there are few rows")


def validate(state, evidence: dict, plan: ModelSelection):
    allowed = {s["algorithm"] for s in evidence["shortlist"] if s["suggested"]}
    models, rejected, seen = [], [], set()
    for item in plan.models:
        if item.algorithm not in allowed:
            rejected.append({"item": item.model_dump(), "reason": "not in the rules shortlist for this data"})
        elif item.algorithm not in seen:
            seen.add(item.algorithm)
            models.append(item)
    metric = plan.metric
    if metric not in evidence["metrics"]:
        rejected.append({"item": {"metric": metric}, "reason": f"unknown metric; using {evidence['default_metric']}"})
        metric = evidence["default_metric"]
    if not models:
        return fallback(state, evidence), rejected
    return ModelSelection(models=models, metric=metric, reason=plan.reason), rejected


SPEC = AgentSpec(name="nlp_model_selection", version=1, output_model=ModelSelection, analyze=analyze, prompt=prompt,
                 fallback=fallback, validate=validate)
