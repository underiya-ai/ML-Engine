"""
Vision Model Selection (rules): which backbone + classifier pairs can run and how long they
take. Rules only: the choice depends on counts, and images never go to an LLM.
"""

from app.agents.base import AgentSpec
from app.agents.schemas import ModelChoice, ModelSelection
from app.agents.vision import context
from app.ml import metrics as M
from app.ml.vision import models as vision_models, pretrained


FOLDS = 3
LIGHTGBM_MIN_IMAGES = 200      # with fewer images, trees on 384-512 features overfit; suggest them only above
FINETUNE_MIN_IMAGES = 100      # Phase 7e2: below this, fine-tuning gains little and overfits
REMOTE_IMAGES_PER_SECOND = 120  # a Kaggle T4 with mixed precision, image decoding included (rough)
REMOTE_START_SECONDS = 240      # queue, start and the backbone download


def _estimate(algo, images: int) -> float:
    if algo.representation == "finetuned":       # on the remote GPU: fits x epochs x images, plus start-up
        epochs = 8
        return round(REMOTE_START_SECONDS + images * epochs * (FOLDS + 1) / REMOTE_IMAGES_PER_SECOND, 1)
    per_fit = images / 1000 * (0.4 if algo.family == "linear" else 3.0)
    return round(per_fit * (FOLDS + 1), 1)


def analyze(state) -> dict:
    review = context.choice(state)
    report = context.features_report(state)
    images = int(report.get("images") or 0)
    shortlist = []
    for algo in vision_models.for_backbones(review["backbones"]):
        unavailable = None if pretrained.available(algo.backbone) else pretrained.missing_reason(algo.backbone)
        finetuned = algo.representation == "finetuned"
        excluded = (f"only {images:,} images: trees tend to overfit below {LIGHTGBM_MIN_IMAGES}"
                    if algo.family == "boosting" and images < LIGHTGBM_MIN_IMAGES else None)
        if finetuned and images < FINETUNE_MIN_IMAGES:
            excluded = f"only {images:,} images: fine-tuning gains little below {FINETUNE_MIN_IMAGES}"
        shortlist.append({"algorithm": algo.key, "label": algo.label, "family": algo.family,
                          "representation": f"{algo.backbone} (fine-tuned)" if finetuned else algo.backbone,
                          # a fine-tuned model is only picked on the approval, with Kaggle GPU and consent
                          "suggested": not unavailable and not excluded and not finetuned,
                          "unavailable": unavailable, "excluded_reason": excluded, "reasons": [algo.note],
                          "estimate_seconds": _estimate(algo, images), "tunable": algo.tunable,
                          "remote_only": finetuned})
    classes = review["classes"]
    return {"problem_type": "classification", "shortlist": shortlist, "metrics": list(M.METRICS["classification"]),
            "default_metric": "f1_macro" if len(classes) > 2 else "accuracy", "rows": images,
            "notes": [f"The pretrained features were computed once ({', '.join(review['backbones'])}); every model "
                      "below only learns the last step on top of them."],
            "profile": {"level": "image", "signals": {"images": images, "classes": len(classes)},
                        "reasons": [f"{images:,} images", f"{len(classes)} classes",
                                    ", ".join(pretrained.BACKBONES[b].label for b in review["backbones"])]}}


def fallback(state, evidence: dict) -> ModelSelection:
    chosen = [ModelChoice(algorithm=s["algorithm"], reason="; ".join(s["reasons"]))
              for s in evidence["shortlist"] if s["suggested"]]
    return ModelSelection(models=chosen, metric=evidence["default_metric"],
                          reason="a linear model on every approved backbone; trees when there are enough images")


def validate(state, evidence: dict, plan: ModelSelection):
    return plan, []


SPEC = AgentSpec(name="vision_model_selection", version=1, output_model=ModelSelection, analyze=analyze,
                 fallback=fallback, validate=validate)
