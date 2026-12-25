"""
Image model registry: each candidate = a pretrained backbone + a classifier on top.
Search spaces are fixed here; an LLM never writes hyperparameters.

    ImageEmbedding (backbone, nothing learned) -> classifier (Logistic Regression / LightGBM)

Phase 7e2: "fine-tuned" candidates train the backbone itself on the user's Kaggle GPU (never on
CPU); the server then uses the returned weights and fits the Logistic Regression here.
"""

from dataclasses import dataclass
from typing import Callable

import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.ml.vision import pretrained
from app.ml.vision.features import ImageEmbedding


IMAGE_COLUMN = "image"


@dataclass(frozen=True)
class VisionAlgorithm:
    key: str
    label: str
    backbone: str
    family: str                       # linear | boosting
    make: Callable[[dict, int, int], object]   # (params, seed, n_jobs) -> classifier
    space: Callable[[object, str], dict]
    note: str = ""
    tunable: bool = True
    problems: tuple[str, ...] = ("classification",)
    representation: str = "embedding"        # embedding (frozen) | finetuned (remote GPU only)

    @property
    def needs(self) -> tuple[str, ...]:
        return (self.backbone,)


def _model_params(params: dict) -> dict:
    return {k[2:]: v for k, v in params.items() if k.startswith("m_")}


def _logreg(p, seed, n_jobs):
    # sklearn 1.10: alpha (= 1 / C) replaces C; the search space explores C (same as tabular / text)
    return LogisticRegression(alpha=1.0 / p.get("C", 4.0), max_iter=3000, class_weight=p.get("class_weight"),
                              random_state=seed)


def _lgbm(p, seed, n_jobs):
    return lgb.LGBMClassifier(n_estimators=p.get("n_estimators", 300), learning_rate=p.get("learning_rate", 0.05),
                              num_leaves=p.get("num_leaves", 15), min_child_samples=p.get("min_child_samples", 10),
                              colsample_bytree=p.get("colsample_bytree", 0.5), class_weight=p.get("class_weight"),
                              random_state=seed, n_jobs=n_jobs, verbose=-1)


def _balance(trial) -> dict:
    return {"m_class_weight": trial.suggest_categorical("m_class_weight", [None, "balanced"])}


def _space_logreg(trial, problem):
    return {"m_C": trial.suggest_float("m_C", 0.05, 50, log=True), **_balance(trial)}


def _space_lgbm(trial, problem):
    return {"m_n_estimators": trial.suggest_int("m_n_estimators", 100, 800, log=True),
            "m_learning_rate": trial.suggest_float("m_learning_rate", 0.01, 0.2, log=True),
            "m_num_leaves": trial.suggest_int("m_num_leaves", 4, 48, log=True),
            "m_min_child_samples": trial.suggest_int("m_min_child_samples", 3, 40),
            "m_colsample_bytree": trial.suggest_float("m_colsample_bytree", 0.2, 1.0), **_balance(trial)}


def _algorithms() -> list[VisionAlgorithm]:
    out = []
    for backbone in pretrained.BACKBONES.values():
        short = backbone.label.split(" (")[0]
        out.append(VisionAlgorithm(f"vision_{backbone.key}_logreg", f"{short} + Logistic Regression", backbone.key,
                                   "linear", _logreg, _space_logreg,
                                   note="a straight line through the pretrained features: fast, strong with few images"))
        out.append(VisionAlgorithm(f"vision_{backbone.key}_lightgbm", f"{short} + LightGBM", backbone.key,
                                   "boosting", _lgbm, _space_lgbm,
                                   note="trees on the pretrained features: can find non-linear patterns"))
        out.append(VisionAlgorithm(f"vision_{backbone.key}_finetuned", f"Fine-tuned {short}", backbone.key,
                                   "linear", _logreg, _space_logreg, tunable=False, representation="finetuned",
                                   note="trains the whole model on your images on a Kaggle GPU; "
                                        "often the most accurate"))
    return out


ALGORITHMS: dict[str, VisionAlgorithm] = {a.key: a for a in _algorithms()}


def for_backbones(backbones: list[str]) -> list[VisionAlgorithm]:
    return [a for a in ALGORITHMS.values() if a.backbone in backbones]


def is_finetuned(algorithm: str) -> bool:
    algo = ALGORITHMS.get(algorithm)
    return bool(algo) and algo.representation == "finetuned"


def build(algorithm: str, params: dict, *, seed: int, n_jobs: int, cache_file: str | None = None,
          root: str | None = None, weights: bytes | None = None, sha256: str | None = None) -> Pipeline:
    algo = ALGORITHMS[algorithm]
    if algo.representation == "finetuned" and weights is None:
        raise ValueError(f"{algo.label} is trained on a remote GPU; its weights are missing")
    return Pipeline([("features", ImageEmbedding(IMAGE_COLUMN, algo.backbone, cache_file, root, weights, sha256)),
                     ("model", algo.make(_model_params(params), seed, n_jobs))])
