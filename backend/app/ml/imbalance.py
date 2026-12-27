"""
Imbalanced classes: when one class is rare (fraud, churn, disease), a model can score a high
accuracy by always guessing the common class. Four tools against that:

- class weights: mistakes on the rare class cost more during training;
- resampling (SMOTE: new rare rows between real neighbours; undersampling: fewer common rows).
  It runs inside the model's own fit, so it only ever sees the rows of the current training
  fold: the CV and holdout rows are never resampled (no leakage, honest scores);
- the decision threshold (two classes): the probability above which the model says "yes",
  chosen on cross-validated predictions of the training split, never on the holdout;
- a per-class report, so a model that ignores the rare class is visible.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.neighbors import NearestNeighbors

from app.ml import metrics as M

STRATEGIES = ("auto", "class_weight", "smote", "undersample", "none")
STRATEGY_LABELS = {
    "auto": "Auto: the search tries with and without class weights",
    "class_weight": "Class weights: mistakes on the rare class cost more",
    "smote": "SMOTE: create new rare-class rows between real ones",
    "undersample": "Undersample: use fewer rows of the common class",
    "none": "None: train on the data as it is",
}
IMBALANCED_SHARE = 0.35      # below this the smallest class counts as rare
FEW_ROWS = 10                # fewer rows than this in a class: too few to learn from
SMOTE_NEIGHBOURS = 5
MAX_RESAMPLED_ROWS = 300_000
WEIGHT_PARAMS = {"class_weight": "balanced", "m_class_weight": "balanced", "auto_class_weights": "Balanced"}
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
MIN_GAIN = 0.005             # a tuned threshold must beat 0.5 by at least this on the CV predictions


def class_info(counts: dict) -> dict:
    """counts: class -> rows. Shares, the rare class and whether it is too small."""
    total = sum(counts.values()) or 1
    rare, rare_n = min(counts.items(), key=lambda kv: kv[1]) if counts else (None, 0)
    share = rare_n / total
    return {"classes": [{"value": str(k), "count": int(v), "share": round(v / total, 4)} for k, v in
                        sorted(counts.items(), key=lambda kv: -kv[1])],
            "rare_class": None if rare is None else str(rare), "rare_count": int(rare_n),
            "rare_share": round(share, 4), "imbalanced": len(counts) > 1 and share < IMBALANCED_SHARE,
            "too_few": len(counts) > 1 and rare_n < FEW_ROWS}


def recommended(info: dict, binary: bool) -> dict:
    """The default plan: weights are cheap and safe; the threshold matters most for two classes."""
    if not info.get("imbalanced"):
        return {"strategy": "auto", "threshold": False}
    return {"strategy": "class_weight" if info["rare_share"] < 0.15 else "auto", "threshold": binary}


def weight_overrides(param_names: set[str], strategy: str) -> dict:
    """Fixed hyperparameters (Phase 7H format) that make a strategy explicit, for the params a model has."""
    if strategy == "auto":
        return {}
    value = (lambda name: WEIGHT_PARAMS[name]) if strategy == "class_weight" else (lambda name: None)
    return {name: {"mode": "fixed", "value": value(name)} for name in WEIGHT_PARAMS if name in param_names}


def has_weights(param_names: set[str]) -> bool:
    return bool(param_names & set(WEIGHT_PARAMS))


# --- resampling inside fit -----------------------------------------------------------------

def _dense(X):
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)


def resample(X, y, method: str, seed: int):
    """Balanced copy of (X, y): SMOTE / random oversampling up to the largest class, or random
    undersampling down to the smallest. X is the already preprocessed numeric matrix."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        return X, y
    if method == "undersample":
        keep = np.concatenate([rng.choice(np.flatnonzero(y == c), size=counts.min(), replace=False)
                               for c in classes])
        keep.sort()
        return X[keep], y[keep]
    X = _dense(X)
    target = counts.max()
    if target * len(classes) > MAX_RESAMPLED_ROWS:
        target = max(counts.min(), MAX_RESAMPLED_ROWS // len(classes))
    parts_X, parts_y = [X], [y]
    for c, n in zip(classes, counts):
        need = int(target - n)
        if need <= 0:
            continue
        rows = X[y == c]
        if n < 2:   # nothing to interpolate between: copy the row
            new = rows[rng.integers(0, n, need)]
        else:
            k = min(SMOTE_NEIGHBOURS, n - 1)
            neighbours = NearestNeighbors(n_neighbors=k + 1).fit(rows).kneighbors(rows, return_distance=False)[:, 1:]
            base = rng.integers(0, n, need)
            other = neighbours[base, rng.integers(0, k, need)]
            gap = rng.random((need, 1))
            new = rows[base] + gap * (rows[other] - rows[base])
        parts_X.append(new)
        parts_y.append(np.full(need, c, dtype=y.dtype))
    return np.vstack(parts_X), np.concatenate(parts_y)


class Resampled(ClassifierMixin, BaseEstimator):
    """A classifier that rebalances its own training rows before fitting (the last pipeline step,
    so only the rows of the current training fold are resampled)."""

    def __init__(self, estimator=None, method="smote", seed=0):
        self.estimator = estimator
        self.method = method
        self.seed = seed

    def fit(self, X, y, **fit_params):
        Xr, yr = resample(X, y, self.method, self.seed)
        self.estimator_ = clone(self.estimator).fit(Xr, yr, **fit_params)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def __getattr__(self, name):   # predict_proba / decision_function only when the inner model has them
        if name in ("predict_proba", "decision_function") and "estimator_" in self.__dict__:
            return getattr(self.__dict__["estimator_"], name)
        raise AttributeError(name)


def wrap(model, problem: str, strategy: str, param_names: set[str], seed: int):
    """The model to put at the end of the pipeline for a strategy."""
    if problem != "classification":
        return model
    if strategy in ("smote", "undersample"):
        return Resampled(model, strategy, seed)
    if strategy == "class_weight" and not has_weights(param_names):   # e.g. k-nearest neighbours
        return Resampled(model, "smote", seed)
    return model


def class_weight_params(algorithm: str, params: dict, strategy: str, y) -> dict:
    """XGBoost weighs the rare class with scale_pos_weight (two classes): negatives / positives."""
    if strategy != "class_weight" or algorithm != "xgboost":
        return params
    y = np.asarray(y)
    positives = int((y == 1).sum())
    if len(np.unique(y)) != 2 or positives == 0:
        return params
    return {**params, "scale_pos_weight": float((y == 0).sum()) / positives}


# --- decision threshold --------------------------------------------------------------------

class ThresholdModel(ClassifierMixin, BaseEstimator):
    """A fitted two-class pipeline that says class 1 when its probability is >= threshold."""

    def __init__(self, pipeline=None, threshold=0.5):
        self.pipeline = pipeline
        self.threshold = threshold

    def fit(self, X, y):   # the pipeline is already fitted; kept for the sklearn interface
        return self

    @property
    def classes_(self):
        return self.pipeline.classes_

    @property
    def named_steps(self):
        return self.pipeline.named_steps

    @property
    def steps(self):
        return self.pipeline.steps

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)

    def predict(self, X):
        proba = self.pipeline.predict_proba(X)[:, 1]
        return np.where(proba >= self.threshold, self.classes_[1], self.classes_[0])


def _threshold_metric(metric: str) -> str:
    return metric if metric in ("f1_macro", "balanced_accuracy", "accuracy") else "f1_macro"


def _score_at(metric: str, y, proba, t) -> float:
    pred = (proba >= t).astype(int)
    return float(M.label_score(metric, y, pred))


def tune_threshold(trainer, algorithm: str, params: dict) -> dict | None:
    """The best cut-off on cross-validated probabilities of the training split (two classes only).
    Returns None when it does not apply (more classes, no probabilities)."""
    if trainer.problem != "classification" or (trainer.n_classes or 0) != 2:
        return None
    splits = getattr(trainer, "splits", None) or trainer._splits()
    y = np.asarray(trainer.y)
    proba = np.full(len(y), np.nan)
    for train_idx, test_idx in splits:
        model = trainer._pipeline(algorithm, params).fit(trainer.X.iloc[train_idx], trainer.y.iloc[train_idx])
        if not hasattr(model, "predict_proba"):
            return None
        proba[test_idx] = model.predict_proba(trainer.X.iloc[test_idx])[:, 1]
    seen = ~np.isnan(proba)
    y, proba = y[seen], proba[seen]
    metric = _threshold_metric(trainer.plan.metric)
    scores = np.array([_score_at(metric, y, proba, t) for t in THRESHOLD_GRID])
    best = int(np.argmax(scores))
    default = _score_at(metric, y, proba, 0.5)
    use = float(THRESHOLD_GRID[best]) if scores[best] >= default + MIN_GAIN else 0.5
    curve = []
    for t in np.round(np.arange(0.05, 0.951, 0.05), 2):
        pred = proba >= t
        tp = int((pred & (y == 1)).sum())
        curve.append({"threshold": float(t), "recall": round(tp / max(int((y == 1).sum()), 1), 4),
                      "precision": round(tp / max(int(pred.sum()), 1), 4) if pred.sum() else None})
    return {"threshold": use, "metric": metric, "at_default": round(default, 4),
            "at_threshold": round(_score_at(metric, y, proba, use), 4), "tuned": use != 0.5, "curve": curve,
            "positive_class_index": 1}


# --- the per-class check -------------------------------------------------------------------

def ignored_class(per_class: list[dict] | None) -> dict | None:
    """A rare class the model (almost) never finds on the holdout: recall below 10%."""
    if not per_class:
        return None
    total = sum(c["support"] for c in per_class) or 1
    worst = None
    for c in per_class:
        if c["support"] >= 5 and c["support"] / total < IMBALANCED_SHARE and c["recall"] < 0.10:
            if worst is None or c["recall"] < worst["recall"]:
                worst = c
    return worst
