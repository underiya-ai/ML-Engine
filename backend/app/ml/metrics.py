"""Metrics: one scorer per (problem, metric), always 'higher is better' inside, shown with its real sign."""

import numpy as np
from sklearn import metrics as skm


METRICS = {
    "classification": ("f1_macro", "accuracy", "balanced_accuracy", "roc_auc"),
    "regression": ("rmse", "mae", "r2"),
    "clustering": ("silhouette",),
    "forecasting": ("mase", "mae", "rmse", "smape"),
    "anomaly_detection": ("pr_auc", "roc_auc", "precision_at_k", "stability"),
}
LOWER_IS_BETTER = {"rmse", "mae", "davies_bouldin", "mase", "smape"}
SILHOUETTE_SAMPLE = 10_000


def default_metric(problem: str, minority_share: float | None = None) -> str:
    if problem == "classification":
        return "f1_macro" if minority_share is not None and minority_share < 0.35 else "accuracy"
    return {"regression": "rmse", "clustering": "silhouette"}[problem]


def to_display(metric: str, score: float | None) -> float | None:
    """Internal score (higher is better) -> the number people expect (RMSE positive)."""
    if score is None:
        return None
    return -score if metric in LOWER_IS_BETTER else score


def score(metric: str, estimator, X, y, n_classes: int | None = None) -> float:
    """Higher is better."""
    if metric == "roc_auc":
        if hasattr(estimator, "predict_proba"):
            scores = estimator.predict_proba(X)
        else:  # e.g. SVC: ranking scores are enough for AUC
            scores = estimator.decision_function(X)
            if scores.ndim == 1:
                scores = np.column_stack([-scores, scores])
        if (n_classes or scores.shape[1]) == 2:
            return float(skm.roc_auc_score(y, scores[:, 1]))
        if not hasattr(estimator, "predict_proba"):  # multiclass AUC needs probabilities
            raise ValueError("roc_auc needs class probabilities for more than two classes")
        return float(skm.roc_auc_score(y, scores, multi_class="ovr", labels=list(range(scores.shape[1]))))
    if metric in ("average_precision", "hits_at_20"):  # link prediction: y = 1 for a real edge, 0 for a non-edge
        ranked = estimator.predict_proba(X)[:, 1]
        return ranking_score(metric, np.asarray(y), ranked)
    pred = estimator.predict(X)
    value = {
        "accuracy": lambda: skm.accuracy_score(y, pred),
        "balanced_accuracy": lambda: skm.balanced_accuracy_score(y, pred),
        "f1_macro": lambda: skm.f1_score(y, pred, average="macro", zero_division=0),
        "rmse": lambda: -float(np.sqrt(skm.mean_squared_error(y, pred))),
        "mae": lambda: -skm.mean_absolute_error(y, pred),
        "r2": lambda: skm.r2_score(y, pred),
    }[metric]()
    return float(value)


def label_score(metric: str, y, pred) -> float:
    """A label metric from true and predicted class codes (used to choose a decision threshold)."""
    return float({"accuracy": lambda: skm.accuracy_score(y, pred),
                  "balanced_accuracy": lambda: skm.balanced_accuracy_score(y, pred),
                  "f1_macro": lambda: skm.f1_score(y, pred, average="macro", zero_division=0)}[metric]())


def per_class(y, pred, classes: list) -> list[dict]:
    """Precision, recall and F1 of every class: shows a model that ignores a rare class."""
    labels = list(range(len(classes)))
    p, r, f, s = skm.precision_recall_fscore_support(y, pred, labels=labels, average=None, zero_division=0)
    return [{"label": str(classes[i]), "precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
             "f1": round(float(f[i]), 4), "support": int(s[i])} for i in labels]


def ranking_score(metric: str, y, scores) -> float:
    """average_precision, or hits_at_20: share of real edges scored above the 20th best non-edge (OGB style)."""
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    if metric == "average_precision":
        return float(skm.average_precision_score(y, scores))
    if metric == "roc_auc":
        return float(skm.roc_auc_score(y, scores))
    negatives = np.sort(scores[y == 0])[::-1]
    if len(negatives) == 0:
        return 1.0
    cut = negatives[min(19, len(negatives) - 1)]
    return float((scores[y == 1] > cut).mean())


def clustering_score(X_transformed, labels, seed: int) -> float:
    """Silhouette on a sample; a result with one cluster (or only noise) scores -1."""
    labels = np.asarray(labels)
    valid = labels != -1
    if len(set(labels[valid])) < 2 or valid.sum() < 3:
        return -1.0
    X_valid, labels_valid = X_transformed[valid], labels[valid]
    size = min(SILHOUETTE_SAMPLE, len(labels_valid))
    return float(skm.silhouette_score(X_valid, labels_valid, sample_size=size, random_state=seed))


def holdout_report(problem: str, estimator, X, y, classes: list | None) -> dict:
    """Every metric of the problem type on the holdout set, plus a confusion matrix / residual summary."""
    out = {}
    n_classes = len(classes) if classes else None
    for metric in METRICS[problem]:
        try:
            out[metric] = round(to_display(metric, score(metric, estimator, X, y, n_classes)), 6)
        except Exception:  # e.g. ROC AUC for a model without probabilities
            out[metric] = None
    pred = estimator.predict(X)
    if problem == "classification":
        labels = list(range(len(classes)))
        out["confusion_matrix"] = {"labels": [str(c) for c in classes],
                                   "matrix": skm.confusion_matrix(y, pred, labels=labels).tolist()}
        out["per_class"] = per_class(y, pred, classes)
    else:
        residuals = np.asarray(y, dtype=float) - np.asarray(pred, dtype=float)
        out["residuals"] = {"mean": round(float(residuals.mean()), 6), "std": round(float(residuals.std()), 6),
                            "p95_abs": round(float(np.percentile(np.abs(residuals), 95)), 6)}
    return out
