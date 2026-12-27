"""Final fit on the whole training split, holdout metrics, importance, and the saved model file."""

import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.inspection import permutation_importance

from app.ml import imbalance
from app.ml import metrics as M
from app.ml.inference import input_schema, library_versions
from app.ml.models import ALGORITHMS
from app.services.tabular_io import replace_with_retry


IMPORTANCE_ROWS = 2000


def final_fit(trainer, algorithm: str, params: dict):
    pipe = trainer._pipeline(algorithm, params)
    data = trainer.data
    if data.problem_type == "clustering":
        labels = pipe.fit_predict(data.X_train)
        transformed = np.asarray(pipe.named_steps["pre"].transform(data.X_train), dtype=float)
        sizes = {str(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))}
        report = {"silhouette": round(M.clustering_score(transformed, labels, data.seed), 6),
                  "clusters": len([k for k in sizes if k != "-1"]), "cluster_sizes": sizes}
        return pipe, report
    pipe.fit(data.X_train, data.y_train)
    chosen = None
    if (getattr(trainer.plan, "imbalance", None) or {}).get("threshold"):
        # the cut-off is chosen on cross-validated predictions of the training split, never on the holdout
        chosen = imbalance.tune_threshold(trainer, algorithm, params)
        if chosen and chosen["tuned"]:
            pipe = imbalance.ThresholdModel(pipe, chosen["threshold"])
    report = M.holdout_report(data.problem_type, pipe, data.X_test, data.y_test, data.classes)
    if chosen:
        report["threshold"] = chosen
    return pipe, report


def importance(pipe, data, metric: str) -> list[dict]:
    """Permutation importance on (a sample of) the holdout set, per ORIGINAL column."""
    if data.problem_type == "clustering" or data.X_test is None or len(data.X_test) < 10:
        return []
    X, y = data.X_test, data.y_test
    if len(X) > IMPORTANCE_ROWS:
        idx = np.random.default_rng(data.seed).choice(len(X), size=IMPORTANCE_ROWS, replace=False)
        X, y = X.iloc[idx], y.iloc[idx]
    n_classes = len(data.classes) if data.classes else None
    result = permutation_importance(pipe, X, y, n_repeats=3, random_state=data.seed,
                                    scoring=lambda est, Xs, ys: M.score(metric, est, Xs, ys, n_classes))
    ranked = sorted(zip(X.columns, result.importances_mean, result.importances_std), key=lambda t: -t[1])
    return [{"feature": str(name), "importance": round(float(mean), 6), "std": round(float(std), 6)}
            for name, mean, std in ranked[:20]]


def save(pipe, data, algorithm: str, metric: str, directory: Path) -> Path:
    """The fitted pipeline plus what inference needs: feature plan, raw input schema, library versions."""
    directory.mkdir(parents=True, exist_ok=True)
    bundle = {"pipeline": pipe, "algorithm": algorithm, "label": ALGORITHMS[algorithm].label,
              "problem_type": data.problem_type, "target": data.target, "classes": data.classes,
              "features": list(data.X_train.columns), "metric": metric,
              "feature_plan": data.feature_plan, "input_schema": input_schema(data),
              "library_versions": library_versions(), "bundle_format": 2}
    final = directory / f"{algorithm}.joblib"
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".part")
    os.close(fd)
    joblib.dump(bundle, tmp, compress=3)
    replace_with_retry(Path(tmp), final)
    return final
