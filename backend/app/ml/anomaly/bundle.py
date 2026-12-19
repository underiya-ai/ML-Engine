"""The saved anomaly model (joblib) and scoring new rows with it."""

import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.core.json_utils import to_jsonable
from app.ml.anomaly import explain, scores
from app.ml.anomaly.models import ALGORITHMS
from app.ml.inference import library_versions
from app.services.tabular_io import replace_with_retry


PROBLEM = "anomaly_detection"
MAX_CATEGORIES_SHOWN = 20


def input_schema(X: pd.DataFrame, numeric: list[str], categorical: list[str]) -> list[dict]:
    schema = []
    for name in [*numeric, *categorical]:
        values = X[name].dropna()
        entry = {"name": name, "kind": "number" if name in numeric else "text",
                 "example": to_jsonable(values.iloc[0]) if len(values) else None}
        if name in categorical:
            levels = values.astype(str).unique()
            if len(levels) <= MAX_CATEGORIES_SHOWN:
                entry["categories"] = sorted(levels.tolist())
        schema.append(entry)
    return schema


def save(detector, *, X_fit: pd.DataFrame, numeric: list[str], categorical: list[str], fit_scores: np.ndarray,
         threshold: float, share: float, metric: str, label: dict | None, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    bundle = {
        "detector": detector.drop_fit_scores(), "pipeline": None, "algorithm": detector.algorithm,
        "label": ALGORITHMS[detector.algorithm].label, "problem_type": PROBLEM, "target": None, "classes": None,
        "features": [*numeric, *categorical], "numeric": numeric, "categorical": categorical, "feature_plan": [],
        "input_schema": input_schema(X_fit, numeric, categorical), "metric": metric,
        "quantiles": scores.quantiles(fit_scores), "threshold": float(threshold), "share": float(share),
        "baseline": explain.baseline(X_fit, numeric, categorical), "evaluation_label": label,
        "library_versions": library_versions(), "bundle_format": 4,
    }
    final = directory / f"{detector.algorithm}.joblib"
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".part")
    os.close(fd)
    joblib.dump(bundle, tmp, compress=3)
    replace_with_retry(Path(tmp), final)
    return final


def score_frame(bundle: dict, X: pd.DataFrame, with_reasons: bool = True) -> list[dict]:
    """X: the bundle's feature columns, already type-checked (inference.prepare_frame)."""
    raw = bundle["detector"].raw_scores(X)
    level = scores.percentile(raw, bundle["quantiles"])
    rows = []
    for i in range(len(X)):
        row = {"anomaly_score": round(float(level[i]), 4), "raw_score": round(float(raw[i]), 6),
               "is_anomaly": bool(raw[i] >= bundle["threshold"])}
        if with_reasons:
            row["reasons"] = [r["text"] for r in explain.reasons(X.iloc[i], bundle["baseline"])]
        rows.append(row)
    return rows
