"""
Dataset complexity profile and the rules shortlist (deterministic; the model selection
agent and the user decide within / beyond it).

Measured on the TRAINING split only. The non-linearity signal is a quick 3-fold test on a
sample: a linear model versus a small tree ensemble. A large gap means the data is not
linear and tree / boosting models deserve more of the budget.
"""

import math
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from app.ml import metrics as M
from app.ml.models import ALGORITHMS, for_problem


QUICK_SAMPLE = 3000
LARGE_ROWS = 100_000
SMALL_ROWS = 1_000
FAST_ONLY = ("linear", "boosting")


def _sample(X, y, n, seed):
    if len(X) <= n:
        return X, y
    idx = np.random.default_rng(seed).choice(len(X), size=n, replace=False)
    return X.iloc[idx], (y.iloc[idx] if y is not None else None)


def _quick_cv(pipe, X, y, problem, seed) -> tuple[float, float]:
    splitter = (StratifiedKFold(3, shuffle=True, random_state=seed) if problem == "classification"
                else KFold(3, shuffle=True, random_state=seed))
    scores, started = [], time.perf_counter()
    metric = "balanced_accuracy" if problem == "classification" else "r2"
    for train_idx, test_idx in splitter.split(X, y):
        model = clone(pipe).fit(X.iloc[train_idx], y.iloc[train_idx])
        scores.append(M.score(metric, model, X.iloc[test_idx], y.iloc[test_idx]))
    return float(np.mean(scores)), (time.perf_counter() - started) / 3


def profile(data, preprocessor) -> dict:
    X, y, problem, seed = data.X_train, data.y_train, data.problem_type, data.seed
    rows = len(X)
    sample_X, sample_y = _sample(X, y, QUICK_SAMPLE, seed)
    encoded = clone(preprocessor).fit(sample_X, sample_y)
    n_encoded = len(encoded.get_feature_names_out())

    signals = {
        "rows": rows,
        "features": X.shape[1],
        "encoded_features": n_encoded,
        "features_per_row": round(n_encoded / max(rows, 1), 4),
        "high_cardinality_columns": sum(1 for c, m in data.categorical.items()
                                        if m in ("frequency", "binary") or X[c].nunique() > 10),
        "missing_pct": round(100 * float(X.isna().mean().mean()), 2),
    }
    numeric = X[data.numeric].select_dtypes("number") if data.numeric else pd.DataFrame()
    if numeric.shape[1] >= 2:
        corr = numeric.corr().abs().to_numpy()
        signals["correlated_pairs"] = int((np.triu(corr, 1) > 0.9).sum())
    else:
        signals["correlated_pairs"] = 0

    unit_seconds, gap = 0.05, None
    if problem in ("classification", "regression") and sample_y is not None and len(sample_X) >= 30:
        counts = y.value_counts(normalize=True) if problem == "classification" else None
        if counts is not None:
            signals["classes"] = int(len(counts))
            signals["minority_share"] = round(float(counts.min()), 4)
        linear = (LogisticRegression(max_iter=1000) if problem == "classification" else Ridge())
        tree = (HistGradientBoostingClassifier(max_iter=100, random_state=seed) if problem == "classification"
                else HistGradientBoostingRegressor(max_iter=100, random_state=seed))
        try:
            linear_score, _ = _quick_cv(Pipeline([("pre", preprocessor), ("m", linear)]), sample_X, sample_y,
                                        problem, seed)
            tree_score, tree_fit = _quick_cv(Pipeline([("pre", preprocessor), ("m", tree)]), sample_X, sample_y,
                                             problem, seed)
            gap = round(tree_score - linear_score, 4)
            signals["linear_score"], signals["tree_score"] = round(linear_score, 4), round(tree_score, 4)
            signals["nonlinearity_gap"] = gap
            unit_seconds = max(tree_fit, 0.01) * rows / max(len(sample_X), 1)  # HistGB fit on all train rows
        except Exception as e:  # the profile must not block training
            signals["quick_test_error"] = str(e)[:200]

    level, reasons = "simple", []
    if gap is not None and gap >= 0.05:
        reasons.append(f"tree model beats linear by {gap:.3f} (non-linear data)")
    if signals["encoded_features"] > 100:
        reasons.append(f"{signals['encoded_features']} features after encoding")
    if signals["high_cardinality_columns"] >= 3:
        reasons.append(f"{signals['high_cardinality_columns']} high-cardinality categorical columns")
    if signals.get("minority_share", 1) < 0.1:
        reasons.append(f"strong class imbalance ({signals['minority_share']:.0%} minority)")
    if rows > LARGE_ROWS:
        reasons.append(f"{rows:,} rows")
    if len(reasons) >= 2 or (gap is not None and gap >= 0.10):
        level = "complex"
    elif reasons or (gap is not None and gap >= 0.02) or signals["missing_pct"] > 10:
        level = "moderate"
    if signals["missing_pct"] > 10:  # every label carries its evidence
        reasons.append(f"{signals['missing_pct']:.1f}% of the values are missing")
    if gap is not None and 0.02 <= gap < 0.05:
        reasons.append(f"tree model beats linear by {gap:.3f} (mildly non-linear)")
    if gap is not None and gap < 0.02:
        reasons.append(f"linear model is about as good as trees (gap {gap:.3f})")
    if not reasons:
        reasons.append("small, clean, mostly linear data")
    return {"level": level, "reasons": reasons, "signals": signals, "unit_seconds": round(unit_seconds, 4)}


def estimate_seconds(algorithm, rows: int, unit_seconds: float, folds: int) -> float:
    """Rough time for the baseline (one CV pass), from the measured HistGB fit time."""
    base_rows = 10_000
    ratio = max(rows / base_rows, 0.01)
    growth = {"linear": 1.0, "nlogn": max(1.0, math.log10(max(rows, 10)) / 4),
              "quadratic": max(ratio, 1.0)}[algorithm.scaling]
    return round(unit_seconds * algorithm.cost * growth * folds, 1)


def shortlist(prof: dict, problem: str, folds: int) -> list[dict]:
    """Every algorithm of the problem type, with suggested yes/no, the reason and a time estimate."""
    s = prof["signals"]
    rows, level = s["rows"], prof["level"]
    items = []
    for algo in for_problem(problem):
        excluded = None
        if algo.max_rows and rows > algo.max_rows:
            excluded = f"too slow for {rows:,} rows (rule: at most {algo.max_rows:,})"
        elif rows > LARGE_ROWS and algo.family not in FAST_ONLY and problem != "clustering":
            excluded = f"large data ({rows:,} rows): only linear and boosting models are fast enough"
        reasons = []
        if algo.family == "linear":
            reasons.append("fast, easy to explain" + ("; data looks linear" if level == "simple" else ""))
        if algo.family in ("boosting", "ensemble") and level != "simple":
            reasons.append(f"handles {level} non-linear patterns")
        if algo.key == "catboost" and s.get("high_cardinality_columns", 0):
            reasons.append("strong with many categories")
        if algo.key in ("hist_gradient_boosting", "lightgbm", "xgboost") and s.get("missing_pct", 0) > 0:
            reasons.append("handles missing values well")
        if rows < SMALL_ROWS and algo.family in ("boosting",):
            reasons.append("small data: tuned with strong regularization")
        estimate = estimate_seconds(algo, rows, prof["unit_seconds"], folds if problem != "clustering" else 1)
        items.append({"algorithm": algo.key, "label": algo.label, "family": algo.family,
                      "suggested": excluded is None, "excluded_reason": excluded,
                      "reasons": reasons, "estimate_seconds": estimate})
    return items
