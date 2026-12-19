"""
Anomaly detectors behind one interface. Every score here means: HIGHER = MORE UNUSUAL.

scikit-learn says "lower = unusual" (score_samples), PyOD says "higher = unusual"
(decision_function); the Detector hides that, so metrics, thresholds and the saved bundle
never have to know which library a model came from.
"""

import importlib.util
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM


@dataclass(frozen=True)
class AdAlgorithm:
    label: str
    family: str
    package: str | None
    make: Callable[[dict, int, int], object]       # (params, seed, n_jobs) -> estimator
    space: Callable | None = None                  # optuna trial -> params
    max_rows: int | None = None                    # above this the rules leave it out (user may still pick it)
    max_width: int | None = None                   # most encoded columns it handles well
    note: str = ""


def _iforest(p, seed, n_jobs):
    return IsolationForest(n_estimators=p.get("n_estimators", 200), max_samples=p.get("max_samples", "auto"),
                           max_features=p.get("max_features", 1.0), random_state=seed, n_jobs=n_jobs)


def _lof(p, seed, n_jobs):
    return LocalOutlierFactor(n_neighbors=p.get("n_neighbors", 20), novelty=True, n_jobs=n_jobs)


def _ocsvm(p, seed, n_jobs):
    return OneClassSVM(nu=p.get("nu", 0.05), gamma=p.get("gamma", "scale"))


def _robust_cov(p, seed, n_jobs):
    return EllipticEnvelope(support_fraction=p.get("support_fraction"), random_state=seed)


def _pyod(name: str):
    def make(p, seed, n_jobs):
        if name == "ecod":
            from pyod.models.ecod import ECOD
            return ECOD()
        if name == "copod":
            from pyod.models.copod import COPOD
            return COPOD()
        from pyod.models.hbos import HBOS
        return HBOS(n_bins=p.get("n_bins", 10))
    return make


ALGORITHMS: dict[str, AdAlgorithm] = {
    "ad_isolation_forest": AdAlgorithm(
        "Isolation Forest", "tree", None, _iforest,
        space=lambda t: {"n_estimators": t.suggest_int("n_estimators", 100, 400, step=50),
                         "max_samples": t.suggest_categorical("max_samples", ["auto", 0.5, 1.0]),
                         "max_features": t.suggest_float("max_features", 0.5, 1.0)},
        note="isolates unusual rows with random splits; fast on large data"),
    "ad_lof": AdAlgorithm(
        "Local Outlier Factor", "neighbors", None, _lof,
        space=lambda t: {"n_neighbors": t.suggest_int("n_neighbors", 5, 100, log=True)},
        max_rows=50_000, note="rows far from their neighbours; good for local clusters"),
    "ad_ocsvm": AdAlgorithm(
        "One-Class SVM", "kernel", None, _ocsvm,
        space=lambda t: {"nu": t.suggest_float("nu", 0.01, 0.2, log=True),
                         "gamma": t.suggest_categorical("gamma", ["scale", 0.01, 0.1, 1.0])},
        max_rows=20_000, note="a smooth boundary around normal data; slow on many rows"),
    "ad_robust_cov": AdAlgorithm(
        "Robust Covariance", "statistical", None, _robust_cov, max_width=30,
        note="distance from a robust Gaussian centre; best for a few numeric columns"),
    "ad_ecod": AdAlgorithm(
        "ECOD", "statistical", "pyod", _pyod("ecod"),
        note="tail probabilities per column; no tuning, very fast"),
    "ad_copod": AdAlgorithm(
        "COPOD", "statistical", "pyod", _pyod("copod"),
        note="copula tail probabilities; no tuning, very fast"),
    "ad_hbos": AdAlgorithm(
        "HBOS", "statistical", "pyod", _pyod("hbos"),
        space=lambda t: {"n_bins": t.suggest_int("n_bins", 5, 50)},
        note="histograms per column; very fast, ignores interactions"),
}


def available(key: str) -> bool:
    package = ALGORITHMS[key].package
    return package is None or importlib.util.find_spec(package) is not None


class Detector:
    """Fitted preparation + estimator. raw_scores / fit_scores: higher = more unusual."""

    def __init__(self, algorithm: str, prep: ColumnTransformer, params: dict, seed: int, n_jobs: int):
        self.algorithm, self.prep, self.params = algorithm, clone(prep), dict(params or {})
        self.estimator = ALGORITHMS[algorithm].make(self.params, seed, n_jobs)
        self.pyod = ALGORITHMS[algorithm].package == "pyod"

    def fit(self, X: pd.DataFrame) -> "Detector":
        matrix = np.asarray(self.prep.fit_transform(X), dtype=float)
        self.width_ = matrix.shape[1]
        self.estimator.fit(matrix)
        self._fit_scores = self._from_fit(matrix)
        return self

    def _from_fit(self, matrix: np.ndarray) -> np.ndarray:
        if self.pyod:
            return np.asarray(self.estimator.decision_scores_, dtype=float)
        if isinstance(self.estimator, LocalOutlierFactor):
            # a training row is its own neighbour in score_samples; the fit-time factor is the honest one
            return -np.asarray(self.estimator.negative_outlier_factor_, dtype=float)
        return -np.asarray(self.estimator.score_samples(matrix), dtype=float)

    def fit_scores(self) -> np.ndarray:
        return self._fit_scores

    def raw_scores(self, X: pd.DataFrame) -> np.ndarray:
        matrix = np.asarray(self.prep.transform(X), dtype=float)
        if self.pyod:
            scores = self.estimator.decision_function(matrix)
        else:
            scores = -self.estimator.score_samples(matrix)
        scores = np.asarray(scores, dtype=float)
        if not np.all(np.isfinite(scores)):
            raise ValueError("the detector produced NaN or infinite scores")
        return scores

    def drop_fit_scores(self) -> "Detector":
        """The saved bundle does not need the per-row training scores."""
        self._fit_scores = None
        return self


def build(algorithm: str, prep: ColumnTransformer, params: dict, seed: int, n_jobs: int) -> Detector:
    return Detector(algorithm, prep, params, seed, n_jobs)
