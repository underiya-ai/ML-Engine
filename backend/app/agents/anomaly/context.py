"""Shared helpers of the anomaly agents: the approved choices and the training data."""

import os

import numpy as np

from app.agents.tabular.context import output
from app.ml.anomaly import prep as ad_prep, train as ad_train
from app.ml.data import seed_for
from app.services.tabular_io import read_table


SCORED_STAGE = "anomaly_scored"


def choice(state) -> dict:
    """What the human approved at the review: features, optional label, expected share."""
    approved = state.approved.get("anomaly_review")
    if approved is None:
        raise RuntimeError("No approved anomaly review: this step cannot run")
    return approved["actions"]


def prep_plan(state) -> ad_prep.PrepPlan:
    approved = state.approved.get("anomaly_prep_plan")
    if approved is None:
        raise RuntimeError("No approved preparation plan: this step cannot run")
    a = approved["actions"]
    return ad_prep.PrepPlan(a["numeric_missing"], a["categorical_encoding"], a["scaling"], list(a["log_columns"]))


def kinds(state) -> dict[str, str]:
    """numeric | categorical for every usable column (from the profiler)."""
    return ((state.agents.get("anomaly_profiler") or {}).get("evidence") or {}).get("kinds") or {}


def split_features(state, features: list[str]) -> tuple[list[str], list[str]]:
    k = kinds(state)
    return [f for f in features if k.get(f) == "numeric"], [f for f in features if k.get(f) == "categorical"]


def label_vector(frame, column: str | None, positive: str | None):
    if not column:
        return None
    return (frame[column].astype(str) == str(positive)).to_numpy(dtype=int)


def n_jobs() -> int:
    return int(os.environ.get("AML_WORKER_CPUS") or max(1, (os.cpu_count() or 2) - 1))


def load_frame(state):
    return read_table(state.file_path, encoding=state.file_encoding)


def data(state, frame=None) -> ad_train.AdData:
    review = choice(state)
    frame = load_frame(state) if frame is None else frame
    numeric, categorical = split_features(state, review["features"])
    X = ad_prep.coerce(frame, numeric, categorical)
    y = label_vector(frame, review.get("label_column"), review.get("positive_value"))
    return ad_train.make_data(X, numeric, categorical, prep_plan(state), seed_for(state.workflow_id), n_jobs(), y)


def training_plan(state) -> dict:
    approved = state.approved.get("anomaly_training_plan")
    if approved is None:
        raise RuntimeError("No approved training plan: training cannot run")
    return approved["actions"]


def threshold_share(state) -> float:
    approved = state.approved.get("anomaly_threshold")
    if approved is None:
        raise RuntimeError("No approved threshold: evaluation cannot run")
    return float(approved["actions"]["share"])


def best_trained(state, candidates) -> list:
    """Trained candidates, best first (every anomaly metric: higher is better)."""
    return sorted((c for c in candidates if c.status == "trained" and c.cv_mean is not None),
                  key=lambda c: -c.cv_mean)


def all_scores(detector, d: ad_train.AdData) -> np.ndarray:
    """Raw scores of every row: the fitted rows keep their fit-time score, the rest are scored in chunks."""
    raw = np.empty(len(d.X), dtype=float)
    raw[d.fit_rows] = detector.fit_scores()
    rest = np.setdiff1d(np.arange(len(d.X)), d.fit_rows, assume_unique=True)
    for start in range(0, len(rest), 50_000):
        chunk = rest[start:start + 50_000]
        raw[chunk] = ad_train.score_rows(detector, d, chunk)
    return raw


def review_output(state) -> dict:
    return output(state, "anomaly_problem")
