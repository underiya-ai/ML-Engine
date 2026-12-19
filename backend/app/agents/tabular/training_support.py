"""Shared helpers for the Phase 5 nodes: problem type, approved features, training data."""

from app.agents.tabular.context import output
from app.ml import data as ml_data
from app.ml.features import output_names


DEFAULT_BUDGET_MINUTES = 10
MIN_BUDGET_MINUTES, MAX_BUDGET_MINUTES = 1, 60
FOLD_OPTIONS = (3, 5, 10)
MANY_ROWS_FOR_FIVE_FOLDS = 50_000
MIN_TRAIN_ROWS = 20  # below this, cross-validated scores mean nothing: training is skipped, honestly


def problem_type(state) -> str:
    problem = (state.review or {}).get("problem_type")
    if problem not in ("classification", "regression", "clustering"):
        raise ValueError(f"Training needs a classification, regression or clustering problem (got '{problem}'). "
                         "Pick a different target at the review.")
    return problem


def proposed_features(state) -> list[dict]:
    return output(state, "feature_engineering").get("actions", [])


def features_named(state, names: list[str] | None) -> list[dict]:
    """The proposed features whose output columns are all in `names` (None = all of them)."""
    actions = proposed_features(state)
    if names is None:
        return actions
    wanted = set(names)
    return [a for a in actions if set(output_names(a)) <= wanted]


def prepare(state, features: list[dict], exclude: list[str]):
    problem = problem_type(state)
    data = ml_data.prepare(state, features, exclude, problem)
    return data, ml_data.build_preprocessor(data, state.approved)


def default_folds(rows: int) -> int:
    return 3 if rows > MANY_ROWS_FOR_FIVE_FOLDS else 5
