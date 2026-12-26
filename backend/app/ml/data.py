"""
Training data, leakage-free.

Row-level steps that learn nothing (drop duplicates, drop rows with a missing target or a
missing value the user chose to drop) happen first. Then the holdout split. Everything that
learns a statistic (imputation, outlier fences, encoders, scalers) lives in a sklearn
ColumnTransformer that is fitted on the training part only, and again inside every CV fold.
The approved plans from the gates decide which transformer each column gets.
"""

import uuid
from dataclasses import dataclass, field

import pandas as pd
from sklearn.model_selection import train_test_split

from app.ml import features as feature_ops
from app.ml.preprocess import SCALERS, build_preprocessor  # noqa: F401 (kept here for callers)
from app.services.tabular_io import read_table


TEST_SIZE = 0.2
ONE_HOT_DEFAULT_MAX = 10


def seed_for(workflow_id: str) -> int:
    """Same workflow -> same split, same folds, same Optuna sampler."""
    return uuid.UUID(str(workflow_id)).int % (2**31 - 1)


@dataclass
class TrainingData:
    problem_type: str
    target: str | None
    X_train: pd.DataFrame
    y_train: pd.Series | None
    X_test: pd.DataFrame | None
    y_test: pd.Series | None
    classes: list | None
    numeric: list[str]
    categorical: dict[str, str]                      # column -> encoding method
    excluded: dict[str, str] = field(default_factory=dict)  # column -> reason
    new_features: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    seed: int = 0
    column_plans: dict[str, dict] = field(default_factory=dict)  # what each column gets (UI / report)
    feature_plan: list[dict] = field(default_factory=list)      # engineered features, replayed at inference


def _approved_actions(approved: dict, kind: str) -> list[dict]:
    return (approved.get(kind) or {}).get("actions") or []


def load_frame(state) -> pd.DataFrame:
    return read_table(state.file_path, encoding=state.file_encoding)


def feature_columns(state, frame: pd.DataFrame) -> list[str]:
    removed = set((state.review or {}).get("columns_to_remove") or [])
    removed |= {a["column"] for a in _approved_actions(state.approved, "cleaning_plan") if a["action"] == "drop_column"}
    for kind in ("encoding_plan", "scaling_plan"):
        removed |= {a["column"] for a in _approved_actions(state.approved, kind) if a.get("method") == "drop"}
    return [c for c in frame.columns if c not in removed and c != state.target_column]


def prepare(state, feature_plan: list[dict], exclude: list[str], problem_type: str) -> TrainingData:
    df = load_frame(state)
    notes: list[str] = []
    target = state.target_column if problem_type != "clustering" else None
    cleaning = _approved_actions(state.approved, "cleaning_plan")

    keep = feature_columns(state, df) + ([target] if target else [])
    df = df[keep]

    # --- row-level steps (learn nothing, so they are safe before the split) ---
    if any(a["action"] == "drop_duplicates" for a in cleaning):
        before = len(df)
        df = df.drop_duplicates()
        if before - len(df):
            notes.append(f"{before - len(df)} duplicate rows removed before the split")
    drop_cols = [a["column"] for a in cleaning if a["action"] == "drop_missing_rows" and a.get("column") in df]
    if drop_cols:
        df = df.dropna(subset=drop_cols)
    if target:
        missing = int(df[target].isna().sum())
        if missing:
            df = df[df[target].notna()]
            notes.append(f"{missing} rows without a target value left out")

    df, added = feature_ops.apply(df, feature_plan)

    # --- which columns are features, and how ---
    encodings = {a["column"]: a["method"] for a in _approved_actions(state.approved, "encoding_plan")}
    excluded = {c: "excluded by you at the training approval" for c in exclude if c in df.columns}
    numeric, categorical = [], {}
    for column in df.columns:
        if column == target or column in excluded:
            continue
        series = df[column]
        if pd.api.types.is_bool_dtype(series):
            df[column] = series.astype("float64")
            numeric.append(column)
        elif pd.api.types.is_numeric_dtype(series):
            numeric.append(column)
        else:
            method = encodings.get(column)
            if method == "keep":
                excluded[column] = "kept as text at the encoding approval; models need numbers"
            elif method is None:
                method = "one_hot" if series.nunique() <= ONE_HOT_DEFAULT_MAX else "frequency"
                notes.append(f"{column}: no approved encoding, default {method}")
                categorical[column] = method
            else:
                categorical[column] = method
    if not numeric and not categorical:
        raise ValueError("No usable feature columns are left for training")

    seed = seed_for(state.workflow_id)
    X = df[numeric + list(categorical)]
    classes = None
    if target is None:
        return TrainingData(problem_type, None, X, None, None, None, None, numeric, categorical, excluded, added,
                            notes, seed, feature_plan=list(feature_plan))

    y = df[target]
    stratify = None
    if problem_type == "classification":
        classes = sorted(y.unique().tolist(), key=str)
        # Models get 0..k-1 (XGBoost requires it); `classes` maps the codes back to the real labels
        y = y.map({c: i for i, c in enumerate(classes)}).astype("int64")
        counts = y.value_counts()
        if counts.min() >= 2 and len(y) * TEST_SIZE >= len(counts):
            stratify = y
        else:
            notes.append("holdout split is not stratified (a class has fewer than 2 rows)")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=seed,
                                                        stratify=stratify)
    notes.append(f"holdout test set: {len(X_test)} rows (20%), never used for tuning")
    return TrainingData(problem_type, target, X_train, y_train, X_test, y_test, classes, numeric, categorical,
                        excluded, added, notes, seed, feature_plan=list(feature_plan))
