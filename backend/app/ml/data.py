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
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

from app.ml import features as feature_ops
from app.ml.transformers import BinaryEncoder, FrequencyEncoder, IQRClipper, SignedLog1p
from app.services.tabular_io import read_table


TEST_SIZE = 0.2
ONE_HOT_DEFAULT_MAX = 10
SCALERS = {"standard": StandardScaler, "robust": RobustScaler, "minmax": MinMaxScaler, "maxabs": MaxAbsScaler}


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


def build_preprocessor(data: TrainingData, approved: dict) -> ColumnTransformer:
    """One small pipeline per column, from the approved plans. Unfitted: fit on train folds only."""
    cleaning = _approved_actions(approved, "cleaning_plan")
    fills = {a["column"]: a for a in cleaning if a["action"] == "fill_missing"}
    outliers = {a["column"]: a["action"] for a in cleaning if a["action"] in ("handle_outliers", "transform_skewness")}
    scalers = {a["column"]: a["method"] for a in _approved_actions(approved, "scaling_plan")}

    transformers, plans = [], {}
    for column in data.numeric:
        steps, plan = [], {}
        fill = fills.get(column)
        if fill:
            strategy = {"mode": "most_frequent"}.get(fill.get("method"), fill.get("method") or "median")
            imputer = (SimpleImputer(strategy="constant", fill_value=float(fill["value"]))
                       if strategy == "constant" else SimpleImputer(strategy=strategy))
            plan["fill"] = fill.get("method")
        else:  # safety net: models cannot take NaN (new data may have gaps the plan did not foresee)
            imputer = SimpleImputer(strategy="median")
            plan["fill"] = "median (safety net)"
        steps.append(("impute", imputer))
        if outliers.get(column) == "handle_outliers":
            steps.append(("clip", IQRClipper()))
            plan["outliers"] = "clip to IQR fences"
        elif outliers.get(column) == "transform_skewness":
            steps.append(("log1p", SignedLog1p()))
            plan["outliers"] = "log1p"
        method = scalers.get(column, "standard" if column in data.new_features else "keep")
        if method in SCALERS:
            steps.append(("scale", SCALERS[method]()))
        plan["scale"] = method
        transformers.append((column, Pipeline(steps), [column]))
        plans[column] = plan

    for column, method in data.categorical.items():
        fill = fills.get(column)
        if fill and fill.get("method") == "constant":
            imputer = SimpleImputer(strategy="constant", fill_value=str(fill["value"]))
        elif fill:
            imputer = SimpleImputer(strategy="most_frequent")
        else:
            imputer = SimpleImputer(strategy="constant", fill_value="__missing__")
        encoder = {
            "one_hot": lambda: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            "ordinal": lambda: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            "label": lambda: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            "frequency": FrequencyEncoder,
            "binary": BinaryEncoder,
        }[method]()
        transformers.append((column, Pipeline([("impute", imputer), ("encode", encoder)]), [column]))
        plans[column] = {"fill": (fill or {}).get("method") or "constant '__missing__'", "encode": method}

    data.column_plans = plans
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
