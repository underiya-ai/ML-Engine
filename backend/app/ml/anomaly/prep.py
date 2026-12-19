"""
Preparation inside the model: every step is fitted on the rows the detector learns from and
replayed on new rows (the saved bundle), so scoring and training can never drift apart.

    numeric       impute (median / mean) -> optional log1p -> scale (robust / standard)
    categorical   impute "missing" -> one-hot (few levels) or frequency (many levels)
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler


NUMERIC_MISSING = ("median", "mean")
CATEGORICAL_ENCODINGS = ("auto", "onehot", "frequency")
SCALERS = ("robust", "standard")
ONEHOT_MAX_LEVELS = 20


@dataclass
class PrepPlan:
    numeric_missing: str = "median"
    categorical_encoding: str = "auto"
    scaling: str = "robust"
    log_columns: list[str] = field(default_factory=list)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Each category -> its share in the fitted rows (unseen -> 0). Rare values get small numbers."""

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.shares_ = [frame[c].astype(str).value_counts(normalize=True).to_dict() for c in frame.columns]
        return self

    def transform(self, X):
        frame = pd.DataFrame(X)
        return np.column_stack([frame[c].astype(str).map(shares).fillna(0.0).to_numpy(dtype=float)
                                for c, shares in zip(frame.columns, self.shares_)])


def _log1p(X):
    return np.log1p(np.clip(np.asarray(X, dtype=float), 0, None))


def coerce(frame: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    """Numbers (booleans too) as float, categories as strings; missing stays missing."""
    out = pd.DataFrame(index=frame.index)
    for name in numeric:
        column = frame[name]
        if pd.api.types.is_bool_dtype(column):
            column = column.astype(float)
        out[name] = pd.to_numeric(column, errors="coerce").astype("float64")
    for name in categorical:
        out[name] = frame[name].map(lambda v: v if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
    return out


def build(plan: PrepPlan, numeric: list[str], categorical: list[str], levels: dict[str, int]) -> ColumnTransformer:
    scaler = RobustScaler if plan.scaling == "robust" else StandardScaler
    parts = []
    logged = [c for c in numeric if c in plan.log_columns]
    plain = [c for c in numeric if c not in plan.log_columns]
    if plain:
        parts.append(("num", Pipeline([("impute", SimpleImputer(strategy=plan.numeric_missing)),
                                       ("scale", scaler())]), plain))
    if logged:
        parts.append(("log", Pipeline([("impute", SimpleImputer(strategy=plan.numeric_missing)),
                                       ("log", FunctionTransformer(_log1p)), ("scale", scaler())]), logged))
    onehot, frequency = [], []
    for name in categorical:
        if plan.categorical_encoding == "onehot" or (plan.categorical_encoding == "auto"
                                                    and levels.get(name, 0) <= ONEHOT_MAX_LEVELS):
            onehot.append(name)
        else:
            frequency.append(name)
    fill = ("impute", SimpleImputer(strategy="constant", fill_value="missing"))
    if onehot:
        parts.append(("onehot", Pipeline([fill, ("encode", OneHotEncoder(
            handle_unknown="ignore", max_categories=ONEHOT_MAX_LEVELS, sparse_output=False))]), onehot))
    if frequency:
        parts.append(("frequency", Pipeline([fill, ("encode", FrequencyEncoder()), ("scale", scaler())]), frequency))
    if not parts:
        raise ValueError("No usable feature columns")
    return ColumnTransformer(parts, remainder="drop", sparse_threshold=0.0)


def encoded_width(numeric: list[str], categorical: list[str], levels: dict[str, int], encoding: str) -> int:
    """How many columns the detector will see (some detectors only work with few)."""
    width = len(numeric)
    for name in categorical:
        n = levels.get(name, 0)
        onehot = encoding == "onehot" or (encoding == "auto" and n <= ONEHOT_MAX_LEVELS)
        width += min(n, ONEHOT_MAX_LEVELS) + 1 if onehot else 1
    return width
