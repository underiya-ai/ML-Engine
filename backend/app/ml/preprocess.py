"""
The per-column preprocessing pipeline of a tabular model, built from the approved plans.

Only sklearn and app.ml.transformers: the local runner (Phase 10) ships this file and builds the
same, unfitted ColumnTransformer on the user's computer. It is fitted on train folds only.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

from app.ml.transformers import BinaryEncoder, FrequencyEncoder, IQRClipper, SignedLog1p

SCALERS = {"standard": StandardScaler, "robust": RobustScaler, "minmax": MinMaxScaler, "maxabs": MaxAbsScaler}


def _approved_actions(approved: dict, kind: str) -> list[dict]:
    return (approved.get(kind) or {}).get("actions") or []


def build_preprocessor(data, approved: dict) -> ColumnTransformer:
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
