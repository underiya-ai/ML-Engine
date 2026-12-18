"""
Shared analysis helpers used by EDA, Data Quality (and later agents),
so decisions like "is this column an ID or a category" are the SAME everywhere.
"""

import re

import pandas as pd


# ---------------------------------------------------------------------------
# Column type detection
# ---------------------------------------------------------------------------

def looks_like_datetime(series: pd.Series) -> bool:

    sample = series.dropna().astype(str).head(200)

    if sample.empty:
        return False

    # Strings that are only numbers are not dates
    if sample.str.fullmatch(r"-?\d+(\.\d+)?").mean() > 0.8:
        return False

    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return parsed.notna().mean() >= 0.9


ID_NAME_PATTERN = re.compile(r"(^id$|[ _]id$|^id[ _]|uuid|hash|guid)", re.IGNORECASE)
# camelCase IDs such as "PassengerId" or "userID" (case-sensitive on purpose: "Paid" is not an ID)
CAMEL_ID_PATTERN = re.compile(r"[a-z]I[dD]$")


def looks_like_id_name(name: str) -> bool:
    return bool(ID_NAME_PATTERN.search(name) or CAMEL_ID_PATTERN.search(name))


def detect_kind(series: pd.Series, rows: int) -> str:
    """numeric | categorical | datetime | boolean | text | identifier | constant"""

    non_null = series.dropna()
    unique = non_null.nunique()
    unique_ratio = unique / max(len(non_null), 1)

    # Recognise IDs by name (Order ID, user_id, Transaction Hash...)
    if looks_like_id_name(str(series.name)) and unique_ratio > 0.5:
        return "identifier"

    if unique <= 1:
        return "constant"

    if pd.api.types.is_bool_dtype(series) or unique == 2:
        return "boolean"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    if pd.api.types.is_numeric_dtype(series):
        # An integer column where every value is unique -> looks like an ID
        if pd.api.types.is_integer_dtype(series) and unique == rows and rows > 50:
            return "identifier"
        return "numeric"

    if looks_like_datetime(series):
        return "datetime"

    as_text = non_null.astype(str)
    avg_length = as_text.str.len().mean()
    has_spaces = as_text.str.contains(" ").mean() > 0.5

    if unique_ratio > 0.95 and rows > 50:
        return "text" if avg_length > 30 and has_spaces else "identifier"

    if avg_length > 50 and unique_ratio > 0.5:
        return "text"

    return "categorical"


# ---------------------------------------------------------------------------
# Outliers
# ---------------------------------------------------------------------------

def iqr_bounds(values: pd.Series, k: float = 1.5) -> tuple[float, float, int]:
    """(lower, upper, outlier_count). With an IQR of 0 nothing counts as an outlier."""
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - k * iqr, q3 + k * iqr
    count = int(((values < lower) | (values > upper)).sum()) if iqr > 0 else 0
    return float(lower), float(upper), count
