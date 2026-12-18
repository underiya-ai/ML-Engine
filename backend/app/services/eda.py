"""
Automatic EDA (Exploratory Data Analysis) service.

- Koi LLM call nahi -> fast aur free.
- Pipeline se bilkul alag: user sirf EDA / data insights dekhna chahe to yahi chalega.
- Output pure JSON hai jise React frontend charts me dikhata hai.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from app.core.json_utils import to_jsonable


MAX_ROWS_FOR_CHARTS = 100_000   # isse bade dataset me charts ke liye sample lete hain
HISTOGRAM_BINS = 20
TOP_CATEGORIES = 10
MAX_CORRELATION_COLUMNS = 25


# ---------------------------------------------------------------------------
# Column type detection
# ---------------------------------------------------------------------------

def _looks_like_datetime(series: pd.Series) -> bool:

    sample = series.dropna().astype(str).head(200)

    if sample.empty:
        return False

    # Sirf numbers wale strings ko date mat samjho
    if sample.str.fullmatch(r"-?\d+(\.\d+)?").mean() > 0.8:
        return False

    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return parsed.notna().mean() >= 0.9


ID_NAME_PATTERN = re.compile(r"(^id$|[ _]id$|^id[ _]|uuid|hash|guid)", re.IGNORECASE)


def detect_kind(series: pd.Series, rows: int) -> str:
    """numeric | categorical | datetime | boolean | text | identifier | constant"""

    non_null = series.dropna()
    unique = non_null.nunique()
    unique_ratio = unique / max(len(non_null), 1)

    # Naam se ID pehchano (Order ID, user_id, Transaction Hash...)
    if ID_NAME_PATTERN.search(str(series.name)) and unique_ratio > 0.5:
        return "identifier"

    if unique <= 1:
        return "constant"

    if pd.api.types.is_bool_dtype(series) or unique == 2:
        return "boolean"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    if pd.api.types.is_numeric_dtype(series):
        # Integer column jisme har value unique ho -> ID jaisa
        if pd.api.types.is_integer_dtype(series) and unique == rows and rows > 50:
            return "identifier"
        return "numeric"

    if _looks_like_datetime(series):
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
# Per-column analysis
# ---------------------------------------------------------------------------

def _numeric_analysis(series: pd.Series) -> dict:

    values = pd.to_numeric(series, errors="coerce").dropna()

    if values.empty:
        return {}

    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = int(((values < lower) | (values > upper)).sum()) if iqr > 0 else 0

    counts, edges = np.histogram(values, bins=HISTOGRAM_BINS)
    histogram = [
        {"start": float(edges[i]), "end": float(edges[i + 1]), "count": int(counts[i])}
        for i in range(len(counts))
    ]

    return {
        "stats": {
            "mean": values.mean(),
            "median": values.median(),
            "std": values.std(),
            "min": values.min(),
            "q1": q1,
            "q3": q3,
            "max": values.max(),
            "skewness": values.skew(),
            "kurtosis": values.kurtosis(),
            "zeros": int((values == 0).sum()),
            "negatives": int((values < 0).sum()),
        },
        "outliers": {
            "count": outliers,
            "percentage": round(outliers / len(values) * 100, 2),
            "lower_bound": lower,
            "upper_bound": upper,
        },
        "histogram": histogram,
    }


def _categorical_analysis(series: pd.Series) -> dict:

    non_null = series.dropna().astype(str)
    counts = non_null.value_counts()
    total = len(non_null)

    top = [
        {"value": value, "count": int(count), "percentage": round(count / total * 100, 2)}
        for value, count in counts.head(TOP_CATEGORIES).items()
    ]

    others = int(counts.iloc[TOP_CATEGORIES:].sum()) if len(counts) > TOP_CATEGORIES else 0

    return {
        "top_values": top,
        "other_count": others,
        "dominant_share": round(counts.iloc[0] / total * 100, 2) if total else 0,
    }


def _datetime_analysis(series: pd.Series) -> dict:

    parsed = pd.to_datetime(series, errors="coerce", format="mixed").dropna()

    if parsed.empty:
        return {}

    span_days = (parsed.max() - parsed.min()).days
    freq = "D" if span_days <= 62 else "M" if span_days <= 365 * 5 else "Y"

    timeline = parsed.dt.to_period(freq).value_counts().sort_index()

    return {
        "min": str(parsed.min()),
        "max": str(parsed.max()),
        "span_days": span_days,
        "timeline_unit": {"D": "day", "M": "month", "Y": "year"}[freq],
        "timeline": [
            {"period": str(period), "count": int(count)}
            for period, count in timeline.items()
        ],
    }


def _analyze_column(name: str, series: pd.Series, rows: int) -> dict:

    kind = detect_kind(series, rows)
    missing = int(series.isna().sum())
    unique = int(series.nunique(dropna=True))

    info = {
        "name": name,
        "kind": kind,
        "dtype": str(series.dtype),
        "missing": missing,
        "missing_percentage": round(missing / rows * 100, 2) if rows else 0,
        "unique": unique,
        "unique_percentage": round(unique / rows * 100, 2) if rows else 0,
        "sample_values": series.dropna().astype(str).head(5).tolist(),
    }

    if kind == "numeric":
        info.update(_numeric_analysis(series))
    elif kind in ("categorical", "boolean", "constant"):
        info.update(_categorical_analysis(series))
    elif kind == "datetime":
        info.update(_datetime_analysis(series))

    return info


# ---------------------------------------------------------------------------
# Correlation + target analysis
# ---------------------------------------------------------------------------

def _correlation(df: pd.DataFrame, numeric_columns: list[str]) -> dict:

    if len(numeric_columns) < 2:
        return {"columns": [], "matrix": [], "top_pairs": []}

    # Bahut columns ho to sabse zyada variance wale le lo (heatmap readable rahe)
    columns = numeric_columns
    if len(columns) > MAX_CORRELATION_COLUMNS:
        columns = (
            df[columns].std().sort_values(ascending=False)
            .head(MAX_CORRELATION_COLUMNS).index.tolist()
        )

    corr = df[columns].corr(method="pearson")

    pairs = []
    for i, a in enumerate(columns):
        for b in columns[i + 1:]:
            value = corr.loc[a, b]
            if pd.notna(value):
                pairs.append({"feature_1": a, "feature_2": b, "correlation": round(float(value), 4)})

    pairs.sort(key=lambda p: abs(p["correlation"]), reverse=True)

    return {
        "columns": columns,
        "matrix": corr.round(4).values.tolist(),
        "top_pairs": pairs[:15],
    }


def _target_analysis(df: pd.DataFrame, target: str, columns: list[dict]) -> dict:

    series = df[target]
    kinds = {c["name"]: c["kind"] for c in columns}
    kind = kinds.get(target)
    is_classification = kind in ("categorical", "boolean") or series.nunique() <= 15

    result = {
        "target": target,
        "problem_type": "classification" if is_classification else "regression",
    }

    if is_classification:
        counts = series.astype(str).value_counts()
        total = counts.sum()
        result["class_balance"] = [
            {"value": v, "count": int(c), "percentage": round(c / total * 100, 2)}
            for v, c in counts.head(20).items()
        ]
        result["imbalance_ratio"] = round(counts.iloc[0] / max(counts.iloc[-1], 1), 2)

    # Numeric features ka target se relation
    numeric_features = [c for c, k in kinds.items() if k == "numeric" and c != target]
    target_numeric = (
        series.astype("category").cat.codes.where(series.notna())
        if is_classification and not pd.api.types.is_numeric_dtype(series)
        else pd.to_numeric(series, errors="coerce")
    )

    relations = []
    for column in numeric_features:
        value = df[column].corr(target_numeric)
        if pd.notna(value):
            relations.append({"feature": column, "correlation": round(float(value), 4)})

    relations.sort(key=lambda r: abs(r["correlation"]), reverse=True)
    result["feature_relations"] = relations[:20]

    return result


# ---------------------------------------------------------------------------
# Rule-based insights (bina LLM)
# ---------------------------------------------------------------------------

def _insights(overview: dict, columns: list[dict], correlation: dict, target: dict | None) -> list[dict]:

    insights = []

    def add(level, title, detail):
        insights.append({"level": level, "title": title, "detail": detail})

    if overview["duplicate_rows"] > 0:
        add("warning", "Duplicate rows",
            f"{overview['duplicate_rows']} duplicate rows ({overview['duplicate_percentage']}%).")

    for c in columns:
        name = c["name"]

        if c["missing_percentage"] > 50:
            add("critical", f"{name}: mostly missing",
                f"{c['missing_percentage']}% values missing; consider dropping this column.")
        elif c["missing_percentage"] > 5:
            add("warning", f"{name}: missing values",
                f"{c['missing_percentage']}% values missing; needs imputation.")

        if c["kind"] == "constant":
            add("warning", f"{name}: constant column", "Only one unique value; it adds no information.")

        if c["kind"] == "identifier":
            add("info", f"{name}: looks like an ID",
                "Every value is unique; usually excluded from model features.")

        if c["kind"] == "numeric" and c.get("stats"):
            skew = c["stats"].get("skewness")
            if skew is not None and abs(skew) > 1:
                add("info", f"{name}: highly skewed",
                    f"Skewness {skew:.2f}; a log/power transform may help.")
            if c["outliers"]["percentage"] > 5:
                add("warning", f"{name}: many outliers",
                    f"{c['outliers']['percentage']}% values outside the IQR range.")

        if c["kind"] == "categorical":
            if c["unique"] > 50:
                add("info", f"{name}: high cardinality",
                    f"{c['unique']} categories; prefer frequency/target encoding over one-hot.")
            if c.get("dominant_share", 0) > 95:
                add("info", f"{name}: one dominant category",
                    f"Top category covers {c['dominant_share']}% of rows.")

    for pair in correlation["top_pairs"]:
        if abs(pair["correlation"]) >= 0.9:
            add("warning", "Highly correlated features",
                f"{pair['feature_1']} and {pair['feature_2']} (r = {pair['correlation']}); "
                "possible multicollinearity.")

    if target and target.get("imbalance_ratio", 1) > 3:
        add("warning", "Imbalanced target",
            f"Largest class is {target['imbalance_ratio']}x the smallest; "
            "use stratified splits or resampling.")

    order = {"critical": 0, "warning": 1, "info": 2}
    insights.sort(key=lambda i: order[i["level"]])

    return insights


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

def run_eda(file_path: str, target: str | None = None) -> dict:

    file_path = Path(file_path)
    df = pd.read_csv(file_path)

    rows, cols = df.shape
    sampled = rows > MAX_ROWS_FOR_CHARTS
    analysis_df = df.sample(MAX_ROWS_FOR_CHARTS, random_state=42) if sampled else df

    duplicate_rows = int(df.duplicated().sum())
    missing_cells = int(df.isna().sum().sum())

    columns = [_analyze_column(name, analysis_df[name], len(analysis_df)) for name in df.columns]

    # Missing/unique counts full data pe (sample pe nahi)
    for c in columns:
        c["missing"] = int(df[c["name"]].isna().sum())
        c["missing_percentage"] = round(c["missing"] / rows * 100, 2) if rows else 0

    kind_counts = pd.Series([c["kind"] for c in columns]).value_counts().to_dict()

    overview = {
        "dataset_name": file_path.name,
        "rows": rows,
        "columns": cols,
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024 ** 2, 2),
        "duplicate_rows": duplicate_rows,
        "duplicate_percentage": round(duplicate_rows / rows * 100, 2) if rows else 0,
        "missing_cells": missing_cells,
        "missing_percentage": round(missing_cells / (rows * cols) * 100, 2) if rows and cols else 0,
        "complete_rows": int(df.dropna().shape[0]),
        "kind_counts": kind_counts,
        "sampled_for_charts": sampled,
        "sample_size": len(analysis_df),
    }

    numeric_columns = [c["name"] for c in columns if c["kind"] == "numeric"]
    correlation = _correlation(analysis_df, numeric_columns)

    target_info = None
    if target:
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found")
        target_info = _target_analysis(analysis_df, target, columns)

    missing = sorted(
        [
            {"column": c["name"], "missing": c["missing"], "percentage": c["missing_percentage"]}
            for c in columns if c["missing"] > 0
        ],
        key=lambda m: m["percentage"],
        reverse=True,
    )

    return to_jsonable({
        "overview": overview,
        "columns": columns,
        "missing": missing,
        "correlation": correlation,
        "target": target_info,
        "insights": _insights(overview, columns, correlation, target_info),
    })
