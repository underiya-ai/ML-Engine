"""
Data Quality report: deterministic rules, no LLM.

Every rule produces "findings":
  {rule, severity, column, affected_rows, affected_pct, message, recommendation, examples, examples_kind}

Score = 100 - 15 x critical - 5 x warning (info is free), minimum 0.
The formula is written into the report itself, so the score is never a "magic number".
"""

import numpy as np
import pandas as pd

from app.core.json_utils import to_jsonable
from app.services.analysis.stats import detect_kind, iqr_bounds


ANALYZER_VERSION = 1

PENALTY = {"critical": 15, "warning": 5, "info": 0}
SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}
SCORE_FORMULA = "100 - 15 x critical - 5 x warning (info findings do not reduce the score), minimum 0"

MAX_EXAMPLES = 5
SAMPLE_ROWS = 100_000          # expensive checks such as type detection run on a sample
EXTREME_IQR_K = 3.0            # 1.5 normal "outlier", 3.0 "extreme"
NEAR_CONSTANT_SHARE = 0.99
HIGH_CARDINALITY_MIN = 50
HIGH_CARDINALITY_RATIO = 0.5
STRONG_SKEW = 2.0
LEAKAGE_CORRELATION = 0.95
LEAKAGE_MIN_ROWS = 30         # on a handful of rows a "perfect" mapping is often coincidence
IMBALANCE_MINORITY_PCT = 10.0
CLASSIFICATION_MAX_CLASSES = 15

RULES = [
    "missing_values", "duplicate_rows", "constant_column", "near_constant_column", "identifier_column",
    "high_cardinality", "mixed_types", "category_variants", "extreme_outliers", "strong_skew",
    "datetime_parse_failures", "target_missing", "class_imbalance", "target_leakage",
]


class _Report:
    def __init__(self, rows: int):
        self.rows = rows
        self.findings: list[dict] = []

    def add(self, rule, severity, message, recommendation, *, column=None, affected_rows=0,
            examples=None, examples_kind="value"):
        self.findings.append({
            "rule": rule,
            "severity": severity,
            "column": column,
            "affected_rows": int(affected_rows),
            "affected_pct": round(affected_rows / self.rows * 100, 2) if self.rows else 0.0,
            "message": message,
            "recommendation": recommendation,
            "examples": list(examples or [])[:MAX_EXAMPLES],
            "examples_kind": examples_kind,
        })


def _row_numbers(mask: pd.Series) -> list[int]:
    """0-based positions of the first matching rows (not index labels, which can be anything)."""
    return np.flatnonzero(mask.to_numpy())[:MAX_EXAMPLES].tolist()


def _is_classification(series: pd.Series, kind: str) -> bool:
    return kind in ("categorical", "boolean") or series.nunique(dropna=True) <= CLASSIFICATION_MAX_CLASSES


# ---------------------------------------------------------------------------
# Column rules
# ---------------------------------------------------------------------------

def _missing(r: _Report, name: str, s: pd.Series, kind: str) -> None:
    mask = s.isna()
    missing = int(mask.sum())
    if not missing:
        return
    pct = missing / r.rows * 100
    severity = "critical" if pct > 50 else "warning" if pct > 5 else "info"

    if pct > 50:
        rec = "Most values are missing: consider dropping the column, or keep a missing-indicator if missingness itself is informative."
    elif kind == "numeric":
        skew = pd.to_numeric(s, errors="coerce").skew()
        rec = ("Impute with the median (the column is skewed)." if pd.notna(skew) and abs(skew) > 1
               else "Impute with the mean or median.") + " Optionally add a missing-indicator column."
    else:
        rec = "Impute with the most frequent value or an explicit 'Unknown' category."

    r.add("missing_values", severity, f"'{name}' has {missing} missing values ({pct:.1f}%).", rec,
          column=name, affected_rows=missing, examples=_row_numbers(mask), examples_kind="row_index")


def _constant(r: _Report, name: str, s: pd.Series, kind: str) -> None:
    if kind == "constant":
        r.add("constant_column", "warning", f"'{name}' has only one distinct value.",
              "Drop it: a constant column carries no information for a model.",
              column=name, affected_rows=r.rows, examples=s.dropna().astype(str).unique()[:1].tolist())
        return

    counts = s.value_counts(dropna=True)
    non_null = int(counts.sum())
    if non_null and len(counts) > 1 and counts.iloc[0] / non_null >= NEAR_CONSTANT_SHARE:
        share = counts.iloc[0] / non_null * 100
        r.add("near_constant_column", "warning",
              f"'{name}' is {share:.1f}% the same value ('{counts.index[0]}').",
              "Usually safe to drop; keep it only if the rare values are known to matter.",
              column=name, affected_rows=non_null - int(counts.iloc[0]),
              examples=[str(v) for v in counts.index[1:MAX_EXAMPLES + 1]])


def _identifier(r: _Report, name: str, s: pd.Series, kind: str) -> None:
    if kind == "identifier":
        r.add("identifier_column", "info", f"'{name}' looks like an ID (almost every value is unique).",
              "Exclude it from model features; keep it only to join or trace records.",
              column=name, examples=s.dropna().astype(str).head(MAX_EXAMPLES).tolist())


def _high_cardinality(r: _Report, name: str, s: pd.Series, kind: str) -> None:
    if kind != "categorical":
        return
    unique = s.nunique(dropna=True)
    if unique > HIGH_CARDINALITY_MIN and unique / max(s.notna().sum(), 1) > HIGH_CARDINALITY_RATIO:
        r.add("high_cardinality", "warning", f"'{name}' has {unique} distinct categories.",
              "One-hot encoding would create too many columns: group rare categories, or use target/frequency encoding.",
              column=name, affected_rows=int(s.notna().sum()),
              examples=s.dropna().astype(str).value_counts().index[:MAX_EXAMPLES].tolist())


def _mixed_types(r: _Report, name: str, s: pd.Series) -> None:
    """A text column that is mostly numbers plus some text ('N/A', 'twelve'): wrong type."""
    if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
        return
    non_null = s.dropna()
    if non_null.empty:
        return
    numeric = pd.to_numeric(non_null.astype(str).str.strip(), errors="coerce")
    share = numeric.notna().mean()
    if 0.5 <= share < 1.0:
        bad = non_null[numeric.isna()]
        r.add("mixed_types", "warning",
              f"'{name}' is {share * 100:.1f}% numbers but {len(bad)} values are text.",
              "Convert the text values (like 'N/A' or '?') to missing, then treat the column as numeric.",
              column=name, affected_rows=len(bad),
              examples=bad.astype(str).value_counts().index[:MAX_EXAMPLES].tolist())


def _category_variants(r: _Report, name: str, s: pd.Series, kind: str) -> None:
    """'Male', 'male ', 'MALE' -> different spellings of one category."""
    if kind not in ("categorical", "boolean") or not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
        return
    counts = s.dropna().astype(str).value_counts()
    normalized = counts.index.str.strip().str.casefold()
    groups = pd.Series(counts.values, index=counts.index).groupby(normalized)

    variants, affected = [], 0
    for _, group in groups:
        if len(group) > 1:
            variants.append(" | ".join(repr(v) for v in group.index[:4]))
            affected += int(group.sum() - group.max())  # everything except the most common spelling

    if variants:
        r.add("category_variants", "warning",
              f"'{name}' has {len(variants)} categories written in more than one way.",
              "Standardise spelling (trim spaces, consistent case) before encoding.",
              column=name, affected_rows=affected, examples=variants)


def _numeric_rules(r: _Report, name: str, s: pd.Series) -> None:
    values = pd.to_numeric(s, errors="coerce").dropna()
    if len(values) < 10:
        return

    lower, upper, count = iqr_bounds(values, k=EXTREME_IQR_K)
    if count:
        pct = count / r.rows * 100
        mask = pd.to_numeric(s, errors="coerce").pipe(lambda v: (v < lower) | (v > upper))
        r.add("extreme_outliers", "warning" if pct > 5 else "info",
              f"'{name}' has {count} extreme values outside [{lower:.4g}, {upper:.4g}] (3 x IQR).",
              "Check if they are data-entry errors. If real, cap (winsorize) or use a robust scaler instead of removing rows.",
              column=name, affected_rows=count, examples=_row_numbers(mask), examples_kind="row_index")

    skew = values.skew()
    if pd.notna(skew) and abs(skew) > STRONG_SKEW:
        rec = ("Apply a log1p transform (all values are non-negative)." if values.min() >= 0
               else "Apply a Yeo-Johnson power transform (negative values present).")
        r.add("strong_skew", "info", f"'{name}' is strongly skewed (skewness {skew:.2f}).",
              rec + " Tree-based models are usually not affected.", column=name)


def _datetime_failures(r: _Report, name: str, s: pd.Series, kind: str) -> None:
    if kind != "datetime" or pd.api.types.is_datetime64_any_dtype(s):
        return
    non_null = s.dropna()
    parsed = pd.to_datetime(non_null.astype(str), errors="coerce", format="mixed")
    failed = non_null[parsed.isna()]
    if len(failed):
        r.add("datetime_parse_failures", "warning",
              f"'{name}' looks like a date, but {len(failed)} values could not be read as dates.",
              "Fix or blank these values, then parse the column with one explicit date format.",
              column=name, affected_rows=len(failed),
              examples=failed.astype(str).value_counts().index[:MAX_EXAMPLES].tolist())


# ---------------------------------------------------------------------------
# Target rules
# ---------------------------------------------------------------------------

def _target_rules(r: _Report, df: pd.DataFrame, target: str, kinds: dict[str, str]) -> None:
    y = df[target]
    target_kind = kinds[target]

    missing = y.isna()
    if missing.any():
        r.add("target_missing", "critical",
              f"Target '{target}' is missing in {int(missing.sum())} rows.",
              "Rows without a target cannot be used for training: drop them (never impute the target).",
              column=target, affected_rows=int(missing.sum()),
              examples=_row_numbers(missing), examples_kind="row_index")

    labelled = df[y.notna()]
    y = labelled[target]
    if y.empty:
        return
    classification = _is_classification(y, target_kind)

    if classification:
        counts = y.astype(str).value_counts()
        minority_pct = counts.iloc[-1] / counts.sum() * 100
        if len(counts) > 1 and minority_pct < IMBALANCE_MINORITY_PCT:
            r.add("class_imbalance", "warning",
                  f"Target '{target}' is imbalanced: smallest class '{counts.index[-1]}' is {minority_pct:.1f}% of rows.",
                  "Use stratified splits and metrics like F1 / PR-AUC; consider class weights or resampling on the training split only.",
                  column=target, affected_rows=int(counts.iloc[-1]),
                  examples=[f"{k}: {v}" for k, v in counts.items()][:MAX_EXAMPLES])

    # Leakage: a feature that (almost) perfectly reveals the target lets the model "cheat"
    if len(labelled) < LEAKAGE_MIN_ROWS:
        return
    y_numeric = (y.astype("category").cat.codes if classification and not pd.api.types.is_numeric_dtype(y)
                 else pd.to_numeric(y, errors="coerce"))

    for name in df.columns:
        if name == target or kinds[name] in ("identifier", "constant", "text"):
            continue
        x = labelled[name]

        if kinds[name] == "numeric":
            corr = pd.to_numeric(x, errors="coerce").corr(y_numeric)
            if pd.notna(corr) and abs(corr) >= LEAKAGE_CORRELATION:
                r.add("target_leakage", "critical",
                      f"'{name}' has correlation {corr:.3f} with target '{target}': it may leak the answer.",
                      "Check if this value is only known after the outcome. If so, drop it before training.",
                      column=name, affected_rows=len(labelled))
        elif classification and kinds[name] in ("categorical", "boolean"):
            pairs = pd.DataFrame({"x": x.astype(str), "y": y.astype(str)})[x.notna()]
            if pairs.empty or pairs["x"].nunique() < 2:
                continue
            if (pairs.groupby("x")["y"].nunique() == 1).all() and pairs["y"].nunique() > 1:
                r.add("target_leakage", "critical",
                      f"Every value of '{name}' maps to exactly one value of target '{target}': it may leak the answer.",
                      "Check if this column is derived from the target. If so, drop it before training.",
                      column=name, affected_rows=len(pairs))


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

def run_quality(df: pd.DataFrame, target: str | None = None) -> dict:
    if target and target not in df.columns:
        raise ValueError(f"Target column '{target}' not found")

    rows = len(df)
    r = _Report(rows)
    sample = df.sample(SAMPLE_ROWS, random_state=42) if rows > SAMPLE_ROWS else df
    kinds = {name: detect_kind(sample[name], len(sample)) for name in df.columns}

    duplicates = df.duplicated()
    if duplicates.any():
        count = int(duplicates.sum())
        r.add("duplicate_rows", "warning", f"{count} rows are exact duplicates of an earlier row.",
              "Drop duplicates unless repeated records are genuine (for example, repeated purchases).",
              affected_rows=count, examples=_row_numbers(duplicates), examples_kind="row_index")

    for name in df.columns:
        s, kind = df[name], kinds[name]
        _missing(r, name, s, kind)
        _constant(r, name, s, kind)
        _identifier(r, name, s, kind)
        _high_cardinality(r, name, s, kind)
        _mixed_types(r, name, s)
        _category_variants(r, name, s, kind)
        _datetime_failures(r, name, s, kind)
        if kind == "numeric":
            _numeric_rules(r, name, s)

    if target:
        _target_rules(r, df, target, kinds)

    r.findings.sort(key=lambda f: (SEVERITY_ORDER[f["severity"]], -f["affected_rows"]))
    summary = {sev: sum(f["severity"] == sev for f in r.findings) for sev in PENALTY}
    score = max(0, 100 - sum(PENALTY[f["severity"]] for f in r.findings))

    return to_jsonable({
        "score": score,
        "score_formula": SCORE_FORMULA,
        "summary": summary,
        "rows": rows,
        "columns": int(df.shape[1]),
        "target": target,
        "column_kinds": kinds,
        "rules_checked": RULES if target else [x for x in RULES if x not in ("target_missing", "class_imbalance", "target_leakage")],
        "findings": r.findings,
    })
