"""Data Quality rules: each rule gets a small, deliberately broken dataset."""

import numpy as np
import pandas as pd
import pytest

from app.services.quality import run_quality


def _rules(report, rule):
    return [f for f in report["findings"] if f["rule"] == rule]


def _base(n=60):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"x": rng.normal(size=n), "cat": [["a", "b", "c"][i % 3] for i in range(n)],
                         "y": [i % 2 for i in range(n)]})


def test_clean_data_has_full_score():
    report = run_quality(_base())
    assert report["score"] == 100 and report["summary"]["critical"] == report["summary"]["warning"] == 0


def test_missing_values_severity_levels():
    df = _base(100)
    df.loc[:79, "x"] = np.nan          # 80% -> critical
    df.loc[:9, "cat"] = None           # 10% -> warning
    report = run_quality(df)
    by_col = {f["column"]: f for f in _rules(report, "missing_values")}
    assert by_col["x"]["severity"] == "critical" and by_col["x"]["affected_rows"] == 80
    assert by_col["cat"]["severity"] == "warning"
    assert by_col["x"]["examples"][:3] == [0, 1, 2] and by_col["x"]["examples_kind"] == "row_index"


def test_duplicates_constant_and_near_constant():
    df = _base(300)
    df["const"] = 7
    df["almost"] = ["same"] * 299 + ["rare"]
    df = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)
    report = run_quality(df)
    assert _rules(report, "duplicate_rows")[0]["affected_rows"] == 2
    assert _rules(report, "constant_column")[0]["column"] == "const"
    assert _rules(report, "near_constant_column")[0]["column"] == "almost"


def test_mixed_types_and_category_variants():
    df = _base()
    df["age"] = [str(i % 40) for i in range(58)] + ["N/A", "unknown"]
    df["sex"] = ["Male", "male ", "MALE", "Female"] * 15
    report = run_quality(df)
    mixed = _rules(report, "mixed_types")[0]
    assert mixed["column"] == "age" and set(mixed["examples"]) == {"N/A", "unknown"}
    variants = _rules(report, "category_variants")[0]
    assert variants["column"] == "sex" and variants["affected_rows"] == 30


def test_extreme_outliers_and_skew():
    df = _base(200)
    df["income"] = np.r_[np.random.default_rng(1).exponential(1.0, 195), [500, 600, 700, 800, 900]]
    report = run_quality(df)
    assert any(f["column"] == "income" for f in _rules(report, "extreme_outliers"))
    skew = [f for f in _rules(report, "strong_skew") if f["column"] == "income"][0]
    assert "log1p" in skew["recommendation"]


def test_datetime_parse_failures():
    df = _base()
    df["when"] = [f"2024-01-{i % 28 + 1:02d}" for i in range(59)] + ["not a date"]
    report = run_quality(df)
    assert _rules(report, "datetime_parse_failures")[0]["examples"] == ["not a date"]


def test_target_rules_missing_imbalance_and_leakage():
    df = _base(100)
    df["y"] = [1] * 5 + [0] * 95                 # 5% minority -> imbalance
    df["leak_num"] = df["y"] * 10.0              # a copy of the target
    df["leak_cat"] = df["y"].map({0: "no", 1: "yes"})
    df.loc[0, "y"] = np.nan
    report = run_quality(df, target="y")

    assert _rules(report, "target_missing")[0]["severity"] == "critical"
    assert _rules(report, "class_imbalance")[0]["severity"] == "warning"
    leaked = {f["column"] for f in _rules(report, "target_leakage")}
    assert leaked == {"leak_num", "leak_cat"}
    s = report["summary"]
    assert report["score"] == max(0, 100 - 15 * s["critical"] - 5 * s["warning"])


def test_unknown_target_raises():
    with pytest.raises(ValueError):
        run_quality(_base(), target="nope")
