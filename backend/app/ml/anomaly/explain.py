"""
"Why is this row unusual?" with rules, not an LLM: how far each value is from what is typical
in the fitted rows (robust z for numbers, rarity for categories, missing where values rarely are).
"""

import math

import numpy as np
import pandas as pd


MIN_STRENGTH = 3.0
TOP_REASONS = 3
MAX_LEVELS_KEPT = 500
RARE_SHARE = 0.01


def baseline(X: pd.DataFrame, numeric: list[str], categorical: list[str]) -> dict:
    """What is typical, from the rows the detector learned (saved in the bundle)."""
    out = {"numeric": {}, "categorical": {}, "missing": {}}
    for name in numeric:
        values = X[name].dropna().to_numpy(dtype=float)
        if len(values) == 0:
            continue
        median = float(np.median(values))
        spread = float(np.median(np.abs(values - median)) * 1.4826)
        if spread == 0:
            q1, q3 = np.quantile(values, [0.25, 0.75])
            spread = float((q3 - q1) / 1.349) or float(np.std(values))
        out["numeric"][name] = {"median": median, "spread": spread}
    for name in categorical:
        shares = X[name].dropna().astype(str).value_counts(normalize=True)
        out["categorical"][name] = {str(k): float(v) for k, v in shares.iloc[:MAX_LEVELS_KEPT].items()}
    for name in [*numeric, *categorical]:
        out["missing"][name] = float(X[name].isna().mean())
    return out


def _fmt(value: float) -> str:
    return f"{value:,.4g}"


def reasons(row: pd.Series, base: dict) -> list[dict]:
    found = []
    for name, info in base["numeric"].items():
        value = row.get(name)
        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue
        if info["spread"] <= 0:
            continue
        z = (float(value) - info["median"]) / info["spread"]
        if abs(z) >= MIN_STRENGTH:
            found.append({"column": name, "strength": round(abs(z), 2),
                          "text": f"{name} = {_fmt(float(value))} is unusually {'high' if z > 0 else 'low'} "
                                  f"(typical {_fmt(info['median'])})"})
    for name, shares in base["categorical"].items():
        value = row.get(name)
        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue
        share = shares.get(str(value), 0.0)
        if share < RARE_SHARE:
            strength = MIN_STRENGTH + (-math.log10(share) if share > 0 else 3.0)
            seen = f"{share:.2%} of rows" if share > 0 else "never seen in training"
            found.append({"column": name, "strength": round(strength, 2),
                          "text": f"{name} = '{value}' is rare ({seen})"})
    for name, missing_share in base["missing"].items():
        value = row.get(name)
        empty = value is None or (isinstance(value, float) and math.isnan(value))
        if empty and missing_share < RARE_SHARE:
            found.append({"column": name, "strength": MIN_STRENGTH,
                          "text": f"{name} is missing (only {missing_share:.2%} of rows are)"})
    found.sort(key=lambda r: -r["strength"])
    return found[:TOP_REASONS]
