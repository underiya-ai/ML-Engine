"""
Time-series analysis (rules, no LLM): gaps, trend, seasonality, stationarity, outliers.

Every number comes from statsmodels / numpy on the real series. Long series are analysed
on their most recent ANALYSIS_POINTS points to keep this step fast.
"""

import warnings

import numpy as np
import pandas as pd

from app.ml.timeseries.series import Frequency, outlier_mask


ANALYSIS_POINTS = 5_000
STRONG_SEASON = 0.4
MIN_CYCLES = 3  # a period needs at least 3 full cycles to count as the main season
TREND_STRENGTH = 0.5


def _strength(component: np.ndarray, resid: np.ndarray) -> float:
    total = np.nanvar(component + resid)
    if not np.isfinite(total) or total == 0:
        return 0.0
    return float(max(0.0, 1.0 - np.nanvar(resid) / total))


def seasonality(series: pd.Series, freq: Frequency) -> dict:
    """Seasonal strength (Hyndman's F_S from STL) for every candidate period that fits the data."""
    from statsmodels.tsa.seasonal import STL

    y = series.interpolate(limit_direction="both").to_numpy(dtype=float)
    found = []
    for period in freq.seasons:
        if len(y) < 2 * period + 1 or period < 2:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = STL(y, period=period, robust=True).fit()
        found.append({"period": period, "strength": round(_strength(fit.seasonal, fit.resid), 3),
                      "trend_strength": round(_strength(fit.trend, fit.resid), 3)})
    # The shortest strong period wins: with only a few cycles of a long period (e.g. 365 days in two
    # years) STL fits the noise too and always looks "strong". Longer periods are reported as well.
    strong = [f for f in found if f["strength"] >= STRONG_SEASON and len(y) >= MIN_CYCLES * f["period"]]
    best = strong[0] if strong else None
    return {"candidates": found, "period": best["period"] if best else None,
            "strength": best["strength"] if best else (max((f["strength"] for f in found), default=0.0)),
            "also": [f["period"] for f in strong[1:]]}


def trend(series: pd.Series, seasonal: dict) -> dict:
    y = series.interpolate(limit_direction="both").to_numpy(dtype=float)
    x = np.arange(len(y), dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    r2 = 1 - np.sum((y - fitted) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12)
    chosen = [c["trend_strength"] for c in seasonal["candidates"] if c["period"] == seasonal["period"]]
    strength = chosen[0] if chosen else float(max(0.0, r2))  # STL of the main season, else a straight line
    change = slope * (len(y) - 1)
    direction = "flat"
    if strength >= TREND_STRENGTH and abs(change) > 0.1 * (np.nanstd(y) or 1):
        direction = "up" if slope > 0 else "down"
    return {"direction": direction, "strength": round(float(strength), 3), "slope_per_step": float(slope),
            "linear_r2": round(float(r2), 3)}


def stationarity(series: pd.Series) -> dict:
    from statsmodels.tsa.stattools import adfuller, kpss

    y = series.dropna().to_numpy(dtype=float)
    if len(y) < 20 or np.nanstd(y) == 0:
        return {"stationary": None, "reason": "too short or constant"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_p = float(adfuller(y, autolag="AIC")[1])
        kpss_p = float(kpss(y, regression="c", nlags="auto")[1])
    adf_ok, kpss_ok = adf_p < 0.05, kpss_p > 0.05
    verdict = adf_ok and kpss_ok
    if adf_ok != kpss_ok:
        reason = "the two tests disagree (often a trend or a level shift)"
    else:
        reason = "both tests agree"
    return {"stationary": verdict, "adf_p": round(adf_p, 4), "kpss_p": round(kpss_p, 4), "reason": reason,
            "differencing_suggested": not verdict}


def analyse(raw: pd.Series, regular: pd.Series, freq: Frequency) -> dict:
    """raw = one value per timestamp as loaded; regular = on the grid with NaN for missing timestamps."""
    recent = regular.iloc[-ANALYSIS_POINTS:]
    seasonal = seasonality(recent, freq)
    window = seasonal["period"] or (freq.seasons[0] if freq.seasons else 7)
    outliers = outlier_mask(recent.interpolate(limit_direction="both"), min(window, 51))
    missing_timestamps = int(len(regular) - regular.index.isin(raw.index).sum())
    missing_values = int(regular.isna().sum())
    return {
        "frequency": freq.name,
        "freq_alias": freq.alias,
        "points": int(len(regular)),
        "start": regular.index[0].isoformat(),
        "end": regular.index[-1].isoformat(),
        "missing_timestamps": missing_timestamps,
        "missing_values": missing_values,
        "missing_share": round(missing_values / max(len(regular), 1), 4),
        "analysed_points": int(len(recent)),
        "trend": trend(recent, seasonal),
        "seasonality": seasonal,
        "stationarity": stationarity(recent),
        "outliers": {"count": int(outliers.sum()), "share": round(float(outliers.mean()), 4),
                     "examples": [ts.isoformat() for ts in recent.index[outliers.to_numpy()][:5]]},
        "stats": {k: (None if not np.isfinite(v) else round(float(v), 6)) for k, v in {
            "min": np.nanmin(recent), "max": np.nanmax(recent), "mean": np.nanmean(recent),
            "std": np.nanstd(recent)}.items()},
        "negatives": bool((recent.dropna() < 0).any()),
        "zeros_share": round(float((recent.dropna() == 0).mean()), 4),
    }
