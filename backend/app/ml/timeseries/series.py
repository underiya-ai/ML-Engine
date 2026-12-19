"""
One time series from a table: parse the timestamp, pick or aggregate a series, find the
frequency, put it on a regular timeline, fill gaps and smooth outliers.

Everything here is deterministic pandas. The original file is never modified.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


AGGREGATIONS = ("sum", "mean", "last")
FILL_METHODS = ("linear", "ffill", "zero")
OUTLIER_ACTIONS = ("keep", "smooth")
ROBUST_Z = 3.5


@dataclass(frozen=True)
class Frequency:
    alias: str                 # pandas offset alias used for resampling and future timestamps
    name: str                  # daily, weekly, ...
    seasons: tuple[int, ...]   # candidate seasonal periods, shortest first
    default_horizon: int
    calendar: tuple[str, ...] = field(default=())  # calendar features that make sense


_STEPS = [
    (pd.Timedelta(seconds=1), "s", "secondly", (60,), 60, ("second", "minute")),
    (pd.Timedelta(minutes=1), "min", "minutely", (60, 1440), 60, ("minute", "hour")),
    (pd.Timedelta(hours=1), "h", "hourly", (24, 168), 24, ("hour", "dayofweek")),
    (pd.Timedelta(days=1), "D", "daily", (7, 365), 14, ("dayofweek", "month")),
    (pd.Timedelta(days=7), "W", "weekly", (52,), 8, ("weekofyear",)),
    (pd.Timedelta(days=30.44), "M", "monthly", (12,), 6, ("month",)),
    (pd.Timedelta(days=91.31), "Q", "quarterly", (4,), 4, ("quarter",)),
    (pd.Timedelta(days=365.25), "Y", "yearly", (), 3, ()),
]
_WEEKDAYS = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")
_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")


def parse_timestamps(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors="coerce", format="mixed")
    if getattr(parsed.dt, "tz", None) is not None:  # one timeline: drop the zone after converting to UTC
        parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
    return parsed


def infer_frequency(index: pd.DatetimeIndex) -> Frequency:
    """Frequency from the median step between unique timestamps (gaps do not confuse it)."""
    unique = pd.DatetimeIndex(index.unique()).sort_values()
    if len(unique) < 3:
        raise ValueError("At least 3 distinct timestamps are needed to find the frequency")
    diffs = unique.to_series().diff().dropna()
    step = diffs.median()
    base = min(_STEPS, key=lambda s: abs(s[0] - step) / s[0])
    if abs(base[0] - step) / base[0] > 0.2:  # an unusual step, e.g. every 15 minutes or every 2 days
        alias = pd.tseries.frequencies.to_offset(step).freqstr
        return Frequency(alias, f"every {step}", (), 10)
    _, code, name, seasons, horizon, calendar = base
    if code == "W":
        alias = f"W-{_WEEKDAYS[unique[0].dayofweek]}"
    elif code in ("M", "Q", "Y"):
        # month ends stay month ends; anything else (1st, 15th, ...) is grouped per calendar period
        end = bool(unique.is_month_end.mean() > 0.9)
        start = not end
        alias = code + ("S" if start else "E")
        month = unique[0].month
        if code == "Q":  # anchor = the month the quarters start (S) or end (E) in, as pandas expects
            anchor = ((month - 1) % 3) + (1 if start else 10)
            alias += f"-{_MONTHS[anchor - 1]}"
        elif code == "Y":
            alias += f"-{_MONTHS[month - 1]}"
    else:
        alias = code
    return Frequency(alias, name, seasons, horizon, calendar)


def load_series(frame: pd.DataFrame, timestamp: str, target: str, series_column: str | None = None,
                series_value: str | None = None, aggregation: str = "sum") -> tuple[pd.Series, list[str]]:
    """The chosen series, sorted, one value per timestamp. Returns (series, notes)."""
    notes: list[str] = []
    for column in (timestamp, target, series_column):
        if column and column not in frame.columns:
            raise ValueError(f"Column '{column}' does not exist")
    df = frame
    if series_column:
        if series_value is None:
            raise ValueError("Choose which series to forecast")
        df = df[df[series_column].astype(str) == str(series_value)]
        if df.empty:
            raise ValueError(f"No rows where {series_column} = {series_value}")
        notes.append(f"Only rows where {series_column} = {series_value}")
    times = parse_timestamps(df[timestamp])
    values = pd.to_numeric(df[target], errors="coerce")
    bad_times = int(times.isna().sum())
    if bad_times:
        notes.append(f"{bad_times} row(s) with an unreadable timestamp were left out")
    data = pd.DataFrame({"t": times, "y": values}).dropna(subset=["t"])
    if data.empty:
        raise ValueError(f"'{timestamp}' has no readable timestamps")
    repeats = int(data["t"].duplicated().sum())
    if repeats:
        if aggregation not in AGGREGATIONS:
            raise ValueError(f"aggregation must be one of {AGGREGATIONS}")
        grouped = data.groupby("t")["y"]
        series = {"sum": lambda: grouped.sum(min_count=1), "mean": grouped.mean, "last": grouped.last}[aggregation]()
        notes.append(f"{repeats} row(s) shared a timestamp and were combined by {aggregation}")
    else:
        series = data.set_index("t")["y"]
    series = series.sort_index().astype(float)
    series.index.name, series.name = timestamp, target
    return series, notes


def regularize(series: pd.Series, freq: Frequency, aggregation: str = "mean") -> pd.Series:
    """Place the series on a regular grid; missing timestamps become NaN (filled later, by plan)."""
    grouped = series.resample(freq.alias)
    out = {"sum": lambda: grouped.sum(min_count=1), "mean": grouped.mean, "last": grouped.last}[
        aggregation if aggregation in AGGREGATIONS else "mean"]()
    out.name, out.index.name = series.name, series.index.name
    return out


def fill_gaps(series: pd.Series, method: str) -> pd.Series:
    if method not in FILL_METHODS:
        raise ValueError(f"fill method must be one of {FILL_METHODS}")
    if method == "linear":
        return series.interpolate("linear", limit_direction="both")
    if method == "ffill":
        return series.ffill().bfill()
    return series.fillna(0.0)


def local_median(series: pd.Series, window: int) -> pd.Series:
    window = max(3, window | 1)  # odd, centred
    return series.rolling(window, center=True, min_periods=1).median()


def outlier_mask(series: pd.Series, window: int) -> pd.Series:
    """Robust z-score of the distance to the local median (MAD based)."""
    median = local_median(series, window)
    resid = series - median
    mad = float(np.nanmedian(np.abs(resid - np.nanmedian(resid))))
    if not np.isfinite(mad) or mad == 0:
        return pd.Series(False, index=series.index)
    return (0.6745 * resid.abs() / mad) > ROBUST_Z


def smooth_outliers(series: pd.Series, window: int) -> tuple[pd.Series, int]:
    mask = outlier_mask(series, window)
    out = series.copy()
    out[mask] = local_median(series, window)[mask]
    return out, int(mask.sum())


def future_index(last: pd.Timestamp, freq_alias: str, horizon: int) -> pd.DatetimeIndex:
    return pd.date_range(last, periods=horizon + 1, freq=freq_alias)[1:]
