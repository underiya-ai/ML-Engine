"""Shared helpers of the time-series agents: the approved series choice, loading, the model context."""

import os
from pathlib import Path

import pandas as pd

from app.agents.tabular.context import output
from app.ml.data import seed_for
from app.ml.timeseries import models as ts_models
from app.ml.timeseries import series as ts
from app.services.tabular_io import read_table


MIN_POINTS = 30
MAX_TRAIN_POINTS = 10_000
CLEANED_STAGE = "ts_cleaned"


def choice(state) -> dict:
    """The series the human approved at the review (timestamp, target, series filter, horizon)."""
    approved = state.approved.get("ts_review")
    if approved is None:
        raise RuntimeError("No approved time-series review: this step cannot run")
    return approved["actions"]


def load_raw(state, plan: dict | None = None) -> tuple[pd.Series, list[str]]:
    plan = plan or choice(state)
    frame = read_table(state.file_path, encoding=state.file_encoding)
    return ts.load_series(frame, plan["timestamp_column"], plan["target_column"], plan.get("series_column"),
                          plan.get("series_value"), plan.get("aggregation") or "sum")


def frequency(state) -> ts.Frequency:
    info = (state.agents.get("ts_analysis") or {}).get("evidence") or {}
    if info.get("freq_alias"):
        base = next((s for s in ts._STEPS if s[2] == info["frequency"]), None)
        if base:
            return ts.Frequency(info["freq_alias"], base[2], base[3], base[4], base[5])
        return ts.Frequency(info["freq_alias"], info["frequency"], (), 10)
    raw, _ = load_raw(state)
    return ts.infer_frequency(raw.index)


def cleaned(state) -> pd.Series:
    """The regular, gap-free series written by the cleaning executor."""
    artifact = state.artifacts.get(CLEANED_STAGE)
    if artifact is None:
        raise RuntimeError("The cleaned series does not exist yet")
    plan = choice(state)
    frame = read_table(artifact["path"])
    index = pd.DatetimeIndex(pd.to_datetime(frame[plan["timestamp_column"]]))
    series = pd.Series(frame[plan["target_column"]].to_numpy(dtype=float), index=index,
                       name=plan["target_column"])
    series.index.name = plan["timestamp_column"]
    return series.asfreq(frequency(state).alias)


def trimmed(series: pd.Series) -> tuple[pd.Series, str | None]:
    if len(series) <= MAX_TRAIN_POINTS:
        return series, None
    return series.iloc[-MAX_TRAIN_POINTS:], (f"Training uses the most recent {MAX_TRAIN_POINTS:,} of "
                                             f"{len(series):,} points")


def n_jobs() -> int:
    return int(os.environ.get("AML_WORKER_CPUS") or max(1, (os.cpu_count() or 2) - 1))


def model_context(state, series: pd.Series, horizon: int | None = None) -> ts_models.Context:
    analysis = output(state, "ts_analysis")
    freq = frequency(state)
    return ts_models.Context(
        freq_alias=freq.alias, season=analysis.get("season_period"), calendar=freq.calendar,
        trend=analysis.get("trend", "flat") != "flat", seed=seed_for(state.workflow_id), n_jobs=n_jobs(),
        length=len(series), horizon=horizon or int(choice(state)["horizon"]))


def output_dir(state) -> Path:
    return Path(state.output_dir)
