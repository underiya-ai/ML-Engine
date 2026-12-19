"""
Time-Series Profiler (rules): which column is the timeline, which numbers can be forecast,
and whether several series share the timeline (a series-id column such as Store).
"""

import re

import pandas as pd

from app.agents.base import AgentSpec
from app.agents.orchestrator.router import SAMPLE_ROWS, time_series_signal
from app.agents.schemas import SeriesCandidate, TimestampCandidate, TsProfile
from app.agents.tabular.context import column_profiles, load_profile
from app.services.tabular_io import read_table


ID_NAME = re.compile(r"(^id$|_id$|^id_|uuid|index)", re.IGNORECASE)
MAX_SERIES_VALUES = 500


def _numeric_targets(profiles: dict, sample: pd.DataFrame, exclude: set[str]) -> list[str]:
    out = []
    for name, profile in profiles.items():
        if name in exclude or profile.get("kind") != "numeric" or ID_NAME.search(name):
            continue
        column = pd.to_numeric(sample.get(name), errors="coerce").dropna()
        if column.empty or column.nunique() <= 1:
            continue
        if column.is_monotonic_increasing and column.nunique() == len(column) and (column.diff().dropna() == 1).all():
            continue  # a row counter, not a measurement
        out.append(name)
    return out


def analyze(state) -> dict:
    eda = load_profile(state, "eda", state.target_column)
    profiles = column_profiles(eda)
    sample = read_table(state.file_path, encoding=state.file_encoding, nrows=SAMPLE_ROWS)
    timestamps = []
    for name, profile in profiles.items():
        if profile.get("kind") != "datetime" or name not in sample.columns:
            continue
        signal = time_series_signal(sample[name])
        if not signal:
            continue
        parsed = pd.to_datetime(sample[name], errors="coerce", format="mixed").dropna()
        repeats = len(parsed) / max(parsed.nunique(), 1)
        frequency = signal[1].split(" is a ")[-1].split(" timeline")[0]
        timestamps.append({"column": name, "frequency": frequency, "points": int(parsed.nunique()),
                           "rows_per_timestamp": round(repeats, 2), "reason": signal[1], "score": signal[0]})
    timestamps.sort(key=lambda t: (-t["score"], t["rows_per_timestamp"]))

    series_columns = []
    if timestamps and timestamps[0]["rows_per_timestamp"] > 1.5:
        timeline = timestamps[0]["column"]
        keys = pd.to_datetime(sample[timeline], errors="coerce", format="mixed")
        for name, profile in profiles.items():
            unique = profile.get("unique") or 0
            per_timestamp = timestamps[0]["rows_per_timestamp"]
            if profile.get("kind") not in ("categorical", "boolean", "numeric", "identifier") \
                    or not 2 <= unique <= min(MAX_SERIES_VALUES, 3 * per_timestamp) \
                    or name in {t["column"] for t in timestamps}:
                continue  # about one id per row of a timestamp, so a measurement never qualifies
            # a series id makes (timestamp, id) unique: one row per series per timestamp
            pairs = pd.DataFrame({"t": keys, "id": sample[name].astype(str)}).dropna()
            if len(pairs) and pairs.duplicated().mean() <= 0.05:
                series_columns.append({"column": name, "values": int(unique)})
    exclude = {t["column"] for t in timestamps} | {s["column"] for s in series_columns}
    targets = _numeric_targets(profiles, sample, exclude)
    if state.target_column and state.target_column in targets:  # the user's choice at start comes first
        targets.remove(state.target_column)
        targets.insert(0, state.target_column)
    return {"timestamps": timestamps, "targets": targets, "series_columns": series_columns,
            "rows": int(eda.get("overview", {}).get("rows") or len(sample)),
            "stats": {n: profiles[n].get("stats") for n in targets[:20]}}


def fallback(state, evidence: dict) -> TsProfile:
    return TsProfile(timestamps=[TimestampCandidate(**{k: v for k, v in t.items() if k != "score"})
                                 for t in evidence["timestamps"]],
                     targets=evidence["targets"],
                     series_columns=[SeriesCandidate(**s) for s in evidence["series_columns"]],
                     rows=evidence["rows"])


def validate(state, evidence: dict, out: TsProfile):
    if not out.timestamps:
        raise ValueError("No regular timeline was found in this dataset; run it as a tabular dataset instead")
    if not out.targets:
        raise ValueError("No numeric column to forecast was found")
    return out, []


SPEC = AgentSpec(name="ts_profiler", version=1, output_model=TsProfile, analyze=analyze, fallback=fallback,
                 validate=validate)
