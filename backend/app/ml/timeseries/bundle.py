"""The saved forecasting model (joblib) and forecasting from it."""

import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.core.errors import BadRequest
from app.ml.inference import library_versions
from app.ml.timeseries import backtest
from app.ml.timeseries.models import ALGORITHMS
from app.ml.timeseries.series import future_index
from app.services.tabular_io import replace_with_retry


MAX_HORIZON = 365
HORIZON_FACTOR = 3
HISTORY_TAIL = 500


def save(forecaster, series: pd.Series, *, algorithm: str, metric: str, horizon: int, freq_alias: str,
         frequency: str, widths: dict, series_info: dict, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    tail = series.iloc[-HISTORY_TAIL:]
    bundle = {
        "forecaster": forecaster, "algorithm": algorithm, "label": ALGORITHMS[algorithm].label,
        "problem_type": "forecasting", "target": series.name, "classes": None, "features": [],
        "feature_plan": [], "input_schema": [{"name": "horizon", "kind": "number", "example": horizon}],
        "metric": metric, "horizon": horizon, "freq_alias": freq_alias, "frequency": frequency,
        "last_timestamp": series.index[-1].isoformat(), "interval_widths": widths, "series": series_info,
        "history": {"timestamps": [t.isoformat() for t in tail.index], "values": tail.round(6).tolist()},
        "library_versions": library_versions(), "bundle_format": 3,
    }
    final = directory / f"{algorithm}.joblib"
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".part")
    os.close(fd)
    joblib.dump(bundle, tmp, compress=3)
    replace_with_retry(Path(tmp), final)
    return final


def max_horizon(bundle: dict) -> int:
    return min(MAX_HORIZON, HORIZON_FACTOR * int(bundle["horizon"]))


def forecast(bundle: dict, horizon: int) -> list[dict]:
    limit = max_horizon(bundle)
    if not isinstance(horizon, int) or not 1 <= horizon <= limit:
        raise BadRequest(f"horizon must be 1-{limit} (up to {HORIZON_FACTOR}x the trained horizon)",
                         code="invalid_input")
    values = np.asarray(bundle["forecaster"].predict(horizon), dtype=float)
    times = future_index(pd.Timestamp(bundle["last_timestamp"]), bundle["freq_alias"], horizon)
    widths = {level: backtest.extend_widths(w, horizon) for level, w in bundle["interval_widths"].items()}
    rows = []
    for i, (ts, value) in enumerate(zip(times, values)):
        row = {"timestamp": ts.isoformat(), "forecast": round(float(value), 6)}
        for level, w in widths.items():
            row[f"lower_{level}"] = round(float(value - w[i]), 6)
            row[f"upper_{level}"] = round(float(value + w[i]), 6)
        rows.append(row)
    return rows
