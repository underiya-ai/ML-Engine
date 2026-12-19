"""
Modality router: which specialist should handle this dataset?

Deterministic signals with evidence, no LLM: column kinds come from the saved EDA profile
and a sample of the data. Every modality gets a score (0-1) and the reasons behind it.

Policy: a regular timeline with a numeric column goes to the Time-Series agent (Phase 7a);
otherwise tabular runs whenever the data can be handled as a table. Other detected modalities
are reported as suggestions, and the user can override the choice when starting a run.
Anomaly detection (Phase 7b) is never chosen automatically: a table of transactions looks the
same whether the user wants predictions or unusual rows, so it is only a suggestion (a rare
yes/no column such as is_fraud) and the user picks the goal. Image
datasets stop with status "unsupported" until the Computer Vision agent exists.
"""

import re

import pandas as pd

from app.agents.tabular.context import load_profile
from app.services.tabular_io import read_table


SUPPORTED = {"tabular", "time_series", "anomaly", "text"}
ANOMALY_NAME = re.compile(r"(fraud|anomal|outlier|attack|fault|intrusion|defect)", re.IGNORECASE)
RARE_SHARE = 0.05
TIME_SERIES_MIN_SCORE = 0.75
SAMPLE_ROWS = 20_000
MIN_SERIES_POINTS = 20
REGULAR_SHARE = 0.8
TEXT_MIN_AVG_LENGTH = 50
TEXT_MAX_OTHER_COLUMNS = 10  # above this, text is one feature among many: tabular
IMAGE_PATTERN = re.compile(r"(?:\.(?:jpe?g|png|bmp|gif|tiff?|webp)$)|(?:^data:image/)", re.IGNORECASE)
EDGE_PAIRS = [("source", "target"), ("from", "to"), ("src", "dst"), ("node1", "node2"), ("u", "v")]

FREQUENCIES = [
    (pd.Timedelta(seconds=1), "secondly"), (pd.Timedelta(minutes=1), "minutely"), (pd.Timedelta(hours=1), "hourly"),
    (pd.Timedelta(days=1), "daily"), (pd.Timedelta(days=7), "weekly"), (pd.Timedelta(days=30), "monthly"),
    (pd.Timedelta(days=91), "quarterly"), (pd.Timedelta(days=365), "yearly"),
]


def frequency_name(step: pd.Timedelta) -> str:
    best = min(FREQUENCIES, key=lambda f: abs(f[0] - step) / f[0])
    return best[1] if abs(best[0] - step) / best[0] <= 0.15 else f"every {step}"


def time_series_signal(series: pd.Series) -> tuple[float, str] | None:
    values = pd.to_datetime(series, errors="coerce", format="mixed").dropna()
    if len(values) < MIN_SERIES_POINTS:
        return None
    ordered = values.is_monotonic_increasing or values.is_monotonic_decreasing
    unique = values.drop_duplicates().sort_values()
    diffs = unique.diff().dropna()
    diffs = diffs[diffs > pd.Timedelta(0)]
    if diffs.empty:
        return None
    step = diffs.median()
    regular = float(((diffs - step).abs() <= step * 0.1).mean())
    if regular < REGULAR_SHARE:
        return None
    score = 0.9 if ordered else 0.75
    repeats = len(values) / len(unique)
    note = f" with {repeats:.1f} rows per timestamp (several series?)" if repeats > 1.5 else ""
    return score, f"'{series.name}' is a {frequency_name(step)} timeline ({regular:.0%} regular steps{note})"


def _other_columns(kinds: dict[str, str]) -> int:
    return sum(1 for k in kinds.values() if k in ("numeric", "categorical", "boolean"))


def detect(state) -> dict:
    eda = load_profile(state, "eda", state.target_column)
    kinds = {c["name"]: c["kind"] for c in eda.get("columns", [])}
    sample = read_table(state.file_path, encoding=state.file_encoding, nrows=SAMPLE_ROWS)

    scores: dict[str, float] = {"tabular": 0.0, "time_series": 0.0, "anomaly": 0.0, "text": 0.0, "image": 0.0,
                                "graph": 0.0}
    evidence: dict[str, list[str]] = {k: [] for k in scores}

    usable = [n for n, k in kinds.items() if k in ("numeric", "categorical", "boolean")]
    if usable:
        scores["tabular"] = 1.0
        evidence["tabular"].append(f"{len(usable)} numeric / categorical / boolean columns")

    for name, kind in kinds.items():
        if name not in sample.columns:
            continue
        column = sample[name]
        if kind == "datetime":
            signal = time_series_signal(column)
            if signal:
                scores["time_series"] = max(scores["time_series"], signal[0])
                evidence["time_series"].append(signal[1])
        if column.dtype == object:
            text = column.dropna().astype(str)
            if text.empty:
                continue
            image_share = float(text.str.contains(IMAGE_PATTERN).mean())
            if image_share >= 0.8:
                scores["image"] = 0.95
                evidence["image"].append(f"'{name}': {image_share:.0%} of values are image paths")
            avg_length = float(text.str.len().mean())
            if kind == "text" or (avg_length >= TEXT_MIN_AVG_LENGTH and text.nunique() / len(text) > 0.5):
                if avg_length >= TEXT_MIN_AVG_LENGTH:
                    scores["text"] = max(scores["text"], 0.7)
                    evidence["text"].append(f"'{name}' holds free text (average {avg_length:.0f} characters)")

        if name in sample.columns and kind in ("boolean", "numeric", "categorical") and name != "is_anomaly":
            counts = sample[name].dropna().astype(str).value_counts(normalize=True)
            if len(counts) == 2 and (counts.iloc[-1] <= RARE_SHARE or ANOMALY_NAME.search(name)):
                scores["anomaly"] = 0.7
                evidence["anomaly"].append(f"'{name}' marks rare cases ({counts.iloc[-1]:.1%} '{counts.index[-1]}'): "
                                           "you may want to find unusual rows")

    lower = {n.lower(): n for n in kinds}
    for a, b in EDGE_PAIRS:
        if a in lower and b in lower:
            scores["graph"] = 0.7
            evidence["graph"].append(f"'{lower[a]}' and '{lower[b]}' look like an edge list")

    if state.modality_override:
        modality, reason = state.modality_override, "chosen by the user"
    elif scores["image"] >= 0.9:
        modality, reason = "image", "the data is a list of images"
    elif scores["time_series"] >= TIME_SERIES_MIN_SCORE and any(k == "numeric" for k in kinds.values()):
        modality, reason = "time_series", "a regular timeline with a numeric value to forecast"
    elif scores["text"] >= 0.7 and _other_columns(kinds) <= TEXT_MAX_OTHER_COLUMNS:
        modality, reason = "text", "free text is the main content of the data"
    elif scores["tabular"] > 0:
        modality, reason = "tabular", "the data can be handled as a table"
    else:
        modality = max((k for k in scores if k not in ("tabular", "anomaly")), key=lambda k: scores[k])
        reason = "no numeric or categorical features"

    suggestions = [k for k, v in scores.items() if k != modality and v >= 0.7]
    return {
        "modality": modality,
        "supported": modality in SUPPORTED,
        "reason": reason,
        "scores": scores,
        "evidence": {k: v for k, v in evidence.items() if v},
        "suggestions": suggestions,
    }
