"""
Modality router: which specialist should handle this dataset?

Deterministic signals with evidence, no LLM: column kinds come from the saved EDA profile
and a sample of the data. Every modality gets a score (0-1) and the reasons behind it.

Policy: a regular timeline with a numeric column goes to the Time-Series agent (Phase 7a);
otherwise tabular runs whenever the data can be handled as a table. Other detected modalities
are reported as suggestions, and the user can override the choice when starting a run.
Anomaly detection (Phase 7b) is never chosen automatically: a table of transactions looks the
same whether the user wants predictions or unusual rows, so it is only a suggestion (a rare
yes/no column such as is_fraud) and the user picks the goal. An edge list (two columns that
name the ends of a relationship, e.g. sender_id / receiver_id, whose values mostly come from one
set of ids) goes to the Graph agent (Phase 7d); similar names with unrelated values (cities in
from / to) are only a suggestion. Image datasets (a ZIP upload: a manifest with
an image column) go to the Vision agent.
"""

import re

import pandas as pd

from app.agents.tabular.context import load_profile
from app.services.tabular_io import read_table


SUPPORTED = {"tabular", "time_series", "anomaly", "text", "graph"}
ANOMALY_NAME = re.compile(r"(fraud|anomal|outlier|attack|fault|intrusion|defect)", re.IGNORECASE)
RARE_SHARE = 0.05
TIME_SERIES_MIN_SCORE = 0.75
SAMPLE_ROWS = 20_000
MIN_SERIES_POINTS = 20
REGULAR_SHARE = 0.8
TEXT_MIN_AVG_LENGTH = 50
TEXT_MAX_OTHER_COLUMNS = 10  # above this, text is one feature among many: tabular
IMAGE_PATTERN = re.compile(r"(?:\.(?:jpe?g|png|bmp|gif|tiff?|webp)$)|(?:^data:image/)", re.IGNORECASE)
EDGE_PAIRS = [("source", "target"), ("from", "to"), ("src", "dst"), ("node1", "node2"), ("u", "v"),
              ("sender", "receiver"), ("follower", "followee"), ("user", "friend"), ("citing", "cited"),
              ("head", "tail"), ("node_a", "node_b"), ("parent", "child"), ("caller", "callee"),
              ("payer", "payee"), ("origin", "destination")]
EDGE_ID_SUFFIX = re.compile(r"(_?id|_?node|_?key)$", re.IGNORECASE)
GRAPH_MIN_OVERLAP = 0.3       # share of the smaller id set that also appears on the other side
GRAPH_UNNAMED_OVERLAP = 0.5   # two unnamed id columns: only a suggestion
GRAPH_MAX_UNNAMED_COLUMNS = 8
# Same stem, paired ending (member_a / member_b, person1 / person2): only a suggestion, never routed
EDGE_SUFFIX_PAIRS = [("_a", "_b"), ("_1", "_2"), ("1", "2"), ("_from", "_to"), ("_src", "_dst"),
                     ("_source", "_target"), ("_left", "_right")]
GRAPH_MIN_PAIRED_LEVELS = 10   # rating_1 / rating_2 (1..5) share every value but are not node ids
EDGE_END_KINDS = ("identifier", "categorical", "numeric")  # dates / free text are never the end of an edge

FREQUENCIES = [
    (pd.Timedelta(seconds=1), "secondly"), (pd.Timedelta(minutes=1), "minutely"), (pd.Timedelta(hours=1), "hourly"),
    (pd.Timedelta(days=1), "daily"), (pd.Timedelta(days=7), "weekly"), (pd.Timedelta(days=30), "monthly"),
    (pd.Timedelta(days=91), "quarterly"), (pd.Timedelta(days=365), "yearly"),
]


def frequency_name(step: pd.Timedelta) -> str:
    best = min(FREQUENCIES, key=lambda f: abs(f[0] - step) / f[0])
    if abs(best[0] - step) / best[0] <= 0.15:
        return best[1]
    return f"'every {_short(step)}'"


def _short(step: pd.Timedelta) -> str:
    """'1 h 25 min' instead of '0 days 01:25:00'."""
    seconds = int(step.total_seconds())
    parts = [(seconds // 86400, "d"), (seconds % 86400 // 3600, "h"), (seconds % 3600 // 60, "min"), (seconds % 60, "s")]
    return " ".join(f"{n} {unit}" for n, unit in parts if n) or "0 s"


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


def _base_name(name: str) -> str:
    return EDGE_ID_SUFFIX.sub("", name.strip().lower()) or name.strip().lower()


def id_overlap(a: pd.Series, b: pd.Series) -> float:
    """Share of the smaller set of values that also appears in the other column (1 = same ids)."""
    left, right = set(a.dropna().astype(str)), set(b.dropna().astype(str))
    if not left or not right:
        return 0.0
    return len(left & right) / min(len(left), len(right))


def edge_columns(columns) -> list[tuple[str, str]]:
    """Column pairs whose names say "two ends of a relationship" (sender_id / receiver_id, from / to, ...)."""
    by_base = {}
    for name in columns:
        by_base.setdefault(_base_name(str(name)), str(name))
        by_base.setdefault(str(name).strip().lower(), str(name))
    return [(by_base[a], by_base[b]) for a, b in EDGE_PAIRS if a in by_base and b in by_base]


def paired_columns(columns) -> list[tuple[str, str]]:
    """Column pairs with one stem and paired endings (member_a / member_b)."""
    names = {str(c).strip().lower(): str(c) for c in columns}
    found = []
    for low, original in names.items():
        for left, right in EDGE_SUFFIX_PAIRS:
            if low.endswith(left) and len(low) > len(left):
                other = low[: -len(left)] + right
                if other in names:
                    found.append((original, names[other]))
    return found


def _id_like(values: pd.Series) -> bool:
    present = values.dropna()
    if pd.api.types.is_float_dtype(present) and not (present == present.round()).all():
        return False  # measures (prices, scores) are not node ids
    return present.nunique() > GRAPH_MIN_PAIRED_LEVELS


def graph_signal(sample: pd.DataFrame, kinds: dict[str, str]) -> tuple[float, str | None]:
    """(score, evidence). Named pair + shared ids = 0.9 (routed); named pair without shared ids = 0.4
    (from / to cities); two unnamed id columns with shared ids = 0.7 (suggestion)."""
    usable = [c for c, k in kinds.items() if c in sample.columns and k in EDGE_END_KINDS]
    for a, b in edge_columns(usable):
        share = id_overlap(sample[a], sample[b])
        if share >= GRAPH_MIN_OVERLAP:
            return 0.9, f"'{a}' and '{b}' form an edge list ({share:.0%} of ids appear on both sides)"
        return 0.4, (f"'{a}' and '{b}' are named like an edge list, but only {share:.0%} of their values "
                     "appear on both sides (probably not one set of nodes)")
    for a, b in paired_columns(usable):
        share = id_overlap(sample[a], sample[b])
        if share >= GRAPH_UNNAMED_OVERLAP and _id_like(sample[a]) and _id_like(sample[b]):
            return 0.7, f"'{a}' and '{b}' share {share:.0%} of their values: maybe an edge list"
    ids = [c for c, k in kinds.items() if k in ("identifier", "categorical") and c in sample.columns]
    ids = ids[:GRAPH_MAX_UNNAMED_COLUMNS]
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            share = id_overlap(sample[a], sample[b])
            if share >= GRAPH_UNNAMED_OVERLAP and sample[a].nunique() > 10:
                return 0.7, f"'{a}' and '{b}' share {share:.0%} of their values: maybe an edge list"
    return 0.0, None


def _other_columns(kinds: dict[str, str]) -> int:
    return sum(1 for k in kinds.values() if k in ("numeric", "categorical", "boolean"))


def detect(state) -> dict:
    eda = load_profile(state, "eda", state.target_column)
    kinds = {c["name"]: c["kind"] for c in eda.get("columns", [])}
    sample = read_table(state.file_path, encoding=state.file_encoding, nrows=SAMPLE_ROWS)
    return detect_frame(sample, kinds, state.modality_override)


def detect_frame(sample: pd.DataFrame, kinds: dict[str, str], override: str | None = None) -> dict:
    """The same decision for any table (also used by AI Insights to say what kind of data it is)."""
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

    graph_score, graph_note = graph_signal(sample, kinds)
    if graph_note:
        scores["graph"] = graph_score
        evidence["graph"].append(graph_note)

    if override:
        modality, reason = override, "chosen by the user"
    elif scores["image"] >= 0.9:
        modality, reason = "image", "the data is a list of images"
    elif scores["graph"] >= 0.85:
        modality, reason = "graph", "an edge list: each row links two nodes"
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
