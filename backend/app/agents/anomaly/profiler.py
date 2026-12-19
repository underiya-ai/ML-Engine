"""
Anomaly Profiler (rules): which columns can describe a row (numbers, categories, yes/no) and
which column could be a label for checking the results (two values, one of them rare).
"""

import re

import pandas as pd

from app.agents.base import AgentSpec
from app.agents.orchestrator.router import SAMPLE_ROWS
from app.agents.schemas import AnomalyProfile, LabelCandidate
from app.agents.tabular.context import column_profiles, load_profile
from app.services.tabular_io import read_table


ID_NAME = re.compile(r"(^id$|_id$|^id_|uuid|index)", re.IGNORECASE)
LABEL_NAME = re.compile(r"(fraud|anomal|outlier|attack|fault|intrusion|defect|label|flag|is_|class|target)",
                        re.IGNORECASE)
MAX_LEVELS = 1_000
MAX_MISSING_PERCENT = 60
MAX_LABEL_SHARE = 0.2
EARLIER_OUTPUT = {"anomaly_score", "is_anomaly"}  # written by a previous anomaly run (anomaly_scored)


def analyze(state) -> dict:
    eda = load_profile(state, "eda", state.target_column)
    profiles = column_profiles(eda)
    sample = read_table(state.file_path, encoding=state.file_encoding, nrows=SAMPLE_ROWS)
    rows = int(eda.get("overview", {}).get("rows") or len(sample))
    features, excluded, kinds, labels = [], {}, {}, []
    for name, p in profiles.items():
        kind, unique = p.get("kind"), p.get("unique") or 0
        if name in EARLIER_OUTPUT:
            excluded[name] = "the result of an earlier anomaly run, not a property of the row"
            continue
        if kind == "identifier" or (kind == "numeric" and ID_NAME.search(name)):
            excluded[name] = "looks like an id: unique per row, says nothing about being unusual"
        elif kind == "constant":
            excluded[name] = "the same value in every row"
        elif kind == "datetime":
            excluded[name] = "date / time column (time patterns are the Time-Series agent's job)"
        elif kind == "text":
            excluded[name] = "free text (the NLP agent will handle text)"
        elif kind == "categorical" and unique > MAX_LEVELS:
            excluded[name] = f"{unique:,} different values: too many to compare"
        elif (p.get("missing_percentage") or 0) > MAX_MISSING_PERCENT:
            excluded[name] = f"{p['missing_percentage']}% missing"
        elif kind in ("numeric", "boolean", "categorical"):
            features.append(name)
            kinds[name] = "categorical" if kind == "categorical" else "numeric"
        else:
            excluded[name] = f"unsupported column kind '{kind}'"
        if unique == 2 and kind != "text" and name in sample.columns:
            counts = sample[name].dropna().astype(str).value_counts(normalize=True)
            if len(counts) == 2 and counts.iloc[-1] <= MAX_LABEL_SHARE:
                named = bool(LABEL_NAME.search(name))
                labels.append({"column": name, "positive_value": str(counts.index[-1]),
                               "share": round(float(counts.iloc[-1]), 6), "named": named,
                               "reason": ("the name suggests a label; " if named else "") +
                                         f"'{counts.index[-1]}' is rare ({counts.iloc[-1]:.1%} of rows)"})
                kinds.setdefault(name, "numeric" if kind in ("numeric", "boolean") else "categorical")
    labels.sort(key=lambda l: (not l["named"], l["share"]))
    return {"features": features, "excluded": excluded, "kinds": kinds, "labels": labels, "rows": rows}


def fallback(state, evidence: dict) -> AnomalyProfile:
    return AnomalyProfile(features=evidence["features"], excluded=evidence["excluded"],
                          labels=[LabelCandidate(**{k: v for k, v in l.items() if k != "named"})
                                  for l in evidence["labels"]], rows=evidence["rows"])


def validate(state, evidence: dict, out: AnomalyProfile):
    if not out.features:
        raise ValueError("No numeric, categorical or yes/no column to describe the rows was found")
    return out, []


SPEC = AgentSpec(name="anomaly_profiler", version=1, output_model=AnomalyProfile, analyze=analyze,
                 fallback=fallback, validate=validate)
