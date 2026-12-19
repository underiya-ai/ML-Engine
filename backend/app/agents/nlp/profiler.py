"""
NLP Profiler (rules): the free-text columns and their facts (length, emptiness, duplicates,
language guess), which columns could be a target, and which other columns could help.
"""

import re

from app.agents.base import AgentSpec
from app.agents.schemas import NlpProfile, TextColumn, TextTargetCandidate
from app.agents.tabular.context import column_profiles, load_profile
from app.ml.nlp import text as T
from app.services.tabular_io import read_table


ID_NAME = re.compile(r"(^id$|_id$|^id_|uuid|index)", re.IGNORECASE)
TARGET_NAME = re.compile(r"(label|sentiment|category|class|topic|intent|priority|rating|score|target|tag|type)",
                         re.IGNORECASE)
STRONG_TARGET = re.compile(r"(label|sentiment|class|target|intent|priority|rating|emotion|stance)", re.IGNORECASE)
TEXT_MIN_AVG_CHARS = 20
MAX_CLASSES = 50
MAX_EXTRA_LEVELS = 100
MAX_MISSING_PERCENT = 60
EARLIER_OUTPUT = {"predicted_label", "confidence", "label_source", "topic", "topic_name"}


def analyze(state) -> dict:
    eda = load_profile(state, "eda", state.target_column)
    profiles = column_profiles(eda)
    frame = read_table(state.file_path, encoding=state.file_encoding)
    rows = int(len(frame))
    text_columns, targets, extras, excluded, kinds = [], [], [], {}, {}
    for name, p in profiles.items():
        if name not in frame.columns:
            continue
        kind, unique = p.get("kind"), int(p.get("unique") or 0)
        if name in EARLIER_OUTPUT:
            excluded[name] = "the result of an earlier text run"
            continue
        if kind == "text" or (kind == "categorical" and unique > MAX_EXTRA_LEVELS):
            facts = T.stats(frame[name])
            if facts["avg_chars"] >= TEXT_MIN_AVG_CHARS:
                text_columns.append({"name": name, **{k: facts[k] for k in ("avg_chars", "median_words", "missing",
                                                                              "duplicates", "duplicate_share")}})
                continue
        if kind in ("identifier", "constant", "datetime") or (kind == "numeric" and ID_NAME.search(name)):
            excluded[name] = {"identifier": "an id: unique per row", "constant": "the same value in every row",
                              "datetime": "a date / time column"}.get(kind, "looks like an id")
            continue
        if (p.get("missing_percentage") or 0) > MAX_MISSING_PERCENT:
            excluded[name] = f"{p['missing_percentage']}% missing"
            continue
        if kind in ("categorical", "boolean") and 2 <= unique <= MAX_CLASSES:
            targets.append({"column": name, "kind": "classification", "classes": unique,
                            "named": bool(TARGET_NAME.search(name)),
                            "reason": f"{unique} labels" + (" and the name suggests a label" if TARGET_NAME.search(name)
                                                           else "")})
        elif kind == "numeric" and unique > 2:
            targets.append({"column": name, "kind": "regression", "classes": None,
                            "named": bool(TARGET_NAME.search(name)),
                            "reason": "a number" + (" and the name suggests a target" if TARGET_NAME.search(name)
                                                    else "")})
        elif kind == "numeric" and unique == 2:
            targets.append({"column": name, "kind": "classification", "classes": 2,
                            "named": bool(TARGET_NAME.search(name)), "reason": "two values"})
        if kind in ("numeric", "boolean") or (kind == "categorical" and unique <= MAX_EXTRA_LEVELS):
            extras.append(name)
            kinds[name] = "categorical" if kind == "categorical" else "numeric"
        else:
            excluded[name] = (f"{unique:,} different values: too many to use as a category" if kind == "categorical"
                              else f"unsupported column kind '{kind}'")
    text_columns.sort(key=lambda c: -c["avg_chars"])
    order = {name: i for i, name in enumerate(frame.columns)}
    for t in targets:
        t["strong"] = bool(STRONG_TARGET.search(t["column"]))
    # strong names (sentiment, label) before generic ones (category, type); then the later column
    # (targets usually come last); classification before regression
    targets.sort(key=lambda t: (not t["named"], not t["strong"], t["kind"] != "classification",
                                -order.get(t["column"], 0)))
    lang = T.language(T.join_columns(frame, [c["name"] for c in text_columns])) if text_columns else \
        {"language": "en"}
    return {"text_columns": text_columns, "targets": targets, "extra_columns": extras, "excluded": excluded,
            "kinds": kinds, "language": lang, "rows": rows}


def fallback(state, evidence: dict) -> NlpProfile:
    return NlpProfile(text_columns=[TextColumn(**c) for c in evidence["text_columns"]],
                      targets=[TextTargetCandidate(**{k: v for k, v in t.items() if k not in ("named", "strong")})
                               for t in evidence["targets"]],
                      extra_columns=evidence["extra_columns"], excluded=evidence["excluded"],
                      language=evidence["language"]["language"], rows=evidence["rows"])


def validate(state, evidence: dict, out: NlpProfile):
    if not out.text_columns:
        raise ValueError(f"No free-text column was found (a text column needs on average {TEXT_MIN_AVG_CHARS}+ "
                         "characters); use the Tabular agent for this dataset")
    return out, []


SPEC = AgentSpec(name="nlp_profiler", version=1, output_model=NlpProfile, analyze=analyze, fallback=fallback,
                 validate=validate)
