"""
What kind of data a table is, with the facts that matter for that kind (for AI Insights).

The kind comes from the same deterministic router the ML Pipeline uses (no LLM), so Insights and
the Pipeline never disagree. The facts are computed here, so the AI only explains numbers it is
given: a network gets nodes and links, a timeline gets its range and step, text gets its length.
"""

import pandas as pd

from app.agents.orchestrator import router
from app.services.analysis.stats import detect_kind

LABELS = {
    "tabular": "Table (one record per row)",
    "time_series": "Time series (values over time)",
    "text": "Text (free-written content)",
    "graph": "Network (links between things)",
    "image": "Images",
    "anomaly": "Rare cases to spot",
}
# Where each kind goes in ML Engine (shown as next steps, so the advice matches the app)
NEXT_STEP = {
    "tabular": "ML Pipeline (Data type: Auto-detect or Table): predict a column from the others",
    "time_series": "ML Pipeline (Data type: Time series): forecast the value ahead",
    "text": "ML Pipeline (Data type: Text): predict a label from the text or find topics",
    "graph": "ML Pipeline (Data type: Graph): predict node labels, suggest new links or find communities",
    "anomaly": "ML Pipeline (Data type: Find unusual rows): score every row and flag the unusual ones",
    "image": "ML Pipeline (Data type: Images): classify images by their folders, or find groups and duplicates",
}


def _round(value, digits=2):
    return None if value is None or pd.isna(value) else round(float(value), digits)


def _graph_facts(sample: pd.DataFrame, df: pd.DataFrame, kinds: dict) -> dict:
    usable = [c for c, k in kinds.items() if k in router.EDGE_END_KINDS]
    for a, b in [*router.edge_columns(usable), *router.paired_columns(usable)]:
        if router.id_overlap(sample[a], sample[b]) < router.GRAPH_MIN_OVERLAP:
            continue
        ends = df[[a, b]].dropna().astype(str)
        nodes = pd.unique(ends.to_numpy().ravel())
        degree = pd.concat([ends[a], ends[b]]).value_counts()
        pairs = ends.apply(lambda r: tuple(sorted((r[a], r[b]))), axis=1)
        return {"source_column": a, "target_column": b, "nodes": int(len(nodes)), "links": int(len(ends)),
                "average_links_per_node": _round(2 * len(ends) / max(len(nodes), 1)),
                "most_connected_node_links": int(degree.iloc[0]) if len(degree) else 0,
                "self_links": int((ends[a] == ends[b]).sum()),
                "repeated_links": int(pairs.duplicated().sum()),
                "other_columns": [c for c in df.columns if c not in (a, b)]}
    return {}


def _time_facts(df: pd.DataFrame, kinds: dict) -> dict:
    for name, kind in kinds.items():
        if kind != "datetime":
            continue
        signal = router.time_series_signal(df[name].head(router.SAMPLE_ROWS))
        if not signal:
            continue
        values = pd.to_datetime(df[name], errors="coerce", format="mixed").dropna()
        return {"time_column": name, "first": str(values.min().date()), "last": str(values.max().date()),
                "points": int(len(values)), "timeline": signal[1],
                "value_columns": [c for c, k in kinds.items() if k == "numeric"]}
    return {}


def _text_facts(df: pd.DataFrame, kinds: dict) -> dict:
    best = None
    for name in df.columns:
        if df[name].dtype != object:
            continue
        text = df[name].dropna().astype(str)
        if text.empty:
            continue
        length = float(text.str.len().mean())
        if kinds.get(name) == "text" or length >= router.TEXT_MIN_AVG_LENGTH:
            if best is None or length > best[1]:
                best = (name, length, text)
    if best is None:
        return {}
    name, length, text = best
    words = text.str.split().str.len()
    return {"text_column": name, "average_characters": round(length), "average_words": _round(words.mean(), 1),
            "longest_characters": int(text.str.len().max()), "duplicate_texts": int(text.duplicated().sum()),
            "possible_labels": [c for c, k in kinds.items() if k in ("categorical", "boolean") and c != name][:5]}


def _rare_facts(df: pd.DataFrame, kinds: dict) -> dict:
    for name, kind in kinds.items():
        if kind not in ("boolean", "numeric", "categorical"):
            continue
        counts = df[name].dropna().astype(str).value_counts(normalize=True)
        if len(counts) == 2 and (counts.iloc[-1] <= router.RARE_SHARE or router.ANOMALY_NAME.search(name)):
            return {"rare_column": name, "rare_value": str(counts.index[-1]), "rare_share": _round(counts.iloc[-1], 4)}
    return {}


def describe(df: pd.DataFrame) -> dict:
    """{kind, label, reason, evidence, also_looks_like, column_kinds, facts, next_steps}"""
    kinds = {str(c): detect_kind(df[c], len(df)) for c in df.columns}
    sample = df.head(router.SAMPLE_ROWS)
    found = router.detect_frame(sample, kinds)
    kind = found["modality"]
    facts = {}
    if kind == "graph" or "graph" in found["suggestions"]:
        facts["network"] = _graph_facts(sample, df, kinds)
    if kind == "time_series" or "time_series" in found["suggestions"]:
        facts["timeline"] = _time_facts(df, kinds)
    if kind == "text" or "text" in found["suggestions"]:
        facts["text"] = _text_facts(df, kinds)
    if "anomaly" in found["suggestions"]:
        facts["rare_cases"] = _rare_facts(df, kinds)
    facts = {k: v for k, v in facts.items() if v}
    also = [k for k in found["suggestions"] if k in LABELS]
    return {"kind": kind, "label": LABELS.get(kind, kind), "reason": found["reason"],
            "evidence": [e for items in found["evidence"].values() for e in items],
            "also_looks_like": [LABELS[k] for k in also], "column_kinds": kinds, "facts": facts,
            "next_steps": [NEXT_STEP[k] for k in [kind, *also] if k in NEXT_STEP]}
