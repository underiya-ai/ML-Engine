"""
Anomaly Preparation agent: how to fill missing values, encode categories, scale, and which
skewed columns to log-transform. The steps run inside the saved model (fitted on training
rows only), so new rows are prepared exactly the same way.
"""

import numpy as np
import pandas as pd

from app.agents.base import DATA_RULE, AgentSpec, data_block
from app.agents.anomaly import context
from app.agents.orchestrator.router import SAMPLE_ROWS
from app.agents.schemas import AnomalyPrepPlan
from app.ml.anomaly import prep as ad_prep
from app.services.tabular_io import read_table


SKEW_FOR_LOG = 2.0


def column_facts(state) -> dict:
    review = context.choice(state)
    numeric, categorical = context.split_features(state, review["features"])
    sample = read_table(state.file_path, encoding=state.file_encoding, nrows=SAMPLE_ROWS)
    X = ad_prep.coerce(sample, numeric, categorical)
    facts = {"numeric": {}, "categorical": {}}
    for name in numeric:
        values = X[name].dropna()
        skew = float(values.skew()) if len(values) > 2 else 0.0
        facts["numeric"][name] = {"missing_share": round(float(X[name].isna().mean()), 4),
                                  "skewness": round(skew, 3) if np.isfinite(skew) else 0.0,
                                  "min": float(values.min()) if len(values) else None,
                                  "log_ok": bool(len(values) and values.min() >= 0)}
    for name in categorical:
        facts["categorical"][name] = {"levels": int(X[name].nunique(dropna=True)),
                                      "missing_share": round(float(X[name].isna().mean()), 4)}
    return facts


def analyze(state) -> dict:
    facts = column_facts(state)
    skewed = [n for n, f in facts["numeric"].items() if f["log_ok"] and abs(f["skewness"]) >= SKEW_FOR_LOG]
    return {**facts, "skewed": skewed, "onehot_max_levels": ad_prep.ONEHOT_MAX_LEVELS}


def prompt(state, evidence: dict) -> str | None:
    if not evidence["skewed"] and not evidence["categorical"]:
        return None  # the defaults fit: nothing to decide
    return f"""You are the Anomaly Preparation agent of an ML platform.
Choose how rows are prepared before an anomaly detector sees them:
- numeric_missing: "median" (robust, default) or "mean".
- categorical_encoding: "auto" (one-hot up to {evidence['onehot_max_levels']} values, otherwise frequency),
  "onehot", or "frequency" (rare categories get small numbers, which helps spot rare values).
- scaling: "robust" (median / IQR, not pulled by extreme values: default) or "standard".
- log_columns: skewed, non-negative columns to log-transform (only from skewed).
{DATA_RULE}

{data_block({k: evidence[k] for k in ("numeric", "categorical", "skewed")})}

Reply with ONLY a JSON object:
{{"numeric_missing": "median", "categorical_encoding": "auto", "scaling": "robust", "log_columns": ["name"],
  "reason": "one sentence"}}"""


def fallback(state, evidence: dict) -> AnomalyPrepPlan:
    return AnomalyPrepPlan(log_columns=evidence["skewed"],
                           reason="robust scaling; " + (f"log for skewed {', '.join(evidence['skewed'])}"
                                                        if evidence["skewed"] else "no column needs a log"))


def allowed_logs(evidence: dict) -> set[str]:
    return {n for n, f in evidence["numeric"].items() if f["log_ok"]}


def validate(state, evidence: dict, plan: AnomalyPrepPlan):
    rejected = []
    bad = [c for c in plan.log_columns if c not in allowed_logs(evidence)]
    if bad:
        rejected.append({"item": {"log_columns": bad}, "reason": "log needs a numeric column without negative values"})
    plan.log_columns = [c for c in dict.fromkeys(plan.log_columns) if c in allowed_logs(evidence)]
    return plan, rejected


SPEC = AgentSpec(name="anomaly_preparation", version=1, output_model=AnomalyPrepPlan, analyze=analyze,
                 prompt=prompt, fallback=fallback, validate=validate)
