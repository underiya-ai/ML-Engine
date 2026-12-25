"""
Inference on a saved model bundle.

Raw input rows -> the same row-wise feature engineering as in training -> the saved pipeline
(imputers, encoders, scalers and model, all fitted on the training split). Clients send the
original columns; engineered columns are recomputed here, so training and serving cannot drift.
"""

import hashlib
import io
import threading
from collections import OrderedDict
from importlib import metadata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.core.errors import BadRequest, Conflict
from app.core.json_utils import to_jsonable
from app.ml import features as feature_ops


TRACKED_LIBRARIES = ("scikit-learn", "numpy", "pandas", "xgboost", "lightgbm", "catboost", "joblib", "pyod",
                     "statsmodels", "prophet", "torch", "networkx", "scipy", "sentence-transformers", "transformers", "spacy")
MAX_CATEGORIES_SHOWN = 20
MAX_BAD_VALUES_SHOWN = 5


def library_versions() -> dict[str, str]:
    import platform

    out = {"python": platform.python_version()}
    for name in TRACKED_LIBRARIES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def _example(series: pd.Series):
    values = series.dropna()
    return to_jsonable(values.iloc[0]) if len(values) else None


def input_schema(data) -> list[dict]:
    """The ORIGINAL columns a caller must send (engineered columns are recomputed)."""
    X = data.X_train
    schema, seen = [], set()
    for column in X.columns:
        if column in data.new_features:
            continue
        seen.add(column)
        if column in data.categorical:
            entry = {"name": column, "kind": "text", "example": _example(X[column])}
            categories = X[column].dropna().astype(str).unique()
            if len(categories) <= MAX_CATEGORIES_SHOWN:
                entry["categories"] = sorted(categories.tolist())
        else:
            entry = {"name": column, "kind": "number", "example": _example(X[column])}
        schema.append(entry)
    for action in data.feature_plan:  # sources of engineered features that are not features themselves
        for column in action["columns"]:
            if column not in seen:
                seen.add(column)
                kind = "datetime" if action["op"] == "date_parts" else "number"
                schema.append({"name": column, "kind": kind, "example": None, "used_for": "engineered features"})
    return schema


def bundle_schema(bundle: dict) -> list[dict]:
    """Phase 5 files have no schema: callers then send the model's feature columns as they are."""
    return bundle.get("input_schema") or [{"name": f, "kind": "any", "example": None} for f in bundle["features"]]


# ---------------------------------------------------------------------------
# Verified loading with a small in-process cache
# ---------------------------------------------------------------------------

_cache: "OrderedDict[str, dict]" = OrderedDict()
_lock = threading.Lock()


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_verified(path: Path, expected_sha256: str, cache_size: int) -> dict:
    """joblib files are pickles (loading runs code), so a file is loaded only if its hash matches the registry."""
    key = f"{path}:{expected_sha256}"
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    if not path.exists():
        raise Conflict("The model file is missing from storage", code="model_file_missing")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise Conflict("The model file failed its integrity check and was not loaded", code="model_integrity")
    bundle = joblib.load(io.BytesIO(raw))
    with _lock:
        _cache[key] = bundle
        _cache.move_to_end(key)
        while len(_cache) > max(cache_size, 1):
            _cache.popitem(last=False)
    return bundle


def clear_cache() -> None:
    with _lock:
        _cache.clear()


def version_warnings(saved: dict | None) -> list[str]:
    current = library_versions()
    out = []
    for name, version in (saved or {}).items():
        if name in current and current[name] != version and name != "python":
            out.append(f"{name} {version} was used for training, the server has {current[name]}")
    return out


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def _invalid(message: str, details) -> BadRequest:
    return BadRequest(message, code="invalid_input", details=details)


def prepare_frame(bundle: dict, frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if frame.empty:
        raise _invalid("No rows to predict", [])
    schema = bundle_schema(bundle)
    names = [c["name"] for c in schema]
    missing = [n for n in names if n not in frame.columns]
    if missing:
        raise _invalid(f"Missing column(s): {', '.join(missing)}",
                       [{"column": n, "problem": "missing"} for n in missing])
    ignored = [str(c) for c in frame.columns if c not in names]
    frame = frame[names].copy()

    problems = []
    for column in schema:
        name = column["name"]
        if column["kind"] == "number":
            converted = pd.to_numeric(frame[name], errors="coerce")
            bad = frame[name].notna() & converted.isna()
            if bad.any():
                rows = [int(i) for i in np.flatnonzero(bad.to_numpy())[:MAX_BAD_VALUES_SHOWN]]
                problems.append({"column": name, "problem": "not a number", "rows": rows,
                                 "values": [to_jsonable(frame[name].iloc[i]) for i in rows]})
            frame[name] = converted.astype("float64")
        elif column["kind"] == "text":
            frame[name] = frame[name].map(lambda v: v if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
    if problems:
        raise _invalid("Some values have the wrong type", problems)

    frame, _ = feature_ops.apply(frame, bundle.get("feature_plan") or [])
    for name in frame.columns:
        if pd.api.types.is_bool_dtype(frame[name]):
            frame[name] = frame[name].astype("float64")
    return frame[bundle["features"]], ignored


def predict(bundle: dict, frame: pd.DataFrame) -> dict:
    if str(bundle.get("problem_type", "")).startswith("graph_"):
        from app.ml.graph.bundle import predict as graph_predict  # graph models know only their own nodes

        return graph_predict(bundle, frame)
    text = bundle.get("text")
    if text:
        from app.ml.nlp.bundle import require_models  # torch / spaCy only for text models

        require_models(bundle)
    if bundle.get("vision"):
        from app.ml.vision.bundle import require  # torch only for image models

        require(bundle, frame)
    X, ignored = prepare_frame(bundle, frame)
    pipe, problem = bundle["pipeline"], bundle["problem_type"]
    if problem == "anomaly_detection":
        from app.ml.anomaly.bundle import score_frame  # imports this module: keep the import local

        return {"predictions": score_frame(bundle, X), "ignored_columns": ignored,
                "threshold_share": bundle.get("share")}
    if problem == "clustering":
        if not hasattr(pipe, "predict"):
            raise BadRequest(f"{bundle['label']} cannot assign new rows to clusters; use K-Means for that",
                             code="not_supported")
        labels = pipe.predict(X)
        predictions = [{"cluster": int(v)} for v in labels]
        names = {t["topic"]: t["name"] for t in (text or {}).get("topics") or []}
        for row in predictions:
            if row["cluster"] in names:
                row["topic"] = names[row["cluster"]]
    elif problem == "classification":
        classes = bundle["classes"]
        codes = pipe.predict(X)
        proba = pipe.predict_proba(X) if hasattr(pipe, "predict_proba") else None
        predictions = []
        for i, code in enumerate(codes):
            row = {"prediction": to_jsonable(classes[int(code)])}
            if proba is not None:
                row["probabilities"] = {str(c): round(float(p), 6) for c, p in zip(classes, proba[i])}
            predictions.append(row)
        _add_top_words(bundle, pipe, X, codes, classes, predictions)
    else:
        values = pipe.predict(X)
        predictions = [{"prediction": float(v)} for v in values]
        _add_top_words(bundle, pipe, X, values, None, predictions)
    return {"predictions": predictions, "ignored_columns": ignored}


def _add_top_words(bundle: dict, pipe, X, codes, classes, predictions: list[dict]) -> None:
    """Text models that can explain themselves: the words that pushed each prediction."""
    if not (bundle.get("text") or {}).get("explainable"):
        return
    from app.ml.nlp.explain import contributions

    words = contributions(pipe, X, codes, classes)
    for row, top in zip(predictions, words or []):
        row["top_words"] = top
