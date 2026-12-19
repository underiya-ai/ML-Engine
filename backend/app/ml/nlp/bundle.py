"""
Saved text models. A text model is a normal classification / regression / clustering bundle
(so the registry, /predict and the UI work unchanged) with an extra "text" part:
text columns, the cleaning rules, the pinned embedding model, topic names, explainability.
"""

import os
import tempfile
from pathlib import Path

import joblib

from app.ml.inference import library_versions
from app.ml.nlp import pretrained
from app.ml.nlp.text import TextCleaner
from app.services.tabular_io import replace_with_retry


BUNDLE_FORMAT = 5
TEXT_LIBRARIES = ("torch", "sentence-transformers", "transformers", "spacy")


def _servable(pipe, text_columns: list[str], prep: dict):
    """The cleaning step goes back in (training skipped it) and no run-local cache path is kept."""
    pipe.steps[0] = ("clean", TextCleaner(text_columns, prep))
    for _, step in pipe.steps:
        if hasattr(step, "named_transformers_"):
            text = step.named_transformers_.get("text")
            if text is not None and hasattr(text, "cache_file"):
                text.cache_file = None
        if hasattr(step, "steps"):  # topic featurizer pipeline
            for _, inner in step.steps:
                if hasattr(inner, "cache_file"):
                    inner.cache_file = None
    return pipe


def input_schema(text_columns: list[str], numeric: list[str], categorical: list[str], examples: dict) -> list[dict]:
    schema = [{"name": c, "kind": "text", "free_text": True, "example": examples.get(c)} for c in text_columns]
    schema += [{"name": c, "kind": "number", "example": examples.get(c)} for c in numeric]
    schema += [{"name": c, "kind": "text", "example": examples.get(c)} for c in categorical]
    return schema


def _versions() -> dict:
    from importlib import metadata

    out = library_versions()
    for name in TEXT_LIBRARIES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def save(pipe, *, algorithm: str, label: str, problem: str, target: str | None, classes: list | None,
         text_columns: list[str], numeric: list[str], categorical: list[str], prep: dict, embed_key: str | None,
         metric: str, examples: dict, directory: Path, explain: dict | None = None,
         topics: list[dict] | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    pipe = _servable(pipe, text_columns, prep)
    embedder = pretrained.EMBEDDERS.get(embed_key) if embed_key else None
    bundle = {
        "pipeline": pipe, "algorithm": algorithm, "label": label, "problem_type": problem, "target": target,
        "classes": classes, "features": [*text_columns, *numeric, *categorical], "metric": metric,
        "feature_plan": [], "input_schema": input_schema(text_columns, numeric, categorical, examples),
        "library_versions": _versions(), "bundle_format": BUNDLE_FORMAT,
        "text": {"columns": text_columns, "prep": prep, "explainable": bool(explain),
                 "embedding_model": {"key": embed_key, "repo": embedder.repo, "revision": embedder.revision}
                 if embedder else None,
                 "topics": topics},
    }
    final = directory / f"{algorithm}.joblib"
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".part")
    os.close(fd)
    joblib.dump(bundle, tmp, compress=3)
    replace_with_retry(Path(tmp), final)
    return final


def require_models(bundle: dict) -> None:
    """A text model that needs a pretrained model the server does not have fails with a clear message."""
    model = (bundle.get("text") or {}).get("embedding_model")
    if model and not pretrained.available(model["key"]):
        from app.core.errors import Conflict

        raise Conflict(pretrained.missing_reason(model["key"]), code="pretrained_model_missing")
    prep = (bundle.get("text") or {}).get("prep") or {}
    if prep.get("mask_names") and prep.get("ner_model") and not pretrained.available(prep["ner_model"]):
        from app.core.errors import Conflict

        raise Conflict(pretrained.missing_reason(prep["ner_model"]), code="pretrained_model_missing")
