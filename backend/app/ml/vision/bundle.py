"""
Saved image models. A normal classification bundle (so the registry, the model card and the
UI work unchanged) with an extra "vision" part: the pinned backbone (key, repo, revision).

The frozen backbone's weights are not copied into the bundle; the server's pinned copy is used,
and a model whose backbone is missing or at another revision is refused with a clear message.
A backbone fine-tuned on a remote GPU (Phase 7e2) keeps its weights inside the bundle (safetensors
bytes + sha256, checked before every load), on top of the same pinned copy.
A saved model only accepts image bytes, never a file path (see features.ImageEmbedding).
"""

import os
import tempfile
from pathlib import Path

import joblib

from app.ml.inference import library_versions
from app.ml.vision import models as vision_models, pretrained
from app.services.tabular_io import replace_with_retry


BUNDLE_FORMAT = 6
LIBRARIES = ("torch", "transformers", "safetensors", "Pillow")


def _versions() -> dict:
    from importlib import metadata

    out = library_versions()
    for name in LIBRARIES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def save(pipe, *, algorithm: str, label: str, classes: list, metric: str, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    features = pipe.named_steps["features"]
    pipe.steps[0] = ("features", features.servable())
    backbone = pretrained.BACKBONES[features.model_key]
    bundle = {
        "pipeline": pipe, "algorithm": algorithm, "label": label, "problem_type": "classification",
        "target": "label", "classes": classes, "features": [vision_models.IMAGE_COLUMN], "metric": metric,
        "feature_plan": [],
        "input_schema": [{"name": vision_models.IMAGE_COLUMN, "kind": "image", "example": None}],
        "library_versions": _versions(), "bundle_format": BUNDLE_FORMAT,
        "vision": {"backbone": {"key": backbone.key, "repo": backbone.repo, "revision": backbone.revision,
                                "license": backbone.license},
                   **({"fine_tuned": {"sha256": features.sha256, "where": "kaggle"}} if features.weights else {})},
    }
    final = directory / f"{algorithm}.joblib"
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".part")
    os.close(fd)
    joblib.dump(bundle, tmp, compress=3)
    replace_with_retry(Path(tmp), final)
    return final


def require(bundle: dict, frame) -> None:
    """Before predicting: the backbone is here at the same revision, and every value is image bytes."""
    from app.core.errors import BadRequest, Conflict

    backbone = (bundle.get("vision") or {}).get("backbone") or {}
    key = backbone.get("key")
    if key not in pretrained.BACKBONES or not pretrained.available(key):
        raise Conflict(pretrained.missing_reason(key), code="pretrained_model_missing")
    if pretrained.BACKBONES[key].revision != backbone.get("revision"):
        raise Conflict(f"This model was trained with another version of {key}; train it again",
                       code="pretrained_model_changed")
    column = vision_models.IMAGE_COLUMN
    if column not in frame.columns or not all(isinstance(v, (bytes, bytearray)) for v in frame[column]):
        raise BadRequest("Image models take image files: use /predict-image", code="use_predict_image")
