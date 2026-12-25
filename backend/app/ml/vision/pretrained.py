"""
Pretrained image models (backbones), pinned to an exact commit, loaded offline.

They live next to the NLP models (same folder, same manifest) and are downloaded once by
`scripts/download_models.py`. Only config.json, preprocessor_config.json and
model.safetensors are downloaded: never a pickle file. torchvision is not used (its Windows
build lags behind our torch); models load through transformers, and the preprocessing
(resize, centre crop, normalise) is done here with Pillow + numpy from the model's own
preprocessor_config.json.
"""

import json
import threading
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image

from app.ml.nlp import pretrained as shared


@dataclass(frozen=True)
class Backbone:
    key: str
    label: str
    repo: str
    revision: str        # exact commit, so the model never changes silently
    license: str
    dim: int
    size_mb: int
    seconds_per_100: float   # CPU estimate used by the rules (measured on a 4-core laptop)
    files: tuple[str, ...] = ("config.json", "preprocessor_config.json", "model.safetensors")
    languages: str = "-"


BACKBONES: dict[str, Backbone] = {b.key: b for b in [
    Backbone("dinov2_small", "DINOv2-small (Meta)", "facebook/dinov2-small",
             "ed25f3a31f01632728cabb09d1542f84ab7b0056", "apache-2.0", 384, 88, 6.0),
    Backbone("resnet18", "ResNet-18 (Microsoft)", "microsoft/resnet-18",
             "65a5785d9156231087c481e0c7dd33a5ff6f7e3e", "apache-2.0", 512, 47, 2.5),
]}
DEFAULT = "dinov2_small"

_lock = threading.Lock()


def available(key: str) -> bool:
    entry = shared.manifest().get(key)
    return bool(entry) and shared.folder(key).is_dir() and entry.get("version") == BACKBONES[key].revision


def missing_reason(key: str) -> str:
    return f"pretrained image model '{key}' is not installed: run `python -m scripts.download_models`"


@dataclass(frozen=True)
class Preprocess:
    """What the model expects: shortest edge, centre crop, mean / std (from preprocessor_config.json)."""
    resize: int
    crop: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]

    @classmethod
    def from_config(cls, config: dict) -> "Preprocess":
        size = config.get("size") or {}
        short = int(size.get("shortest_edge") or size.get("height") or 224)
        if config.get("crop_pct"):              # ResNet / ConvNeXt style: resize up, then crop to `short`
            resize, crop = int(round(short / float(config["crop_pct"]))), short
        else:
            crop_size = config.get("crop_size") or {}
            resize, crop = short, int(crop_size.get("height") or short)
        mean = tuple(float(v) for v in config.get("image_mean") or (0.485, 0.456, 0.406))
        std = tuple(float(v) for v in config.get("image_std") or (0.229, 0.224, 0.225))
        return cls(resize=resize, crop=min(crop, resize), mean=mean, std=std)

    def __call__(self, image: Image.Image) -> np.ndarray:
        w, h = image.size
        scale = self.resize / min(w, h)
        image = image.resize((max(self.crop, round(w * scale)), max(self.crop, round(h * scale))),
                             Image.Resampling.BICUBIC)
        w, h = image.size
        left, top = (w - self.crop) // 2, (h - self.crop) // 2
        image = image.crop((left, top, left + self.crop, top + self.crop))
        array = np.asarray(image, dtype=np.float32) / 255.0
        array = (array - np.asarray(self.mean, np.float32)) / np.asarray(self.std, np.float32)
        return array.transpose(2, 0, 1)        # channels first


@lru_cache(maxsize=2)
def load(key: str):
    """(model, preprocess), on CPU, in eval mode. Never downloads."""
    if not available(key):
        raise FileNotFoundError(missing_reason(key))
    import os

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from transformers import AutoModel

    folder = shared.folder(key)
    config = json.loads((folder / "preprocessor_config.json").read_text(encoding="utf-8"))
    with _lock:
        torch.set_num_threads(shared._threads())
        model = AutoModel.from_pretrained(str(folder), local_files_only=True, use_safetensors=True)
    model.eval()
    return model, Preprocess.from_config(config)


def features(model, pixels) -> "np.ndarray":
    """One vector per image: the pooled output (CLS token for ViT-style, global pool for CNNs)."""
    import torch

    with torch.inference_mode():
        out = model(pixel_values=pixels)
        pooled = getattr(out, "pooler_output", None)
        if pooled is None:
            pooled = out.last_hidden_state[:, 0]
        return pooled.reshape(pooled.shape[0], -1).float().numpy()


# --- a backbone fine-tuned on a remote GPU (Phase 7e2) ------------------------------------------

class WeightsRejected(Exception):
    pass


_tuned: dict[tuple[str, str], tuple] = {}
_TUNED_MAX = 2


def weights_sha256(blob: bytes) -> str:
    import hashlib

    return hashlib.sha256(blob).hexdigest()


def check_state(model, state: dict) -> None:
    """Every name and shape of the server's own model, finite values: else WeightsRejected."""
    import torch

    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    if set(state) != set(expected):
        missing, extra = sorted(set(expected) - set(state))[:5], sorted(set(state) - set(expected))[:5]
        raise WeightsRejected(f"the weights do not match the model (missing {missing}, unexpected {extra})")
    for key, shape in expected.items():
        if tuple(state[key].shape) != shape:
            raise WeightsRejected(f"'{key}' has shape {tuple(state[key].shape)}, the model needs {shape}")
        if state[key].is_floating_point() and not torch.isfinite(state[key]).all():
            raise WeightsRejected(f"'{key}' contains NaN or infinite values")


def load_tuned(key: str, blob: bytes, sha256: str):
    """(model, preprocess): the server's pinned copy of `key` with fine-tuned weights (safetensors
    bytes, hash checked, strict). Never a pickle; the architecture is always ours."""
    import copy

    from safetensors.torch import load as load_bytes

    if weights_sha256(blob) != sha256:
        raise WeightsRejected("the fine-tuned weights changed since training")
    with _lock:
        cached = _tuned.get((key, sha256))
    if cached is not None:
        return cached
    base, prep = load(key)
    try:
        state = load_bytes(blob)
    except Exception as exc:  # noqa: BLE001 - not a safetensors file
        raise WeightsRejected(f"the result file is not valid weights ({type(exc).__name__})")
    model = copy.deepcopy(base)
    check_state(model, state)
    model.load_state_dict(state, strict=True)
    model.eval()
    with _lock:
        if len(_tuned) >= _TUNED_MAX:
            _tuned.pop(next(iter(_tuned)))
        _tuned[(key, sha256)] = (model, prep)
    return model, prep


def dim_of(key: str) -> int:
    """The width of the pooled vector, read from the installed model's own config.json."""
    config = json.loads((shared.folder(key) / "config.json").read_text(encoding="utf-8"))
    return int(config.get("hidden_size") or (config.get("hidden_sizes") or [BACKBONES[key].dim])[-1])
