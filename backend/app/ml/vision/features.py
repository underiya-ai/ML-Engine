"""
Image embeddings from a frozen pretrained backbone, with a cache, and the sklearn step that
turns an image column into those vectors.

Vectors are cached per (model, sha256 of the image bytes): CV folds, Optuna trials and the
final fit embed every image once. A run also writes the cache to a file, so a resumed run
does not embed again. No DataLoader (Windows spawns processes for workers): images are read
and batched in the job's own thread.

A saved model only accepts image bytes. File paths are accepted only while training
(`allow_paths=True`, and only paths under the given root), so a prediction request can
never make the server read a file of its choosing.
"""

import hashlib
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from app.jobs.signals import JobStopped
from app.ml.vision import images, pretrained


BATCH = 32
CHUNK = 256
MEMORY_LIMIT = 200_000

_memory: dict[tuple[str, str], np.ndarray] = {}
_memory_lock = threading.Lock()


def _bytes(source, root: Path | None) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if root is None:
        raise images.BadImage("send the image itself, not a file path")
    path = Path(str(source)).resolve()
    if not path.is_relative_to(root.resolve()):
        raise images.BadImage("the image is outside the dataset")
    return path.read_bytes()


def ident(model_key: str, sha256: str | None = None) -> str:
    """The cache identity: a fine-tuned backbone never shares vectors with the frozen one."""
    return f"{model_key}@{sha256[:16]}" if sha256 else model_key


def _encode(model_key: str, blobs: list[bytes], tuned: tuple[bytes, str] | None = None) -> np.ndarray:
    import torch

    model, prep = pretrained.load_tuned(model_key, *tuned) if tuned else pretrained.load(model_key)
    out = []
    for start in range(0, len(blobs), BATCH):
        batch = np.stack([prep(images.open_rgb(b)) for b in blobs[start:start + BATCH]])
        out.append(pretrained.features(model, torch.from_numpy(batch)))
    vectors = np.vstack(out).astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def embed(sources: list, model_key: str, cache_file: Path | None = None, root: Path | None = None,
          tuned: tuple[bytes, str] | None = None) -> np.ndarray:
    """One unit-length vector per image (in order), from memory / the cache file when already computed.
    tuned = (safetensors bytes, sha256) of a fine-tuned backbone (Phase 7e2), else the frozen one."""
    blobs = [_bytes(s, root) for s in sources]
    keys = [hashlib.sha256(b).hexdigest() for b in blobs]
    name = ident(model_key, tuned[1] if tuned else None)
    if cache_file is not None and Path(cache_file).exists():
        _load_cache(Path(cache_file), name)
    with _memory_lock:
        missing = sorted({k for k in keys if (name, k) not in _memory})
    if missing:
        by_key = dict(zip(keys, blobs))
        vectors = _encode(model_key, [by_key[k] for k in missing], tuned)
        with _memory_lock:
            if len(_memory) + len(missing) > MEMORY_LIMIT:
                _memory.clear()
            _memory.update({(name, k): v for k, v in zip(missing, vectors)})
        if cache_file is not None:
            _save_cache(Path(cache_file), name, missing, vectors)
    with _memory_lock:
        if not keys:
            return np.zeros((0, 1), np.float32)
        return np.vstack([_memory[(name, k)] for k in keys])


def _load_cache(path: Path, model_key: str) -> None:
    try:
        with np.load(path, allow_pickle=False) as data:     # closed at once: Windows locks open files
            keys, vectors, model = data["keys"], data["vectors"], str(data["model"])
    except (OSError, ValueError, KeyError):
        return
    if model != model_key:                 # a file of another backbone is never mixed in
        return
    with _memory_lock:
        for k, v in zip(keys, vectors):
            _memory.setdefault((model_key, str(k)), v)


def _save_cache(path: Path, model_key: str, keys: list[str], vectors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    old_keys, old_vectors = np.array([], dtype="<U64"), np.zeros((0, vectors.shape[1]), np.float32)
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as data:
                if str(data["model"]) == model_key:
                    old_keys, old_vectors = data["keys"], data["vectors"]
        except (OSError, ValueError, KeyError):
            pass
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, keys=np.concatenate([old_keys, np.asarray(keys, dtype="<U64")]),
             vectors=np.vstack([old_vectors, vectors]), model=np.asarray(model_key))
    tmp.replace(path)


def cache_file(output_dir, model_key: str) -> Path:
    return Path(output_dir) / f"image_embeddings_{model_key}.npz"


def precompute(paths: list[str], model_key: str, cache: Path, root: Path, on_event: Callable[..., None],
               should_stop: Callable[[], str | None], tuned: tuple[bytes, str] | None = None) -> float:
    """Embed every image once, in chunks, stoppable, with a real count in the run log."""
    started = time.perf_counter()
    label = pretrained.BACKBONES[model_key].label if model_key in pretrained.BACKBONES else model_key
    label = f"{label} (fine-tuned)" if tuned else label
    for start in range(0, len(paths), CHUNK):
        reason = should_stop()
        if reason:
            raise JobStopped(reason)
        embed(paths[start:start + CHUNK], model_key, cache, root, tuned)
        done = min(start + CHUNK, len(paths))
        on_event(f"{label}: {done:,} / {len(paths):,} images", level="progress",
                 data={"embedded": done, "total": len(paths), "model": model_key})
    return time.perf_counter() - started


class ImageEmbedding(BaseEstimator, TransformerMixin):
    """The image column -> backbone vectors (nothing is learned here). With `weights` (safetensors
    bytes) and `sha256`, the backbone fine-tuned on a remote GPU (Phase 7e2) is used instead."""

    def __init__(self, column: str = "image", model_key: str = pretrained.DEFAULT, cache_file: str | None = None,
                 root: str | None = None, weights: bytes | None = None, sha256: str | None = None):
        self.column, self.model_key, self.cache_file, self.root = column, model_key, cache_file, root
        self.weights, self.sha256 = weights, sha256

    def fit(self, X, y=None):
        return self

    def _tuned(self):
        if self.weights is None:
            return None
        if not self.sha256:
            raise pretrained.WeightsRejected("fine-tuned weights without their sha256")
        return bytes(self.weights), self.sha256

    def transform(self, X):
        values = X[self.column].tolist() if hasattr(X, "columns") else list(X)
        return embed(values, self.model_key, Path(self.cache_file) if self.cache_file else None,
                     Path(self.root) if self.root else None, self._tuned())

    def servable(self) -> "ImageEmbedding":
        """For the registry: bytes only, no run-local cache file, no dataset folder (weights kept)."""
        return ImageEmbedding(self.column, self.model_key, weights=self.weights, sha256=self.sha256)
