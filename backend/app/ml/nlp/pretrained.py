"""
Pretrained NLP models: which ones, pinned to an exact version, and how to load them offline.

Models are downloaded once by `scripts/download_models.py` into plain folders under
`nlp_model_dir` (real files, no Hugging Face cache, so no symlinks on Windows). At runtime
nothing is downloaded: a model is loaded from its folder, or it is reported as unavailable.
"""

import json
import os
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.core.config import get_settings

# The Hugging Face tokenizer (Rust) keeps its own thread pool. On Windows that pool, once used inside a
# job thread, later crashes native code in the same process (seen in Prophet/polars: access violation).
# Tokenizing is a small part of encoding, so it runs single-threaded. Set before tokenizers is imported.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


MANIFEST = "manifest.json"


@dataclass(frozen=True)
class Embedder:
    key: str
    label: str
    repo: str
    revision: str        # exact commit, so the model never changes silently
    license: str
    languages: str       # "en" or "multi"
    dim: int
    size_mb: int
    files: tuple[str, ...] = ("*.json", "*.txt", "*.model", "model.safetensors", "1_Pooling/*")


@dataclass(frozen=True)
class SpacyModel:
    key: str
    name: str
    version: str
    sha256: str
    license: str
    languages: str
    size_mb: int

    @property
    def url(self) -> str:
        return (f"https://github.com/explosion/spacy-models/releases/download/"
                f"{self.name}-{self.version}/{self.name}-{self.version}-py3-none-any.whl")


EMBEDDERS: dict[str, Embedder] = {e.key: e for e in [
    Embedder("minilm_en", "MiniLM (English)", "sentence-transformers/all-MiniLM-L6-v2",
             "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "apache-2.0", "en", 384, 90),
    Embedder("minilm_multi", "MiniLM (multilingual)", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
             "e8f8c211226b894fcb81acc59f3b34ba3efd5f42", "apache-2.0", "multi", 384, 470),
]}

SPACY_MODELS: dict[str, SpacyModel] = {m.key: m for m in [
    SpacyModel("spacy_en", "en_core_web_sm", "3.8.0",
               "1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85", "MIT", "en", 13),
    SpacyModel("spacy_multi", "xx_ent_wiki_sm", "3.8.0",
               "6f3c4b853852ea9e9d2dc76cc950dddb10a7e4c42d813308caefe6c5e8be2f0a", "MIT", "multi", 11),
]}

_lock = threading.Lock()


def model_dir() -> Path:
    settings = get_settings()
    return Path(settings.nlp_model_dir or settings.storage_root / "model_cache")


def folder(key: str) -> Path:
    return model_dir() / key


def manifest() -> dict:
    path = model_dir() / MANIFEST
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def available(key: str) -> bool:
    """Downloaded, recorded in the manifest at the pinned version, and the folder is there."""
    entry = manifest().get(key)
    if not entry or not folder(key).is_dir():
        return False
    pinned = EMBEDDERS[key].revision if key in EMBEDDERS else SPACY_MODELS[key].version
    return entry.get("version") == pinned


def missing_reason(key: str) -> str:
    return f"pretrained model '{key}' is not installed: run `python -m scripts.download_models`"


def _threads() -> int:
    settings = get_settings()
    return int(os.environ.get("AML_WORKER_CPUS") or settings.worker_cpus or max(1, (os.cpu_count() or 2) - 1))


def spacy_path(key: str) -> Path:
    model = SPACY_MODELS[key]
    return folder(key) / model.name / f"{model.name}-{model.version}"


@lru_cache(maxsize=2)
def load_embedder(key: str):
    """The sentence-transformer, from its folder, on CPU. Never downloads."""
    if not available(key):
        raise FileNotFoundError(missing_reason(key))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from sentence_transformers import SentenceTransformer

    with _lock:
        torch.set_num_threads(_threads())
        return SentenceTransformer(str(folder(key)), device="cpu", local_files_only=True)


@lru_cache(maxsize=2)
def load_spacy(key: str):
    """The spaCy pipeline with only what NER needs."""
    if not available(key):
        raise FileNotFoundError(missing_reason(key))
    import spacy

    with _lock:
        return spacy.load(spacy_path(key), exclude=["parser", "lemmatizer", "attribute_ruler", "tagger",
                                                    "morphologizer", "senter"])
