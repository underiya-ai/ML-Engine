"""
Text -> numbers, as scikit-learn transformers so they sit inside the model pipeline.

- TfidfText: word 1-2 grams (+ optional char 3-5 grams), sparse.
- EmbeddingText: a frozen pretrained sentence model. It never learns from the labels, so a
  vector depends only on the text: vectors are cached by text hash (memory, and a .npy file per
  run), and CV folds / Optuna trials / retries reuse them instead of re-encoding.
- SetFitText: SetFit-style fine-tuning without the setfit package: contrastive pairs (same
  label = similar, different label = not), cosine-similarity loss, one short pass, then the
  tuned model encodes. It learns from the labels, so it is fitted inside each CV fold.
"""

import copy
import hashlib
import math
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer

from app.ml.nlp import pretrained
from app.ml.nlp.text import join_columns


BATCH = 64
MAX_TOKENS = 256
SETFIT_PAIRS_PER_TEXT = 8
SETFIT_MAX_PAIRS = 6_000
SETFIT_BATCH = 16
SETFIT_LR = 2e-5
SETFIT_MAX_SECONDS = 600

_memory: dict[tuple[str, str], np.ndarray] = {}
_memory_lock = threading.Lock()
MEMORY_LIMIT = 300_000  # vectors kept in memory (384 floats each, ~0.5 GB at the limit)


def text_hash(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


class TfidfText(BaseEstimator, TransformerMixin):
    def __init__(self, columns: list[str], ngram_max: int = 2, min_df: int = 2, max_features: int = 50_000,
                 char_ngrams: bool = False, sublinear_tf: bool = True):
        self.columns = columns
        self.ngram_max = ngram_max
        self.min_df = min_df
        self.max_features = max_features
        self.char_ngrams = char_ngrams
        self.sublinear_tf = sublinear_tf

    def _min_df(self, n_rows: int) -> int:
        return max(1, min(self.min_df, n_rows // 10 or 1))

    def fit(self, X, y=None):
        text = join_columns(X, self.columns)
        self.words_ = TfidfVectorizer(ngram_range=(1, self.ngram_max), min_df=self._min_df(len(text)),
                                      max_features=self.max_features, sublinear_tf=self.sublinear_tf,
                                      lowercase=True, token_pattern=r"(?u)<\w+>|\b\w\w+\b", dtype=np.float32)
        self.words_.fit(text)
        self.chars_ = None
        if self.char_ngrams:
            self.chars_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=self._min_df(len(text)),
                                          max_features=self.max_features, sublinear_tf=self.sublinear_tf,
                                          lowercase=True, dtype=np.float32)
            self.chars_.fit(text)
        return self

    def transform(self, X):
        text = join_columns(X, self.columns)
        parts = [self.words_.transform(text)]
        if self.chars_ is not None:
            parts.append(self.chars_.transform(text))
        return sparse.hstack(parts, format="csr") if len(parts) > 1 else parts[0]

    def get_feature_names_out(self, input_features=None):
        names = [f"word:{w}" for w in self.words_.get_feature_names_out()]
        if self.chars_ is not None:
            names += [f"char:{c}" for c in self.chars_.get_feature_names_out()]
        return np.asarray(names, dtype=object)


def _encode(model, texts: list[str]) -> np.ndarray:
    model.max_seq_length = min(getattr(model, "max_seq_length", MAX_TOKENS) or MAX_TOKENS, MAX_TOKENS)
    return model.encode(texts, batch_size=BATCH, convert_to_numpy=True, normalize_embeddings=True,
                        show_progress_bar=False).astype(np.float32)


def embed(texts: list[str], model_key: str, cache_file: Path | None = None) -> np.ndarray:
    """Vectors for texts, from memory / the run's cache file when already computed."""
    keys = [text_hash(t) for t in texts]
    if cache_file is not None and cache_file.exists():
        _load_cache(cache_file, model_key)
    with _memory_lock:
        missing = sorted({k for k in keys if (model_key, k) not in _memory})
    if missing:
        by_key = dict(zip(keys, texts))
        vectors = _encode(pretrained.load_embedder(model_key), [by_key[k] for k in missing])
        with _memory_lock:
            if len(_memory) + len(missing) > MEMORY_LIMIT:
                _memory.clear()
            _memory.update({(model_key, k): v for k, v in zip(missing, vectors)})
        if cache_file is not None:
            _save_cache(cache_file, model_key, missing, vectors)
    with _memory_lock:
        return np.vstack([_memory[(model_key, k)] for k in keys]) if keys else np.zeros((0, 384), np.float32)


def _load_cache(path: Path, model_key: str) -> None:
    try:
        with np.load(path, allow_pickle=False) as data:     # closed at once: Windows locks open files
            keys, vectors = data["keys"], data["vectors"]
    except (OSError, ValueError, KeyError):
        return
    with _memory_lock:
        for k, v in zip(keys, vectors):
            _memory.setdefault((model_key, str(k)), v)


def _save_cache(path: Path, model_key: str, keys: list[str], vectors: np.ndarray) -> None:
    """Append-by-rewrite; small enough (keys + float32) and only written when new texts appear."""
    path.parent.mkdir(parents=True, exist_ok=True)
    old_keys, old_vectors = np.array([], dtype="<U32"), np.zeros((0, vectors.shape[1]), np.float32)
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as data:
                old_keys, old_vectors = data["keys"], data["vectors"]
        except (OSError, ValueError, KeyError):
            pass
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, keys=np.concatenate([old_keys, np.asarray(keys, dtype="<U32")]),
             vectors=np.vstack([old_vectors, vectors]))
    tmp.replace(path)


class EmbeddingText(BaseEstimator, TransformerMixin):
    """Frozen sentence embeddings. Holds only the model key; the model loads from its folder."""

    def __init__(self, columns: list[str], model_key: str = "minilm_en", cache_file: str | None = None):
        self.columns = columns
        self.model_key = model_key
        self.cache_file = cache_file

    def fit(self, X, y=None):
        self.revision_ = pretrained.EMBEDDERS[self.model_key].revision
        return self

    def transform(self, X):
        texts = join_columns(X, self.columns).tolist()
        return embed(texts, self.model_key, Path(self.cache_file) if self.cache_file else None)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"emb_{i}" for i in range(pretrained.EMBEDDERS[self.model_key].dim)], dtype=object)


def contrastive_pairs(labels: np.ndarray, seed: int, per_text: int = SETFIT_PAIRS_PER_TEXT,
                      max_pairs: int = SETFIT_MAX_PAIRS) -> list[tuple[int, int, float]]:
    """(i, j, 1.0 same label | 0.0 different label), balanced, capped."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    groups = {c: np.flatnonzero(labels == c) for c in np.unique(labels)}
    n = len(labels)
    budget = min(max_pairs, max(n * per_text, 2))
    pairs: list[tuple[int, int, float]] = []
    order = rng.permutation(n)
    while len(pairs) < budget:
        for i in order:
            same = groups[labels[i]]
            if len(same) > 1:
                j = int(rng.choice(same))
                if j != i:
                    pairs.append((int(i), j, 1.0))
            others = np.flatnonzero(labels != labels[i])
            if len(others):
                pairs.append((int(i), int(rng.choice(others)), 0.0))
            if len(pairs) >= budget:
                break
        if len(groups) < 2 and len(pairs) == 0:
            break
    return pairs[:budget]


class SetFitText(BaseEstimator, TransformerMixin):
    """Fine-tunes a copy of the pretrained model on the training labels, then encodes with it."""

    def __init__(self, columns: list[str], model_key: str = "minilm_en", seed: int = 0,
                 max_seconds: float = SETFIT_MAX_SECONDS, lr: float = SETFIT_LR,
                 pairs_per_text: int = SETFIT_PAIRS_PER_TEXT, max_pairs: int = SETFIT_MAX_PAIRS,
                 batch: int = SETFIT_BATCH):
        self.columns = columns
        self.model_key = model_key
        self.seed = seed
        self.max_seconds = max_seconds
        self.lr = lr
        self.pairs_per_text = pairs_per_text
        self.max_pairs = max_pairs
        self.batch = batch

    def fit(self, X, y=None):
        if y is None:
            raise ValueError("Fine-tuning needs labels")
        import torch
        from torch.nn import functional as F

        torch.manual_seed(self.seed)
        texts = join_columns(X, self.columns).tolist()
        model = copy.deepcopy(pretrained.load_embedder(self.model_key))
        model.max_seq_length = MAX_TOKENS
        pairs = contrastive_pairs(np.asarray(y), self.seed, int(self.pairs_per_text), int(self.max_pairs))
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(self.lr))
        size = int(self.batch)
        model.train()
        started, steps = time.monotonic(), 0
        for start in range(0, len(pairs), size):
            if time.monotonic() - started > self.max_seconds:
                break
            batch = pairs[start:start + size]
            a = model(model.preprocess([texts[i] for i, _, _ in batch]))["sentence_embedding"]
            b = model(model.preprocess([texts[j] for _, j, _ in batch]))["sentence_embedding"]
            target = torch.tensor([s for _, _, s in batch], dtype=torch.float32)
            loss = F.mse_loss(F.cosine_similarity(a, b), target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            steps += 1
        model.eval()
        self.model_ = model
        self.steps_ = steps
        self.pairs_ = len(pairs)
        self.epochs_ = round(steps * size / max(len(pairs), 1), 3)
        return self

    def transform(self, X):
        return _encode(self.model_, join_columns(X, self.columns).tolist())

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"tuned_{i}" for i in range(pretrained.EMBEDDERS[self.model_key].dim)], dtype=object)


class RemoteSetFitText(SetFitText):
    """A model fine-tuned on a remote GPU (Phase 7R2): fit() loads the downloaded weights into the
    server's own copy of the pinned model (hash checked) and never fine-tunes again."""

    def __init__(self, columns: list[str], model_key: str = "minilm_en", weights: str | None = None,
                 sha256: str | None = None, steps: int | None = None, pairs: int | None = None,
                 epochs: float | None = None, max_seconds: float = SETFIT_MAX_SECONDS):
        self.columns = columns
        self.model_key = model_key
        self.weights = weights
        self.sha256 = sha256
        self.steps = steps
        self.pairs = pairs
        self.epochs = epochs
        self.max_seconds = max_seconds       # kept so the trainer's set_params works; unused

    def fit(self, X, y=None):
        from app.ml.graph.remote import sha256 as file_hash
        from app.ml.nlp import remote

        path = Path(self.weights or "")
        if not path.is_file():
            raise remote.WeightsRejected("the downloaded weights are missing; retry the training step")
        if file_hash(path) != self.sha256:
            raise remote.WeightsRejected("the downloaded weights changed since training")
        self.model_ = remote.load_finetuned(self.model_key, path)
        self.revision_ = pretrained.EMBEDDERS[self.model_key].revision
        self.steps_, self.pairs_, self.epochs_ = self.steps, self.pairs, self.epochs
        return self


def setfit_seconds(rows: int) -> float:
    """Rough CPU time of one fine-tuning fit (measured: ~0.2 s per batch of 16 pairs) plus encoding."""
    pairs = min(SETFIT_MAX_PAIRS, rows * SETFIT_PAIRS_PER_TEXT)
    return math.ceil(pairs / SETFIT_BATCH) * 0.4 + rows / 120
