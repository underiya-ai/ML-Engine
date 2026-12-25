"""
Text training data and the text trainer.

TextTrainer is the shared Phase 5 Trainer (CV, Optuna successive halving, time budget, stop)
with the text registry and a text pipeline per candidate; nothing about training is copied.
"""

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from app.jobs.signals import JobStopped
from app.ml.data import TEST_SIZE, TrainingData
from app.ml.nlp import featurize, models as text_models
from app.ml.nlp.text import join_columns
from app.ml.train import Trainer


MIN_ROWS = 30
MIN_PER_CLASS = 2
PRECOMPUTE_CHUNK = 2_000


@dataclass
class TextTrainingData(TrainingData):
    text_columns: list[str] = field(default_factory=list)
    embed_key: str = "minilm_en"
    prep: dict = field(default_factory=dict)
    texts_train: pd.Series | None = None
    texts_test: pd.Series | None = None


def coerce(frame: pd.DataFrame, text_columns: list[str], numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    X = pd.DataFrame(index=frame.index)
    for c in text_columns:
        X[c] = frame[c].where(frame[c].notna(), "").astype(str)
    for c in numeric:
        X[c] = pd.to_numeric(frame[c], errors="coerce").astype("float64")
    for c in categorical:
        X[c] = frame[c].astype(object).where(frame[c].notna(), None)
    return X


def make_data(frame: pd.DataFrame, *, problem: str, target: str, text_columns: list[str], numeric: list[str],
              categorical: list[str], embed_key: str, prep: dict, seed: int,
              test_size: float = TEST_SIZE) -> TextTrainingData:
    notes: list[str] = []
    y_raw = frame[target]
    keep = y_raw.notna()
    if (~keep).any():
        notes.append(f"{int((~keep).sum()):,} row(s) without a {target} value were left out")
    frame, y_raw = frame[keep], y_raw[keep]
    classes = None
    if problem == "classification":
        labels = y_raw.astype(str)
        counts = labels.value_counts()
        rare = counts[counts < MIN_PER_CLASS].index.tolist()
        if rare:
            notes.append(f"{len(rare)} class(es) with fewer than {MIN_PER_CLASS} rows were left out: "
                         + ", ".join(map(str, rare[:5])))
            mask = ~labels.isin(rare)
            frame, labels = frame[mask], labels[mask]
        classes = sorted(labels.unique().tolist())
        if len(classes) < 2:
            raise ValueError("At least two classes with two or more rows each are needed")
        y = labels.map({c: i for i, c in enumerate(classes)}).astype(int)
    else:
        y = pd.to_numeric(y_raw, errors="coerce")
        bad = y.isna()
        if bad.any():
            notes.append(f"{int(bad.sum()):,} row(s) with a non-numeric {target} were left out")
            frame, y = frame[~bad], y[~bad]
    if len(frame) < MIN_ROWS:
        raise ValueError(f"At least {MIN_ROWS} labelled rows are needed, found {len(frame)}")
    X = coerce(frame, text_columns, numeric, categorical)
    stratify = y if problem == "classification" and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed,
                                                        stratify=stratify)
    X_train, X_test = X_train.reset_index(drop=True), X_test.reset_index(drop=True)
    y_train, y_test = y_train.reset_index(drop=True), y_test.reset_index(drop=True)
    return TextTrainingData(
        problem_type=problem, target=target, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
        classes=classes, numeric=numeric, categorical={c: "onehot" for c in categorical}, notes=notes, seed=seed,
        text_columns=text_columns, embed_key=embed_key, prep=prep,
        texts_train=join_columns(X_train, text_columns), texts_test=join_columns(X_test, text_columns))


def precompute(texts: list[str], embed_key: str, cache_file, on_event: Callable[..., None],
               should_stop: Callable[[], str | None]) -> float:
    """Embed every text once (in chunks, stoppable) so CV folds and trials hit the cache."""
    started = time.perf_counter()
    unique = list(dict.fromkeys(texts))
    for start in range(0, len(unique), PRECOMPUTE_CHUNK):
        reason = should_stop()
        if reason:
            raise JobStopped(reason)
        featurize.embed(unique[start:start + PRECOMPUTE_CHUNK], embed_key, cache_file)
        done = min(start + PRECOMPUTE_CHUNK, len(unique))
        on_event(f"Embedding texts: {done:,} / {len(unique):,}", level="progress",
                 data={"embedded": done, "total": len(unique)})
    return time.perf_counter() - started


class TextTrainer(Trainer):
    registry = text_models.ALGORITHMS

    def __init__(self, data: TextTrainingData, plan, n_jobs: int, on_event, on_result, should_stop,
                 cache_file: str | None = None):
        super().__init__(data, None, plan, n_jobs, on_event, on_result, should_stop)
        self.cache_file = cache_file
        self.remote: dict[str, dict] = {}   # algorithm -> fine-tuned weights from a remote GPU (Phase 7R2)
        # one fine-tuning fit may use a fair share of the budget: folds + final fit + evaluation
        self.setfit_seconds = max(30.0, min(featurize.SETFIT_MAX_SECONDS, plan.budget_seconds / (plan.folds + 2)))

    def _pipeline(self, algorithm: str, params: dict):
        d: TextTrainingData = self.data
        pipe = text_models.build(algorithm, params, problem=self.problem, text_columns=d.text_columns,
                                 numeric=d.numeric, categorical=list(d.categorical), prep=d.prep,
                                 embed_key=d.embed_key, seed=d.seed, n_jobs=self.n_jobs,
                                 n_classes=self.n_classes or 0, cache_file=self.cache_file, with_cleaner=False)
        if self.registry[algorithm].representation == "setfit":
            pipe.set_params(features__text__max_seconds=self.setfit_seconds)
        if algorithm in self.remote:
            r = self.remote[algorithm]
            pipe.set_params(features__text=featurize.RemoteSetFitText(
                d.text_columns, model_key=d.embed_key, weights=r["path"], sha256=r["sha256"], steps=r.get("steps"),
                pairs=r.get("pairs"), epochs=r.get("epochs")))
        return pipe


def class_balance(y: pd.Series, classes: list) -> dict:
    counts = np.bincount(y.to_numpy(), minlength=len(classes))
    return {str(c): int(n) for c, n in zip(classes, counts)}
