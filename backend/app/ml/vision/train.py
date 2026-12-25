"""
Image training data and the image trainer.

Leakage guard: the same picture (exact copy, or a near copy: cosine >= NEAR_DUPLICATE on the
backbone features) forms one *group*. The hidden test split and every CV fold are made by
group, so two copies of one picture never sit on both sides of a split.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedGroupKFold

from app.ml.data import TEST_SIZE, TrainingData
from app.ml.train import Trainer
from app.ml.vision import models as vision_models


MIN_PER_CLASS = 5
MIN_IMAGES = 20
NEAR_DUPLICATE = 0.98
MAX_NEAR_GROUP = 10        # a burst of near copies is small; a longer chain (A~B~C~...) is not one picture
SIMILARITY_CHUNK = 1_024


@dataclass
class VisionTrainingData(TrainingData):
    groups_train: np.ndarray | None = None
    rows_train: list[int] = field(default_factory=list)     # manifest rows (for thumbnails)
    rows_test: list[int] = field(default_factory=list)
    root: str | None = None


def duplicate_groups(sha256: list[str], vectors: np.ndarray | None = None, threshold: float | None = None,
                     max_group: int = MAX_NEAR_GROUP) -> tuple[np.ndarray, list[tuple[int, int, float]]]:
    """Group id per image (exact copies and near copies share one) and the near-copy pairs used.

    Near copies join a group only while it stays at most `max_group` images: very similar but
    different pictures (one product shot many times) must not merge a whole class into one group.
    """
    threshold = NEAR_DUPLICATE if threshold is None else threshold
    n = len(sha256)
    parent = list(range(n))
    size = [1] * n

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int, limit: int | None = None) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        if limit is not None and size[ra] + size[rb] > limit:
            return False
        low, high = min(ra, rb), max(ra, rb)
        parent[high] = low
        size[low] += size[high]
        return True

    first: dict[str, int] = {}
    for i, digest in enumerate(sha256):
        if digest in first:
            union(first[digest], i)
        else:
            first[digest] = i
    pairs: list[tuple[int, int, float]] = []
    if vectors is not None and n > 1:
        for start in range(0, n, SIMILARITY_CHUNK):
            block = vectors[start:start + SIMILARITY_CHUNK] @ vectors.T
            rows, cols = np.nonzero(block >= threshold)
            order = np.argsort(-block[rows, cols])                 # closest pairs first
            for r, c in zip(rows[order], cols[order]):
                i, j = start + int(r), int(c)
                if i < j and sha256[i] != sha256[j] and union(i, j, max_group):
                    pairs.append((i, j, round(float(block[r, c]), 4)))
    return np.array([find(i) for i in range(n)]), pairs


def _holdout(y: np.ndarray, groups: np.ndarray, seed: int, test_size: float) -> tuple[np.ndarray, np.ndarray]:
    """By group always; stratified when every class has enough groups for it."""
    folds = max(2, round(1 / test_size))
    per_class = pd.Series(groups).groupby(y).nunique()
    if per_class.min() >= folds:
        splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        return next(splitter.split(np.zeros(len(y)), y, groups))
    if len(set(groups.tolist())) < 2:
        raise ValueError("All images look like copies of one picture: there is nothing to test on")
    return next(GroupShuffleSplit(1, test_size=test_size, random_state=seed).split(np.zeros(len(y)), y, groups))


def make_data(frame: pd.DataFrame, *, target: str, groups: np.ndarray, root: Path, seed: int,
              test_size: float = TEST_SIZE, test_mask: np.ndarray | None = None) -> VisionTrainingData:
    """frame: the prepared manifest (image = storage key, absolute paths are built from root).
    test_mask (Phase 7e3): the dataset's own test images are the hidden test; a training image in
    the same duplicate group as a test image is dropped (the test never changes)."""
    notes: list[str] = []
    labels = frame[target].astype(str)
    counts = labels.value_counts()
    rare = counts[counts < MIN_PER_CLASS].index.tolist()
    keep = ~labels.isin(rare)
    if rare:
        notes.append(f"{len(rare)} class(es) with fewer than {MIN_PER_CLASS} images were left out: "
                     + ", ".join(map(str, rare[:5])))
    frame, labels, groups = frame[keep], labels[keep], groups[keep.to_numpy()]
    if test_mask is not None:
        test_mask = np.asarray(test_mask, dtype=bool)[keep.to_numpy()]
    classes = sorted(labels.unique().tolist())
    if len(classes) < 2:
        raise ValueError(f"At least two classes with {MIN_PER_CLASS} or more images each are needed")
    if len(frame) < MIN_IMAGES:
        raise ValueError(f"At least {MIN_IMAGES} labelled images are needed, found {len(frame)}")
    y = labels.map({c: i for i, c in enumerate(classes)}).astype(int).to_numpy()
    if test_mask is None:
        train, test = _holdout(y, groups, seed, test_size)
    else:
        test = np.flatnonzero(test_mask)
        near_test = np.isin(groups, groups[test]) & ~test_mask
        train = np.flatnonzero(~test_mask & ~near_test)
        if near_test.any():
            notes.append(f"{int(near_test.sum())} training image(s) look like a test image and were left out")
        if not len(test) or not len(train):
            raise ValueError("The dataset's own test split leaves nothing to train or to test on")
        missing = sorted(set(classes) - {classes[i] for i in y[train]})
        if missing:
            raise ValueError("No training image is left for: " + ", ".join(missing[:5]))
        notes.append(f"Hidden test = the dataset's own test split ({len(test):,} images)")
    paths = np.array([str(root / key) for key in frame["image"]])
    rows = frame.index.to_numpy()
    X = lambda idx: pd.DataFrame({vision_models.IMAGE_COLUMN: paths[idx]})  # noqa: E731
    shared = int(len(set(groups[train]) & set(groups[test])))
    if shared:
        raise AssertionError("a duplicate group is on both sides of the split")  # never: the split is by group
    return VisionTrainingData(
        problem_type="classification", target=target, X_train=X(train), y_train=pd.Series(y[train]),
        X_test=X(test), y_test=pd.Series(y[test]), classes=classes, numeric=[], categorical={}, notes=notes,
        seed=seed, groups_train=groups[train], rows_train=[int(r) for r in rows[train]],
        rows_test=[int(r) for r in rows[test]], root=str(root))


class VisionTrainer(Trainer):
    registry = vision_models.ALGORITHMS

    def __init__(self, data: VisionTrainingData, plan, n_jobs: int, on_event, on_result, should_stop,
                 cache_files: dict[str, str] | None = None):
        super().__init__(data, None, plan, n_jobs, on_event, on_result, should_stop)
        self.cache_files = cache_files or {}
        self.remote: dict[str, tuple[bytes, str]] = {}    # Phase 7e2: algorithm -> (weights, sha256)

    def cache_for(self, algorithm: str) -> str | None:
        """The frozen backbone's cache file, or a file of its own for a fine-tuned backbone."""
        backbone = self.registry[algorithm].backbone
        frozen = self.cache_files.get(backbone)
        if algorithm not in self.remote or frozen is None:
            return frozen
        # short name: run folders are deep and Windows paths stop at 260 characters
        return str(Path(frozen).with_name(f"emb_{backbone}_t{self.remote[algorithm][1][:8]}.npz"))

    def _pipeline(self, algorithm: str, params: dict):
        weights, digest = self.remote.get(algorithm, (None, None))
        return vision_models.build(algorithm, params, seed=self.data.seed, n_jobs=self.n_jobs,
                                   cache_file=self.cache_for(algorithm), root=self.data.root, weights=weights,
                                   sha256=digest)

    def _splits(self):
        """Folds by duplicate group (stratified when every class has enough groups)."""
        groups = self.data.groups_train
        folds = self.plan.folds
        per_class = pd.Series(groups).groupby(self.y.to_numpy()).nunique()
        if per_class.min() >= folds:
            splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=self.data.seed)
            return list(splitter.split(self.X, self.y, groups))
        return list(GroupKFold(folds).split(self.X, self.y, groups))
