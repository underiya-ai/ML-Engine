"""Shared helpers of the Vision agents: approved choices, the manifests, paths and caches."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from app.agents.tabular.context import output
from app.ml.vision import features as F
from app.services.storage import get_storage
from app.services.tabular_io import read_table


PREPARED_STAGE = "images_prepared"
CLUSTERS_STAGE = "images_clusters"
FEATURES = "vision_features"          # artifacts entry without "path": never registered as a dataset version
SOURCE_ROW = "source_row"             # row of the run's input manifest (thumbnails use it)
MIN_PER_CLASS = 5
SMALL_SIDE = 32
LARGE_SIDE = 1024                     # Phase 7e3: longer than this, the prepare plan suggests shrinking
PREPARE_DEFAULTS = {"drop_augmented": False, "max_side": None, "test_split": "own"}


def _approved(state, kind: str) -> dict:
    approved = state.approved.get(kind)
    if approved is None:
        raise RuntimeError(f"No approved {kind}: this step cannot run")
    return approved["actions"]


def choice(state) -> dict:
    return _approved(state, "vision_review")


def training_plan(state) -> dict:
    return _approved(state, "vision_training_plan")


def prepare_plan(state) -> dict:
    """The approved image preparation (Phase 7e3); a run started before it keeps the old behaviour."""
    approved = state.approved.get("vision_prepare_plan")
    return {**PREPARE_DEFAULTS, **(approved["actions"] if approved else {})}


def n_jobs() -> int:
    return int(os.environ.get("AML_WORKER_CPUS") or max(1, (os.cpu_count() or 2) - 1))


def storage_root() -> Path:
    return Path(get_storage().path("")).resolve()


def load_manifest(state) -> pd.DataFrame:
    frame = read_table(state.file_path, encoding=state.file_encoding)
    if "image" not in frame.columns or "sha256" not in frame.columns:
        raise ValueError("This dataset is not an image dataset (upload a ZIP of images)")
    if "split" not in frame.columns:          # uploaded before Phase 7e3
        frame["split"] = None
    if "augmented" not in frame.columns:
        frame["augmented"] = False
    frame["augmented"] = frame["augmented"].fillna(False).astype(bool)
    return frame


def load_prepared(state) -> pd.DataFrame:
    artifact = state.artifacts.get(PREPARED_STAGE)
    if artifact is None:
        raise RuntimeError("The prepared image version is missing: run the preparation first")
    return read_table(artifact["path"])


def cache_file(state, backbone: str) -> str:
    return str(F.cache_file(state.output_dir, backbone))


def groups_file(state) -> Path:
    return Path(state.output_dir) / "duplicate_groups.npy"


def load_groups(state) -> np.ndarray:
    return np.load(groups_file(state), allow_pickle=False)


def features_report(state) -> dict:
    return (state.artifacts.get(FEATURES) or {}).get("report") or {}


def main_backbone(state) -> str:
    """The backbone used for duplicates and groups: the first approved one."""
    return choice(state)["backbones"][0]


def image_source(state) -> dict:
    """Where the UI fetches thumbnails: the run's input version (rows = its manifest rows)."""
    import uuid

    from app.db.session import get_sessionmaker
    from app.models import DatasetVersion

    with get_sessionmaker()() as db:
        version = db.get(DatasetVersion, uuid.UUID(str(state.version_id)))
        return {"dataset_id": str(state.dataset_id), "version": version.version if version else 1}


def problem_output(state) -> dict:
    return output(state, "vision_problem")
