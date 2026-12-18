"""Helpers the tabular agents use to read saved profiles and agent outputs."""

import time
import uuid

from app.core.errors import Conflict
from app.db.session import get_sessionmaker
from app.models import Dataset, DatasetVersion
from app.services import profiles


PROFILE_WAIT_SECONDS = 120


def load_profile(state, kind: str, target: str | None = None) -> dict:
    """
    Saved EDA / quality result for the workflow's input version (computed once, then reused).
    If another request is computing the same profile right now, wait for it.
    """

    deadline = time.monotonic() + PROFILE_WAIT_SECONDS
    with get_sessionmaker()() as db:
        version = db.get(DatasetVersion, uuid.UUID(state.version_id))
        dataset = db.get(Dataset, version.dataset_id)
        while True:
            try:
                return profiles.get_or_compute(db, None, dataset, version, kind, target).result or {}
            except Conflict:
                db.rollback()
                if time.monotonic() > deadline:
                    raise
                time.sleep(2)


def output(state, agent: str) -> dict:
    """Validated output of an earlier agent ({} if it has not run)."""
    return (state.agents.get(agent) or {}).get("output") or {}


def removed_columns(state) -> set[str]:
    return set((state.review or {}).get("columns_to_remove") or [])


def column_profiles(eda: dict) -> dict[str, dict]:
    return {c["name"]: c for c in eda.get("columns", [])}
