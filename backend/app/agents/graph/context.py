"""
Shared helpers of the graph agents: the approved choices, the node table (another dataset of the
SAME workspace, always looked up through the workflow's workspace), and the graph itself.
"""

import os
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import select

from app.agents.tabular.context import output
from app.core.config import get_settings
from app.db.session import get_sessionmaker
from app.ml.data import seed_for
from app.ml.graph import build, nodes as N
from app.models import Dataset, DatasetVersion, Workflow
from app.services.storage import get_storage
from app.services.tabular_io import read_table


PREPARED_STAGE = "graph_prepared"
NODES_STAGE = "graph_nodes"
LINKS_STAGE = "graph_links"
TASK_OF_LABEL = {"classification": "node_classification", "regression": "node_regression"}
MAX_TABLE_BYTES = 300 * 1024 * 1024
MAX_TABLES_SCANNED = 20


def _approved(state, kind: str) -> dict:
    approved = state.approved.get(kind)
    if approved is None:
        raise RuntimeError(f"No approved {kind}: this step cannot run")
    return approved["actions"]


def choice(state) -> dict:
    return _approved(state, "graph_review")


def prep_plan(state):
    from app.ml.graph.prep import PrepPlan

    a = _approved(state, "graph_prep_plan")
    return PrepPlan(a["remove_self_loops"], a["merge_duplicates"], a["weight_rule"], a["keep_isolated"],
                    a["largest_component_only"])


def training_plan(state) -> dict:
    return _approved(state, "graph_training_plan")


def graph_task(state) -> str:
    """node_classification | node_regression | link_prediction | insights."""
    return (state.review or {}).get("graph_task") or choice(state)["graph_task"]


def n_jobs() -> int:
    return int(os.environ.get("AML_WORKER_CPUS") or max(1, (os.cpu_count() or 2) - 1))


def seed(state) -> int:
    return seed_for(state.workflow_id)


def evidence(state, agent: str) -> dict:
    return (state.agents.get(agent) or {}).get("evidence") or {}


# --- node tables (tenant guard: only the workflow's workspace) ---------------------------

def _workspace(db, state):
    workflow = db.get(Workflow, uuid.UUID(state.workflow_id))
    return workflow.organization_id, workflow.workspace_id


def workspace_tables(state) -> list[dict]:
    """Latest version of every other dataset in this workspace (newest first)."""
    storage = get_storage()
    with get_sessionmaker()() as db:
        organization_id, workspace_id = _workspace(db, state)
        rows = db.execute(
            select(Dataset, DatasetVersion)
            .join(DatasetVersion, (DatasetVersion.dataset_id == Dataset.id)
                  & (DatasetVersion.version == Dataset.latest_version))
            .where(Dataset.organization_id == organization_id, Dataset.workspace_id == workspace_id,
                   Dataset.id != uuid.UUID(state.dataset_id))
            .order_by(Dataset.created_at.desc()).limit(MAX_TABLES_SCANNED)).all()
    return [{"dataset_id": str(d.id), "name": d.name, "version": v.version, "version_id": str(v.id),
             "path": str(storage.path(v.storage_key)), "encoding": v.encoding, "size_bytes": v.size_bytes}
            for d, v in rows]


def resolve_table(state, dataset_id: str, version: int | None) -> dict | None:
    """One dataset version, only if it belongs to the workflow's workspace (None otherwise)."""
    try:
        wanted = uuid.UUID(str(dataset_id))
    except ValueError:
        return None
    with get_sessionmaker()() as db:
        organization_id, workspace_id = _workspace(db, state)
        dataset = db.scalar(select(Dataset).where(Dataset.id == wanted, Dataset.organization_id == organization_id,
                                                  Dataset.workspace_id == workspace_id))
        if dataset is None:
            return None
        v = db.scalar(select(DatasetVersion).where(DatasetVersion.dataset_id == dataset.id,
                                                   DatasetVersion.version == (version or dataset.latest_version)))
        if v is None:
            return None
        return {"dataset_id": str(dataset.id), "name": dataset.name, "version": v.version, "version_id": str(v.id),
                "path": str(get_storage().path(v.storage_key)), "encoding": v.encoding, "size_bytes": v.size_bytes}


def read_node_table(info: dict, nrows: int | None = None) -> pd.DataFrame:
    return read_table(info["path"], encoding=info.get("encoding"), nrows=nrows)


# --- the graph -----------------------------------------------------------------------------

def load_edges(state) -> pd.DataFrame:
    return read_table(state.file_path, encoding=state.file_encoding)


def load_prepared(state) -> pd.DataFrame:
    path = (state.artifacts.get(PREPARED_STAGE) or {}).get("path")
    if not path:
        raise RuntimeError("The prepared graph is missing: run the preparation step first")
    return read_table(path)


def node_table(state):
    """(table keyed by node id, keyed report, table info) for the approved node table, or (None, None, None)."""
    review = choice(state)
    chosen = review.get("node_table")
    if not chosen:
        return None, None, None
    info = resolve_table(state, chosen["dataset_id"], chosen.get("version"))
    if info is None:
        raise RuntimeError("The approved node table is no longer available in this workspace")
    table, report = N.keyed(read_node_table(info), chosen["id_column"])
    return table, report, info


def graph(state, edges: pd.DataFrame | None = None, table: pd.DataFrame | None = None) -> build.Graph:
    """The prepared graph (+ node-table ids without edges when the plan keeps isolated nodes)."""
    edges = load_prepared(state) if edges is None else edges
    review = choice(state)
    extra = None
    if table is not None and prep_plan(state).keep_isolated and not prep_plan(state).largest_component_only:
        extra = table.index
    return build.from_edges(edges, weight="weight", time="time" if "time" in edges else None,
                            directed=bool(review.get("directed")), extra_nodes=extra)


def max_edges() -> int:
    return get_settings().graph_max_edges


def review_output(state) -> dict:
    return output(state, "graph_problem")


def labels_for(table: pd.DataFrame | None, g: build.Graph, label: str | None) -> pd.Series:
    if table is None or not label:
        return pd.Series([None] * g.n, dtype=object)
    return N.align(table[[label]], g.nodes)[label]


def to_plain(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value if isinstance(value, (int, float, str, bool)) else str(value)


def output_dir(state) -> Path:
    return Path(state.output_dir)
