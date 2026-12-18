"""
Workflow start / resume / snapshot. The workflow row lives in the DB, the graph state in the checkpointer.

Phase 2: a workflow runs on one SPECIFIC dataset version, and every completed stage
(cleaned -> encoded -> scaled) becomes a new dataset version (parent = the previous stage).
Graph nodes never touch the DB: a node writes a file, and this service registers the version afterwards.
"""

import logging
from datetime import datetime, timezone
from pathlib import Path

from langgraph.types import Command
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import BadRequest, Conflict
from app.models import Dataset, DatasetVersion, Workflow
from app.repositories.tenant import TenantContext, WorkflowRepository
from app.services import audit, versions
from app.services.storage import dataset_prefix, get_storage
from app.workflows.runtime import get_graph
from app.workflows.tabular_prep import APPROVAL_NODE


logger = logging.getLogger(__name__)

# stage -> graph state key. Order = lineage order (cleaned's parent is the input, encoded's is cleaned, ...)
ARTIFACTS = {
    "cleaned": "cleaned_file_path",
    "encoded": "encoded_file_path",
    "scaled": "scaled_file_path",
}


def _config(workflow: Workflow) -> dict:
    return {"configurable": {"thread_id": str(workflow.id)}}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _interrupts(snapshot) -> list:
    return [i.value for task in snapshot.tasks for i in (task.interrupts or [])]


def _sync_status(workflow: Workflow) -> None:
    """Update the workflow row's status from the checkpointer state."""

    if workflow.status == "failed":
        return

    snapshot = get_graph().get_state(_config(workflow))

    if _interrupts(snapshot):
        workflow.status = "awaiting_approval"
        workflow.current_step = APPROVAL_NODE
    elif not snapshot.next and snapshot.values.get("scaled_file_path"):
        workflow.status = "completed"
        workflow.current_step = None
        workflow.completed_at = _now()
    elif snapshot.next:
        workflow.current_step = snapshot.next[0]


def output_versions(db: Session, workflow: Workflow) -> dict[str, DatasetVersion]:
    rows = db.scalars(select(DatasetVersion).where(DatasetVersion.created_by_workflow_id == workflow.id)).all()
    return {v.label: v for v in rows}


def _register_outputs(db: Session, workflow: Workflow) -> None:
    """Register a version for every stage whose file exists but has no version yet (idempotent)."""
    values = get_graph().get_state(_config(workflow)).values or {}
    existing = output_versions(db, workflow)
    parent = db.get(DatasetVersion, workflow.dataset_version_id)

    for stage, key in ARTIFACTS.items():
        path = values.get(key)
        if not path:
            break
        if stage in existing:
            parent = existing[stage]
            continue
        parent = versions.register_output(
            db, dataset_id=workflow.dataset_id, parent=parent, path=Path(path), label=stage,
            workflow_id=workflow.id, user_id=workflow.created_by,
        )
        audit.record(db, "dataset.version_created", organization_id=workflow.organization_id,
                     resource_type="dataset", resource_id=workflow.dataset_id,
                     details={"version": parent.version, "label": stage, "workflow_id": str(workflow.id)})


def _run(db: Session, workflow: Workflow, payload) -> None:
    try:
        get_graph().invoke(payload, config=_config(workflow))
    except Exception as e:  # a node failed: status failed, the message is shown to the user
        logger.exception("Workflow %s failed", workflow.id)
        workflow.status = "failed"
        workflow.error = str(e)[:4000]
        audit.record(db, "workflow.failed", organization_id=workflow.organization_id,
                     resource_type="workflow", resource_id=workflow.id, details={"error": str(e)[:500]})

    # Stages that finished before a failure still become versions
    _register_outputs(db, workflow)
    _sync_status(workflow)
    db.commit()


def start(db: Session, ctx: TenantContext, dataset: Dataset, version: DatasetVersion, ip: str | None) -> Workflow:

    workflow = WorkflowRepository(db, ctx).add(
        Workflow(
            workspace_id=ctx.workspace_id,
            dataset_id=dataset.id,
            dataset_version_id=version.id,
            status="running",
            current_step="profile_extractor",
            created_by=ctx.user.id,
            started_at=_now(),
        )
    )
    audit.record(db, "workflow.start", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="workflow", resource_id=workflow.id, details={"dataset_id": str(dataset.id), "version": version.version}, ip=ip)
    db.commit()  # the row must be visible before the long run starts

    # Inside the dataset's folder: deleting the dataset removes these files too
    output_dir = get_storage().path(
        f"{dataset_prefix(ctx.organization_id, ctx.workspace_id, dataset.id)}/workflows/{workflow.id}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    initial_state = {
        "file_path": str(versions.path_of(version)),
        "file_encoding": version.encoding,
        "output_dir": str(output_dir),
        "profile_state": {},
        "summary_state": {},
        "column_identifier_state": {},
        "cleaning_plan": {},
        "cleaning_state": {},
        "categorical_encoding_plan": {},
        "scaling_plan": {},
    }

    _run(db, workflow, initial_state)
    return workflow


def resume(db: Session, ctx: TenantContext, workflow: Workflow, columns: list[str], ip: str | None) -> Workflow:

    # Row lock: two requests cannot approve at the same time
    locked = db.scalar(select(Workflow).where(Workflow.id == workflow.id).with_for_update())
    if locked.status != "awaiting_approval":
        raise Conflict(f"Workflow is '{locked.status}', not waiting for approval")

    pending = _interrupts(get_graph().get_state(_config(locked)))
    known = {c["column"] for c in (pending[0].get("columns", []) if pending else [])}
    unknown = sorted(set(columns) - known)
    if unknown:
        raise BadRequest(f"Unknown columns: {', '.join(unknown)}")

    locked.status = "running"
    locked.current_step = "cleaning_agent"
    audit.record(db, "workflow.approve", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="workflow", resource_id=locked.id,
                 details={"selected_columns_to_remove": columns}, ip=ip)
    db.commit()

    _run(db, locked, Command(resume=list(dict.fromkeys(columns))))
    return locked


def _public(result):
    """Never send server-side file paths in API responses."""
    if not isinstance(result, dict):
        return result
    return {k: v for k, v in result.items() if not k.endswith("_file_path")} or None


def snapshot(db: Session, workflow: Workflow) -> dict:
    state = get_graph().get_state(_config(workflow))
    values = state.values or {}
    interrupts = _interrupts(state)
    input_version = db.get(DatasetVersion, workflow.dataset_version_id)
    outputs = output_versions(db, workflow)

    return {
        "id": workflow.id,
        "dataset_id": workflow.dataset_id,
        "input_version": input_version.version if input_version else None,
        "output_versions": [
            {"stage": stage, "version": outputs[stage].version, "format": outputs[stage].format}
            for stage in ARTIFACTS if stage in outputs
        ],
        "workspace_id": workflow.workspace_id,
        "type": workflow.type,
        "status": workflow.status,
        "current_step": workflow.current_step,
        "error": workflow.error,
        "created_at": workflow.created_at,
        "started_at": workflow.started_at,
        "completed_at": workflow.completed_at,
        "interrupt": interrupts[0] if interrupts else None,
        "profile": values.get("profile_state") or None,
        "summary": values.get("summary_state") or None,
        "column_identifier": values.get("column_identifier_state") or None,
        "selected_columns_to_remove": values.get("selected_columns_to_remove"),
        "cleaning_plan": values.get("cleaning_plan") or None,
        "cleaning_state": _public(values.get("cleaning_state")),
        "categorical_encoding_plan": values.get("categorical_encoding_plan") or None,
        "categorical_handling_state": _public(values.get("categorical_handling_state")),
        "scaling_plan": values.get("scaling_plan") or None,
        "scaling_state": _public(values.get("scaling_state")),
        "artifacts": [stage for stage, key in ARTIFACTS.items() if values.get(key)],
    }


def artifact_version(db: Session, workflow: Workflow, stage: str) -> DatasetVersion | None:
    """Output version of a stage (Phase 2+). None for Phase 1 workflows."""
    if stage not in ARTIFACTS:
        raise BadRequest(f"Unknown artifact '{stage}'")
    return output_versions(db, workflow).get(stage)


def legacy_artifact_path(workflow: Workflow, stage: str) -> str | None:
    """Phase 1 workflows: the file is only in the graph state, no version exists."""
    values = get_graph().get_state(_config(workflow)).values or {}
    return values.get(ARTIFACTS[stage])
