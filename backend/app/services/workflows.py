"""Workflow start / resume / snapshot. Workflow row DB me, graph state checkpointer me."""

import logging
from datetime import datetime, timezone

from langgraph.types import Command
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import BadRequest, Conflict
from app.models import Dataset, Workflow
from app.repositories.tenant import TenantContext, WorkflowRepository
from app.services import audit
from app.services.datasets import file_path
from app.services.storage import get_storage, workflow_prefix
from app.workflows.runtime import get_graph
from app.workflows.tabular_prep import APPROVAL_NODE


logger = logging.getLogger(__name__)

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
    """Checkpointer ki state se workflow row ka status update karo."""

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


def _run(db: Session, workflow: Workflow, payload) -> None:
    try:
        get_graph().invoke(payload, config=_config(workflow))
    except Exception as e:  # node fail: status failed, message user ko dikhega
        logger.exception("Workflow %s failed", workflow.id)
        workflow.status = "failed"
        workflow.error = str(e)[:4000]
        audit.record(db, "workflow.failed", organization_id=workflow.organization_id,
                     resource_type="workflow", resource_id=workflow.id, details={"error": str(e)[:500]})

    _sync_status(workflow)
    db.commit()


def start(db: Session, ctx: TenantContext, dataset: Dataset, ip: str | None) -> Workflow:

    workflow = WorkflowRepository(db, ctx).add(
        Workflow(
            workspace_id=ctx.workspace_id,
            dataset_id=dataset.id,
            status="running",
            current_step="profile_extractor",
            created_by=ctx.user.id,
            started_at=_now(),
        )
    )
    audit.record(db, "workflow.start", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="workflow", resource_id=workflow.id, details={"dataset_id": str(dataset.id)}, ip=ip)
    db.commit()  # lamba run shuru hone se pehle row dikhni chahiye

    output_dir = get_storage().path(workflow_prefix(ctx.organization_id, ctx.workspace_id, workflow.id))
    output_dir.mkdir(parents=True, exist_ok=True)

    initial_state = {
        "file_path": str(file_path(dataset)),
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

    # Row lock: do requests ek saath approve na kar sakein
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
    """Server ke andar ke file paths API response me nahi bhejne."""
    if not isinstance(result, dict):
        return result
    return {k: v for k, v in result.items() if not k.endswith("_file_path")} or None


def snapshot(workflow: Workflow) -> dict:
    state = get_graph().get_state(_config(workflow))
    values = state.values or {}
    interrupts = _interrupts(state)

    return {
        "id": workflow.id,
        "dataset_id": workflow.dataset_id,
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


def artifact_path(workflow: Workflow, stage: str):
    if stage not in ARTIFACTS:
        raise BadRequest(f"Unknown artifact '{stage}'")
    values = get_graph().get_state(_config(workflow)).values or {}
    path = values.get(ARTIFACTS[stage])
    return path
