"""
Workflow start / resume / snapshot. The workflow row lives in the DB, the graph state in the checkpointer.

Phase 2: a workflow runs on one SPECIFIC dataset version, and every completed stage
(cleaned -> encoded -> scaled) becomes a new dataset version (parent = the previous stage).
Graph nodes never touch the DB: a node writes a file, and this service registers the version afterwards.

Phase 3: new runs use the orchestrator graph (type ml_workflow). Phase 1-2 runs keep type
tabular_prep and their old graph, so they can still be viewed and resumed.

Phase 4: every interrupt (review + one gate per plan) gets an approval_requests row; the
decision itself is handled by services/approvals.py. Failed runs can be retried from their
checkpoint, paused/failed runs can be cancelled, and a run that was "running" when the
server stopped is detected lazily (no activity for STALE_AFTER) and marked failed.
"""

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

from langgraph.types import Command
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.errors import BadRequest, Conflict
from app.models import AgentRun, ApprovalRequest, Dataset, DatasetVersion, Workflow
from app.repositories.tenant import TenantContext, WorkflowRepository
from app.services import audit, versions
from app.services.storage import dataset_prefix, get_storage
from app.workflows.runtime import get_graph
from app.agents.tabular.gates import GATE_NODES
from app.agents.tabular.graph import REVIEW_NODE
from app.workflows.tabular_prep import APPROVAL_NODE


logger = logging.getLogger(__name__)

# stage -> graph state key. Order = lineage order (cleaned's parent is the input, encoded's is cleaned, ...)
ARTIFACTS = {
    "cleaned": "cleaned_file_path",
    "encoded": "encoded_file_path",
    "scaled": "scaled_file_path",
}
LEGACY = "tabular_prep"
APPROVAL_TTL = timedelta(days=7)
STALE_AFTER = timedelta(minutes=15)
STALE_MESSAGE = "Server stopped while this run was in progress. Retry continues from the last checkpoint."
CLOSED = ("completed", "failed", "cancelled", "unsupported")


def _graph(workflow: Workflow):
    return get_graph(workflow.type)


def _state(workflow: Workflow):
    return _graph(workflow).get_state(_config(workflow), subgraphs=True)


def _merged(snapshot) -> dict:
    """
    Parent values plus the values of a subgraph that is paused (review) or failed: a
    subgraph only hands its state to the parent when it finishes, but the UI and the
    version registration need the agents and files produced so far.
    """
    values = dict(snapshot.values or {})
    for task in snapshot.tasks:
        sub = getattr(task, "state", None)
        if sub is not None and hasattr(sub, "values"):
            for key, value in _merged(sub).items():
                if isinstance(value, dict) and isinstance(values.get(key), dict):
                    values[key] = {**values[key], **value}
                elif value is not None:
                    values[key] = value
    return values


def _values(workflow: Workflow) -> dict:
    return _merged(_state(workflow))


def artifact_paths(workflow: Workflow, values: dict | None = None) -> dict[str, str]:
    """stage -> file path, for both graph types."""
    values = _values(workflow) if values is None else values
    if workflow.type == LEGACY:
        return {stage: values[key] for stage, key in ARTIFACTS.items() if values.get(key)}
    return {stage: data["path"] for stage, data in (values.get("artifacts") or {}).items() if data.get("path")}


def _config(workflow: Workflow) -> dict:
    return {"configurable": {"thread_id": str(workflow.id)}}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _interrupt_objects(snapshot) -> list:
    return [i for task in snapshot.tasks for i in (task.interrupts or [])]


def _interrupts(snapshot) -> list:
    return [i.value for i in _interrupt_objects(snapshot)]


def interrupt_kind(value: dict) -> str:
    """Approval kind of an interrupt payload (review payloads and Phase 1 payloads have no kind)."""
    kind = (value or {}).get("kind") if isinstance(value, dict) else None
    return kind if kind in GATE_NODES else "review"


def _step_for(workflow: Workflow, kind: str) -> str:
    if workflow.type == LEGACY:
        return APPROVAL_NODE
    return GATE_NODES.get(kind, REVIEW_NODE)


def pending_approval(db: Session, workflow: Workflow) -> ApprovalRequest | None:
    return db.scalar(select(ApprovalRequest).where(ApprovalRequest.workflow_id == workflow.id,
                                                   ApprovalRequest.status == "pending"))


def ensure_approval(db: Session, workflow: Workflow) -> ApprovalRequest | None:
    """
    The approval row of the interrupt the workflow is waiting on (created on first sight).
    Idempotent: keyed by the LangGraph interrupt id, so a re-read never makes a duplicate.
    Also covers runs that paused before Phase 4 existed.
    """
    if workflow.status != "awaiting_approval":
        return None
    objects = _interrupt_objects(_state(workflow))
    if not objects:
        return None
    current = objects[0]
    existing = db.scalar(select(ApprovalRequest).where(ApprovalRequest.interrupt_id == current.id))
    if existing is not None:
        return existing
    stale = pending_approval(db, workflow)
    if stale is not None:  # a different question is open: the old one is no longer answerable
        stale.status = "cancelled"
        db.flush()
    now = _now()
    approval = ApprovalRequest(
        organization_id=workflow.organization_id, workspace_id=workflow.workspace_id, workflow_id=workflow.id,
        kind=interrupt_kind(current.value), status="pending", interrupt_id=current.id,
        payload=current.value, requested_at=now, expires_at=now + APPROVAL_TTL,
    )
    db.add(approval)
    db.flush()
    return approval


def _sync_status(workflow: Workflow) -> None:
    """Update the workflow row's status from the checkpointer state."""

    if workflow.status in ("failed", "cancelled"):
        return

    snapshot = _state(workflow)
    values = _merged(snapshot)

    interrupts = _interrupts(snapshot)
    if interrupts:
        workflow.status = "awaiting_approval"
        workflow.current_step = _step_for(workflow, interrupt_kind(interrupts[0]))
        return

    if workflow.type == LEGACY:
        finished = not snapshot.next and values.get("scaled_file_path")
    else:
        report = values.get("report") or {}
        finished = not snapshot.next and report
        if finished and report.get("status") in ("unsupported", "cancelled"):
            workflow.status = report["status"]
            workflow.current_step = None
            workflow.completed_at = _now()
            return

    if finished:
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
    paths = artifact_paths(workflow)
    existing = output_versions(db, workflow)
    parent = db.get(DatasetVersion, workflow.dataset_version_id)

    for stage in ARTIFACTS:
        path = paths.get(stage)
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
    """Run the graph until it pauses, finishes or fails. payload None = continue from the checkpoint."""
    try:
        _graph(workflow).invoke(payload, config=_config(workflow))
    except Exception as e:  # a node failed: status failed, the message is shown to the user
        logger.exception("Workflow %s failed", workflow.id)
        workflow.status = "failed"
        workflow.error = str(e)[:4000]
        audit.record(db, "workflow.failed", organization_id=workflow.organization_id,
                     resource_type="workflow", resource_id=workflow.id, details={"error": str(e)[:500]})

    # Stages that finished before a failure still become versions
    _register_outputs(db, workflow)
    _sync_status(workflow)
    ensure_approval(db, workflow)
    if workflow.type != LEGACY:
        values = _values(workflow)
        workflow.target_column = values.get("target_column")
        workflow.routing = values.get("routing")
        workflow.modality = (values.get("routing") or {}).get("modality")
    db.commit()


def start(db: Session, ctx: TenantContext, dataset: Dataset, version: DatasetVersion, ip: str | None,
          target_column: str | None = None, modality: str | None = None) -> Workflow:

    target_column = (target_column or "").strip() or None
    if target_column and target_column not in versions.column_names(version):
        raise BadRequest(f"Target column '{target_column}' not found in version {version.version}",
                         code="unknown_target")

    workflow = WorkflowRepository(db, ctx).add(
        Workflow(
            workspace_id=ctx.workspace_id,
            dataset_id=dataset.id,
            dataset_version_id=version.id,
            type="ml_workflow",
            status="running",
            current_step="modality_router",
            target_column=target_column,
            created_by=ctx.user.id,
            started_at=_now(),
        )
    )
    audit.record(db, "workflow.start", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="workflow", resource_id=workflow.id,
                 details={"dataset_id": str(dataset.id), "version": version.version, "target_column": target_column,
                          "modality": modality}, ip=ip)
    db.commit()  # the row must be visible before the long run starts

    # Inside the dataset's folder: deleting the dataset removes these files too
    output_dir = get_storage().path(
        f"{dataset_prefix(ctx.organization_id, ctx.workspace_id, dataset.id)}/workflows/{workflow.id}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    initial_state = {
        "workflow_id": str(workflow.id),
        "organization_id": str(ctx.organization_id),
        "dataset_id": str(dataset.id),
        "version_id": str(version.id),
        "file_path": str(versions.path_of(version)),
        "file_encoding": version.encoding,
        "output_dir": str(output_dir),
        "target_column": target_column,
        "target_source": "user" if target_column else None,
        "modality_override": modality,
    }

    _run(db, workflow, initial_state)
    return workflow


_UNSET = object()


def resume(db: Session, ctx: TenantContext, workflow: Workflow, columns: list[str], ip: str | None,
           target_column=_UNSET) -> Workflow:
    """
    Kept for Phase 1-3 clients: approves whatever the workflow is waiting on. At the review
    it applies the columns / target; at a plan gate it approves the plan as proposed.
    target_column: leave unset to keep the proposed target, None for no target (clustering).
    """
    from app.services import approvals  # approvals imports this module

    if workflow.status != "awaiting_approval":
        raise Conflict(f"Workflow is '{workflow.status}', not waiting for approval")
    approval = ensure_approval(db, workflow)
    if approval is None:
        raise Conflict("Workflow has no open approval")
    decision = {"action": "approve", "columns_to_remove": columns}
    if target_column is not _UNSET:
        decision["target_column"] = target_column
    return approvals.decide(db, ctx, approval, decision, ip)


def review_resume_value(workflow: Workflow, payload: dict, decision: dict) -> object:
    """Validate a review decision against what the review offered; returns the graph's resume value."""
    known = {c["column"] for c in payload.get("columns", [])}
    columns = list(dict.fromkeys(decision.get("columns_to_remove") or []))
    unknown = sorted(set(columns) - known)
    if unknown:
        raise BadRequest(f"Unknown columns: {', '.join(unknown)}")
    if workflow.type == LEGACY:
        return columns

    target_info = payload.get("target") or {}
    target = target_info.get("current") if "target_column" not in decision else (decision["target_column"] or None)
    if target is not None and target not in (target_info.get("allowed") or []):
        raise BadRequest(f"'{target}' cannot be the target column", code="invalid_target")
    if target is not None and target in columns:
        raise BadRequest("The target column cannot be removed", code="target_removed")
    return {"action": "approve", "kind": "review", "columns_to_remove": columns, "target_column": target,
            "comment": decision.get("comment")}


# --- recovery ----------------------------------------------------------------------

def _lock(db: Session, workflow: Workflow) -> Workflow:
    return db.scalar(select(Workflow).where(Workflow.id == workflow.id).with_for_update())


def last_activity(db: Session, workflow: Workflow) -> datetime:
    latest_run = db.scalar(select(func.max(AgentRun.started_at)).where(AgentRun.workflow_id == workflow.id))
    times = [t for t in (workflow.updated_at, workflow.started_at, latest_run) if t is not None]
    return max(times) if times else _now()


def mark_if_stale(db: Session, workflow: Workflow, now: datetime | None = None) -> bool:
    """
    Runs execute inside the request. If the server stopped mid-run, the row stays
    "running" forever. Checked when read (no startup sweep: with several server processes
    a sweep could fail another process's live run). True if it was marked failed.
    """
    if workflow.status != "running":
        return False
    now = now or _now()
    if now - last_activity(db, workflow) < STALE_AFTER:
        return False
    locked = _lock(db, workflow)
    if locked.status != "running":
        return False
    locked.status = "failed"
    locked.error = STALE_MESSAGE
    audit.record(db, "workflow.stale", organization_id=locked.organization_id,
                 resource_type="workflow", resource_id=locked.id, details={"step": locked.current_step})
    db.commit()
    return True


def retry(db: Session, ctx: TenantContext, workflow: Workflow, ip: str | None) -> Workflow:
    """Continue a failed run from its last checkpoint: finished nodes (and their LLM calls) do not run again."""
    mark_if_stale(db, workflow)
    locked = _lock(db, workflow)
    if locked.status != "failed":
        raise Conflict(f"Only failed workflows can be retried (this one is '{locked.status}')")
    error = locked.error
    locked.status = "running"
    locked.error = None
    locked.retry_count = (locked.retry_count or 0) + 1
    audit.record(db, "workflow.retry", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="workflow", resource_id=locked.id,
                 details={"attempt": locked.retry_count, "previous_error": (error or "")[:500]}, ip=ip)
    db.commit()

    _run(db, locked, None)
    return locked


def cancel(db: Session, ctx: TenantContext, workflow: Workflow, ip: str | None, comment: str | None = None) -> Workflow:
    mark_if_stale(db, workflow)
    locked = _lock(db, workflow)
    if locked.status == "running":
        raise Conflict("The workflow is running; it can be cancelled when it pauses or fails")
    if locked.status not in ("awaiting_approval", "failed"):
        raise Conflict(f"Workflow is already '{locked.status}'")
    close_as_cancelled(db, locked)
    audit.record(db, "workflow.cancel", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="workflow", resource_id=locked.id, details={"comment": comment}, ip=ip)
    db.commit()
    return locked


def close_as_cancelled(db: Session, workflow: Workflow, approval_status: str = "cancelled") -> None:
    """Workflow -> cancelled; its open approval (if any) is closed with approval_status."""
    approval = pending_approval(db, workflow)
    if approval is not None:
        approval.status = approval_status
        if approval_status == "cancelled":
            approval.decided_at = _now()
    workflow.status = "cancelled"
    workflow.current_step = None
    workflow.completed_at = _now()


def _public(result):
    """Never send server-side file paths in API responses."""
    if not isinstance(result, dict):
        return result
    return {k: v for k, v in result.items() if not k.endswith("_file_path")} or None


def agent_runs(db: Session, workflow: Workflow) -> list[dict]:
    rows = db.scalars(select(AgentRun).where(AgentRun.workflow_id == workflow.id)
                      .order_by(AgentRun.started_at, AgentRun.id)).all()
    return [{
        "id": r.id, "agent": r.agent, "agent_version": r.agent_version, "status": r.status, "source": r.source,
        "provider": r.provider, "model": r.model, "attempts": r.attempts, "started_at": r.started_at,
        "duration_ms": r.duration_ms, "output": r.output, "rejected": r.rejected or [],
        "fallback_reason": r.fallback_reason, "error": r.error,
    } for r in rows]


def snapshot(db: Session, workflow: Workflow) -> dict:
    mark_if_stale(db, workflow)
    approval = pending_approval(db, workflow) if workflow.status == "awaiting_approval" else None
    if workflow.status == "awaiting_approval" and approval is None:
        approval = ensure_approval(db, workflow)
        db.commit()
    state = _state(workflow)
    values = _merged(state)
    interrupts = _interrupts(state)
    input_version = db.get(DatasetVersion, workflow.dataset_version_id)
    outputs = output_versions(db, workflow)

    common = {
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
        "approval_id": approval.id if approval else None,
        "retry_count": workflow.retry_count or 0,
        "can_retry": workflow.status == "failed",
        "can_cancel": workflow.status in ("awaiting_approval", "failed"),
    }

    if workflow.type != LEGACY:
        artifacts = values.get("artifacts") or {}
        return {
            **common,
            "target_column": values.get("target_column", workflow.target_column),
            "target_source": values.get("target_source"),
            "modality": workflow.modality,
            "routing": values.get("routing"),
            "review": values.get("review"),
            "approved": values.get("approved") or {},
            "cancelled": values.get("cancelled"),
            "agents": values.get("agents") or {},
            "agent_runs": agent_runs(db, workflow),
            "stages": {stage: data.get("report") for stage, data in artifacts.items()},
            "report": values.get("report"),
            "artifacts": [stage for stage in ARTIFACTS if stage in artifacts],
        }

    return {
        **common,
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
    return artifact_paths(workflow).get(stage)
