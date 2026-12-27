"""
Approval Center: list the questions a workspace has to answer, and apply a decision.

A decision is validated BEFORE the workflow resumes: a wrong edit returns 400 with the
reasons and the workflow stays paused at the same question. Only then is the decision
recorded (who, when, what was finally applied) and the graph resumed from its checkpoint.
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.agents import approval_gates as gates
from app.agents import remote_plan
from app.core.errors import BadRequest, Conflict, NotFound
from app.models import ApprovalRequest, Dataset, Workflow
from app.repositories.tenant import TenantContext
from app.services import audit, runners
from app.services import workflows as wf
from app.services.remote_gpu import access as remote_access
from app.workflows.ml_state import WorkflowState


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _base(ctx: TenantContext):
    return select(ApprovalRequest).where(ApprovalRequest.organization_id == ctx.organization_id,
                                         ApprovalRequest.workspace_id == ctx.workspace_id)


def expire_overdue(db: Session, ctx: TenantContext) -> int:
    """Lazy expiry (no scheduler before Phase 8): overdue pending approvals expire and cancel their run."""
    overdue = db.scalars(_base(ctx).where(ApprovalRequest.status == "pending",
                                          ApprovalRequest.expires_at < _now())).all()
    for approval in overdue:
        workflow = db.get(Workflow, approval.workflow_id)
        if workflow is not None and workflow.status == "awaiting_approval":
            wf.close_as_cancelled(db, workflow, approval_status="expired")
            workflow.error = "Approval expired without a decision"
        else:
            approval.status = "expired"
        audit.record(db, "approval.expired", organization_id=approval.organization_id,
                     resource_type="approval", resource_id=approval.id, details={"kind": approval.kind})
    if overdue:
        db.commit()
    return len(overdue)


def _adopt_paused_runs(db: Session, ctx: TenantContext) -> None:
    """Runs paused before Phase 4 (or whose row was not written yet) get their approval row."""
    has_pending = select(ApprovalRequest.id).where(ApprovalRequest.workflow_id == Workflow.id,
                                                   ApprovalRequest.status == "pending").exists()
    paused = db.scalars(select(Workflow).where(Workflow.organization_id == ctx.organization_id,
                                               Workflow.workspace_id == ctx.workspace_id,
                                               Workflow.status == "awaiting_approval", ~has_pending)).all()
    for workflow in paused:
        wf.ensure_approval(db, workflow)
    if paused:
        db.commit()


def summary(approval: ApprovalRequest, workflow: Workflow | None = None, dataset: Dataset | None = None) -> dict:
    return {
        "id": approval.id, "workflow_id": approval.workflow_id, "kind": approval.kind, "status": approval.status,
        "requested_at": approval.requested_at, "expires_at": approval.expires_at,
        "decided_at": approval.decided_at, "decided_by": approval.decided_by,
        "edited": approval.edited, "comment": approval.comment,
        "dataset_id": dataset.id if dataset else None, "dataset_name": dataset.name if dataset else None,
        "target_column": (approval.payload or {}).get("target_column")
                         or ((approval.payload or {}).get("target") or {}).get("current"),
    }


def list_approvals(db: Session, ctx: TenantContext, status: str | None, limit: int, offset: int):
    expire_overdue(db, ctx)
    _adopt_paused_runs(db, ctx)
    stmt = _base(ctx)
    if status:
        stmt = stmt.where(ApprovalRequest.status == status)
    total = db.scalar(select(func.count()).select_from(stmt.subquery()))
    rows = db.execute(
        stmt.add_columns(Workflow, Dataset)
        .join(Workflow, Workflow.id == ApprovalRequest.workflow_id)
        .join(Dataset, Dataset.id == Workflow.dataset_id)
        .order_by(ApprovalRequest.requested_at.desc()).limit(limit).offset(offset)
    ).all()
    return [summary(a, w, d) for a, w, d in rows], total


def get(db: Session, ctx: TenantContext, approval_id: uuid.UUID) -> ApprovalRequest:
    expire_overdue(db, ctx)
    approval = db.scalar(_base(ctx).where(ApprovalRequest.id == approval_id))
    if approval is None:
        raise NotFound("Approval")
    return approval


def detail(db: Session, approval: ApprovalRequest) -> dict:
    workflow = db.get(Workflow, approval.workflow_id)
    dataset = db.get(Dataset, workflow.dataset_id) if workflow else None
    payload = remote_access.live_payload(db, workflow.workspace_id, approval.payload) if workflow else approval.payload
    return {**summary(approval, workflow, dataset), "payload": payload, "decision": approval.decision,
            "workflow_status": workflow.status if workflow else None}


def _gate_resume(kind: str, workflow: Workflow, decision: dict) -> tuple[dict, dict, bool]:
    """Validate a plan edit; returns (resume value, recorded decision, edited)."""
    state = WorkflowState(**wf._values(workflow))
    final, errors = gates.validate_edit(kind, state, decision.get("plan"))
    if errors:
        raise BadRequest("The edited plan breaks the platform rules", code="invalid_plan", details=errors)
    edited = final != gates.proposed_plan(kind, state)
    value = {"action": "approve", "kind": kind, "plan": decision.get("plan"), "comment": decision.get("comment")}
    # "plan": the person's own edits as sent, so Fix & retrain can repeat this answer exactly
    return value, {"action": "approve", "actions": final, "plan": decision.get("plan")}, edited


def decide(db: Session, ctx: TenantContext, approval: ApprovalRequest, decision: dict, ip: str | None) -> Workflow:
    """decision: {action: approve|reject, plan?, target_column?, columns_to_remove?, comment?}"""
    approval = db.scalar(select(ApprovalRequest).where(ApprovalRequest.id == approval.id).with_for_update())
    workflow = db.scalar(select(Workflow).where(Workflow.id == approval.workflow_id).with_for_update())
    if approval.status != "pending":
        raise Conflict(f"This approval is already '{approval.status}'", code="approval_closed")
    if approval.expires_at < _now():
        db.rollback()
        expire_overdue(db, ctx)
        raise Conflict("This approval has expired", code="approval_expired")
    if workflow.status != "awaiting_approval":
        raise Conflict(f"Workflow is '{workflow.status}', not waiting for approval")
    current = wf._interrupt_objects(wf._state(workflow))
    if not current or current[0].id != approval.interrupt_id:
        raise Conflict("The workflow is no longer waiting on this question", code="approval_stale")

    action = decision.get("action")
    if action not in ("approve", "reject"):
        raise BadRequest("action must be 'approve' or 'reject'")
    comment = (decision.get("comment") or "").strip() or None
    decision = {**decision, "comment": comment}

    edited = False
    if action == "reject":
        resume_value = {"action": "reject", "kind": approval.kind, "comment": comment}
        recorded = {"action": "reject"}
    elif approval.kind == "review":
        resume_value = wf.review_resume_value(workflow, approval.payload, decision)
        if isinstance(resume_value, list):  # Phase 1 graph
            recorded = {"action": "approve", "columns_to_remove": resume_value}
        else:
            recorded = {"action": "approve", "columns_to_remove": resume_value["columns_to_remove"],
                        "target_column": resume_value["target_column"]}
            # "edited" = the person differed from the agents' proposal (target or suggested removals)
            proposed_target = (approval.payload.get("target") or {}).get("current")
            suggested = {s["column"] for s in approval.payload.get("suggested_removals") or []} - {proposed_target}
            edited = (set(resume_value["columns_to_remove"]) != suggested
                      or resume_value["target_column"] != proposed_target)
    else:
        resume_value, recorded, edited = _gate_resume(approval.kind, workflow, decision)
        if approval.kind in remote_plan.REMOTE_GATES and remote_plan.uses(recorded["actions"], "kaggle"):
            # Phase 7R: the run uses the approver's own account, so the approver must have one
            remote_access.require_connection(db, ctx.organization_id, ctx.user.id)
        if approval.kind in remote_plan.REMOTE_GATES and remote_plan.uses(recorded["actions"], "local"):
            # Phase 10: only the approver's own runners get the task
            runners.require_runner(db, ctx.organization_id, ctx.user.id)

    approval.status = "approved" if action == "approve" else "rejected"
    approval.decision = recorded
    approval.edited = edited
    approval.comment = comment
    approval.decided_at = _now()
    approval.decided_by = ctx.user.id
    audit.record(db, f"approval.{approval.status}", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="approval", resource_id=approval.id,
                 details={"workflow_id": str(workflow.id), "kind": approval.kind, "edited": edited,
                          **({"columns_to_remove": recorded.get("columns_to_remove")}
                             if "columns_to_remove" in recorded else {}),
                          **({"target_column": recorded.get("target_column")} if "target_column" in recorded else {}),
                          **({"remote_gpu": recorded["actions"]["where"], "remote_consent": True}
                             if approval.kind in remote_plan.REMOTE_GATES and remote_plan.uses_remote(recorded.get("actions"))
                             else {})},
                 ip=ip)

    if action == "reject" and workflow.type == wf.LEGACY:  # the Phase 1 graph has no reject path
        wf.close_as_cancelled(db, workflow, approval_status="rejected")
        db.commit()
        return workflow

    # Every chosen model trains on the approver's Kaggle account or computer: the job only waits, so the light
    # remote worker takes it and the CPU workers stay free (Phase 9)
    actions = recorded.get("actions") if isinstance(recorded, dict) else None
    only_remote = (approval.kind in remote_plan.REMOTE_GATES and isinstance(actions, dict)
                   and actions.get("models")
                   and all((actions.get("where") or {}).get(m) in remote_plan.AWAY for m in actions["models"]))
    # Keyed by interrupt id: the value can only answer this question, never a later gate
    wf.dispatch(db, workflow, {"resume": {approval.interrupt_id: resume_value}},
                queue_name="remote" if only_remote else "default")
    return workflow
