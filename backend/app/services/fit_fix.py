"""
Fix & retrain: a model the fit check called over- or underfitting is trained again with
corrected settings, in a NEW run on the same dataset version.

The new run replays the original run's approvals one by one (same target, same cleaning,
same encoding, ...). Only the training approval changes: one model, and hyperparameter
ranges moved away from the old best value (simpler against overfitting, stronger against
underfitting, see app.ml.fit_check.fix_overrides). Every replayed decision still goes
through the normal approval validation; if one is refused, or the new run asks a question
the old run never answered, the replay stops and the question waits for a person.

The original run and its models are never changed, so the two can be compared.
"""

import logging
import uuid
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import AppError, BadRequest, Conflict, NotFound
from app.core.permissions import has_permission
from app.ml import fit_check, hyperparams as HP
from app.models import (ApprovalRequest, Dataset, DatasetVersion, ModelCandidate, Organization, OrganizationMember,
                        User, Workflow, Workspace)
from app.repositories.tenant import TenantContext
from app.services import audit
from app.services import workflows as wf
from app.services.models import TRAINING_GATES

logger = logging.getLogger(__name__)

AGENT_OF_GATE = {"training_plan": "tabular", "ts_training_plan": "timeseries", "anomaly_training_plan": "anomaly",
                 "nlp_training_plan": "nlp", "graph_training_plan": "graph", "vision_training_plan": "vision"}
FIXABLE = ("overfitting", "underfitting", fit_check.IGNORES)
NEXT_STRATEGY = {"auto": "class_weight", "none": "class_weight", "class_weight": "smote", "smote": "undersample",
                 "undersample": "smote"}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _approved(db: Session, workflow: Workflow) -> list[ApprovalRequest]:
    return list(db.scalars(select(ApprovalRequest).where(
        ApprovalRequest.workflow_id == workflow.id, ApprovalRequest.status == "approved")
        .order_by(ApprovalRequest.decided_at)).all())


def _replay_decision(approval: ApprovalRequest) -> dict | None:
    """The decision to send again for one approved question (None = cannot be replayed)."""
    recorded = approval.decision or {}
    if approval.kind == "review":
        if "columns_to_remove" not in recorded:
            return None
        return {"action": "approve", "columns_to_remove": recorded.get("columns_to_remove") or [],
                "target_column": recorded.get("target_column")}
    if "plan" in recorded:                  # the person's edits as they sent them
        return {"action": "approve", "plan": recorded["plan"]}
    if not approval.edited:                 # approved as proposed (runs from before the plan was kept)
        return {"action": "approve", "plan": None}
    return None


def plan_fix(db: Session, workflow: Workflow, algorithm: str) -> dict:
    """What Fix & retrain would do for one model: direction, new settings and the steps to replay.
    Raises a clear error when the model cannot be fixed this way."""
    if workflow.status != "completed":
        raise Conflict("Fix & retrain needs a finished run", code="run_not_finished")
    row = db.scalar(select(ModelCandidate).where(ModelCandidate.workflow_id == workflow.id,
                                                 ModelCandidate.algorithm == algorithm))
    if row is None:
        raise NotFound("Model")
    fit = (row.details or {}).get("fit") or {}
    direction = fit.get("verdict")
    if direction not in FIXABLE or not fit.get("fix"):
        raise BadRequest("The fit check did not find over- or underfitting for this model, so there is "
                         "nothing to fix", code="nothing_to_fix")

    approvals = _approved(db, workflow)
    training = [a for a in approvals if a.kind in TRAINING_GATES]
    if not training:
        raise BadRequest("This run has no approved training plan to start from", code="no_training_plan")
    gate = training[-1]
    agent = AGENT_OF_GATE[gate.kind]
    problem = (wf._values(workflow).get("evaluation") or {}).get("problem_type")
    if agent == "graph" and problem:
        problem = "regression" if "regression" in problem else "classification"
    rare = None
    if direction == fit_check.IGNORES:
        if agent != "tabular":
            raise BadRequest("Imbalance handling can be changed for table models only", code="nothing_to_change")
        rare = _rare_class_fix(gate)
        overrides = {"imbalance": {"mode": "fixed", "value": rare["strategy"]},
                     "decision threshold": {"mode": "fixed", "value": "tuned" if rare["threshold"] else "0.5"}}
    else:
        specs = HP.specs_for(agent, algorithm, problem)
        overrides = fit_check.fix_overrides(specs, row.params or {}, direction)
        if not overrides:
            raise BadRequest("This model has no settings that make it simpler or stronger", code="nothing_to_change")

    steps = {}
    for approval in approvals:
        decision = _replay_decision(approval)
        if decision is None:
            raise BadRequest(f"The answer to '{approval.kind}' in this run cannot be repeated automatically; "
                             "start a new run instead", code="not_replayable")
        steps[approval.kind] = decision
    edits = dict(steps[gate.kind]["plan"] or {})
    where = edits.get("where")
    if rare is not None:   # same settings search, another way to handle the rare class
        mine = (edits.get("hyperparams") or {}).get(algorithm)
        edits.update(models=[algorithm], hyperparams={algorithm: mine} if mine else {},
                     imbalance={"strategy": rare["strategy"], "threshold": rare["threshold"]})
    else:
        edits.update(models=[algorithm], hyperparams={algorithm: overrides})
    if isinstance(where, dict):             # train it where it trained before (the server, Kaggle, a runner)
        edits["where"] = {algorithm: where[algorithm]} if algorithm in where else {}
    steps[gate.kind] = {"action": "approve", "plan": edits}
    return {"direction": direction, "algorithm": algorithm, "overrides": overrides, "steps": steps,
            "training_kind": gate.kind,
            "before": {k: fit.get(k) for k in ("metric", "train", "cv", "test", "gap", "verdict", "severity")},
            "before_params": ({"imbalance": rare["before_strategy"],
                               "decision threshold": "tuned" if rare["before_threshold"] else "0.5"}
                              if rare else row.params or {})}


def _rare_class_fix(gate: ApprovalRequest) -> dict:
    """The next way to handle a rare class after the one this run used."""
    before = ((gate.decision or {}).get("actions") or {}).get("imbalance") or {}
    strategy = before.get("strategy") or "auto"
    binary = bool(((gate.payload or {}).get("imbalance_info") or {}).get("binary"))
    return {"strategy": NEXT_STRATEGY.get(strategy, "class_weight"), "threshold": binary or bool(before.get("threshold")),
            "before_strategy": strategy, "before_threshold": bool(before.get("threshold"))}


def start(db: Session, ctx: TenantContext, workflow: Workflow, algorithm: str, ip: str | None) -> Workflow:
    plan = plan_fix(db, workflow, algorithm)
    dataset = db.get(Dataset, workflow.dataset_id)
    version = db.get(DatasetVersion, workflow.dataset_version_id)
    if dataset is None or version is None:
        raise NotFound("Dataset version")
    replay = {"parent_id": str(workflow.id), "algorithm": algorithm, "direction": plan["direction"],
              "label": fit_check.fix_label(plan["direction"]), "overrides": plan["overrides"],
              "before": plan["before"], "before_params": plan["before_params"],
              "training_kind": plan["training_kind"], "steps": plan["steps"], "done": [],
              "state": "running", "stopped_reason": None}
    audit.record(db, "workflow.fix_retrain", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="workflow", resource_id=workflow.id,
                 details={"algorithm": algorithm, "direction": plan["direction"], "overrides": plan["overrides"]},
                 ip=ip)
    return wf.start(db, ctx, dataset, version, ip, target_column=workflow.target_column,
                    modality=workflow.modality, replay=replay)


def _context(db: Session, workflow: Workflow) -> TenantContext | None:
    """The person who asked for the fix, as long as they may still approve in this workspace."""
    user = db.get(User, workflow.created_by) if workflow.created_by else None
    workspace = db.get(Workspace, workflow.workspace_id)
    if user is None or workspace is None or not user.is_active:
        return None
    member = db.scalar(select(OrganizationMember).where(OrganizationMember.user_id == user.id,
                                                       OrganizationMember.organization_id == workflow.organization_id))
    if member is None or not has_permission(member.role, "workflow:approve"):
        return None
    return TenantContext(user=user, organization=db.get(Organization, workflow.organization_id), role=member.role,
                         workspace=workspace)


def _stop(db: Session, workflow: Workflow, reason: str) -> None:
    workflow.replay = {**workflow.replay, "state": "stopped", "stopped_reason": reason}
    wf.notify(db, workflow, "approval_needed", f"Fix & retrain needs you: {reason}")
    db.commit()


def advance(db: Session, workflow_id: uuid.UUID) -> None:
    """Answer the question a Fix & retrain run waits on with the original run's answer.
    Called after every job of the run; does nothing for normal runs."""
    from app.services import approvals  # approvals imports workflows, which imports this module lazily

    workflow = db.get(Workflow, workflow_id)
    if workflow is None or not isinstance(workflow.replay, dict) or workflow.replay.get("state") != "running":
        return
    if workflow.status == "completed":
        workflow.replay = {**workflow.replay, "state": "finished"}
        db.commit()
        return
    if workflow.status != "awaiting_approval":
        return
    approval = wf.ensure_approval(db, workflow)
    if approval is None:
        return
    decision = (workflow.replay.get("steps") or {}).get(approval.kind)
    if decision is None or approval.kind in (workflow.replay.get("done") or []):
        return _stop(db, workflow, f"the new run asks '{approval.kind}', which the original run did not answer")
    ctx = _context(db, workflow)
    if ctx is None:
        return _stop(db, workflow, "the person who started it can no longer approve in this workspace")
    workflow.replay = {**workflow.replay, "done": [*(workflow.replay.get("done") or []), approval.kind]}
    db.commit()
    comment = f"Repeated from run {workflow.replay['parent_id'][:8]} by Fix & retrain"
    try:
        approvals.decide(db, ctx, approval, {**decision, "comment": comment}, None)
    except AppError as e:
        db.rollback()
        workflow = db.get(Workflow, workflow_id)
        _stop(db, workflow, f"the answer to '{approval.kind}' could not be repeated ({e})")
    except Exception:  # never break the worker loop over a replay
        logger.exception("Fix & retrain replay failed for workflow %s", workflow_id)
        db.rollback()
        workflow = db.get(Workflow, workflow_id)
        _stop(db, workflow, f"the answer to '{approval.kind}' could not be repeated")


def summary(db: Session, workflow: Workflow) -> dict | None:
    """Shown on the new run: what was fixed, and the old vs new fit of the model."""
    replay = workflow.replay
    if not isinstance(replay, dict):
        return None
    after = None
    row = db.scalar(select(ModelCandidate).where(ModelCandidate.workflow_id == workflow.id,
                                                 ModelCandidate.algorithm == replay.get("algorithm")))
    if row is not None and (row.details or {}).get("fit"):
        fit = row.details["fit"]
        after = {k: fit.get(k) for k in ("metric", "train", "cv", "test", "gap", "verdict", "severity")}
    return {k: replay.get(k) for k in ("parent_id", "algorithm", "direction", "label", "overrides", "before",
                                       "before_params", "state", "stopped_reason")} | {
        "after": after, "after_params": (row.params if row is not None else None)}
