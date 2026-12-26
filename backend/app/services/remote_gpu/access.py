"""
Who may use a remote GPU, and with which account (Phase 7R).

Three locks, all needed:
    1. the workspace allows remote compute (an admin turns it on; default off);
    2. the user who approves the training plan has connected their OWN account;
    3. that approval explicitly consents to sending the training data to the provider.

The run always uses the approver's account (Kaggle allows personal use only), looked up again in
the worker from the approval record, never copied into the workflow state. Read from the database
every time, so an admin who turns remote compute off stops it for workflows that have not reached
training yet.
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import BadRequest
from app.db.session import get_sessionmaker
from app.models import ApprovalRequest, ComputeConnection, Workflow, Workspace
from app.services.remote_gpu.provider import Credentials
from app.services.remote_gpu.secrets import SecretError, unprotect

PROVIDER = "kaggle"
REMOTE_OFF = ("Remote GPU training is off for this workspace. An admin can turn on 'Remote GPU' under the "
              "workspace name.")
NOT_CONNECTED = ("Connect your own Kaggle account first (Settings, Connected accounts). A run always uses the "
                 "account of the person who approves the training plan.")


def workspace_allows(state) -> bool:
    with get_sessionmaker()() as db:
        allowed = db.scalar(select(Workspace.remote_compute)
                            .join(Workflow, Workflow.workspace_id == Workspace.id)
                            .where(Workflow.id == uuid.UUID(state.workflow_id)))
    return bool(allowed)


def live_payload(db: Session, workspace_id, payload):
    """A gate payload with today's workspace switch: the payload was saved when the gate opened, and an
    admin may have turned Remote GPU on (or off) since then. The decision is checked again anyway."""
    remote = (payload or {}).get("remote") if isinstance(payload, dict) else None
    if not isinstance(remote, dict):
        return payload
    enabled = bool(db.scalar(select(Workspace.remote_compute).where(Workspace.id == workspace_id)))
    return {**payload, "remote": {**remote, "workspace_enabled": enabled,
                                  "off_reason": None if enabled else REMOTE_OFF}}


def connection(db: Session, organization_id, user_id, provider: str = PROVIDER) -> ComputeConnection | None:
    return db.scalar(select(ComputeConnection).where(ComputeConnection.organization_id == organization_id,
                                                     ComputeConnection.user_id == user_id,
                                                     ComputeConnection.provider == provider))


def require_connection(db: Session, organization_id, user_id) -> ComputeConnection:
    """At approval time: the approver must have a verified connection."""
    found = connection(db, organization_id, user_id)
    if found is None or found.verified_at is None:
        raise BadRequest(NOT_CONNECTED, code="remote_not_connected",
                         details=[{"column": "where", "reason": NOT_CONNECTED}])
    return found


def credentials(found: ComputeConnection) -> Credentials:
    return Credentials(kind=found.token_kind, token=unprotect(found.token_encrypted),
                       username=found.external_username)


def approver_credentials(state, kind: str) -> Credentials:
    """In the worker: the account of whoever approved this gate. Raises RuntimeError with advice."""
    with get_sessionmaker()() as db:
        workflow_id = uuid.UUID(state.workflow_id)
        approval = db.scalar(select(ApprovalRequest)
                             .where(ApprovalRequest.workflow_id == workflow_id, ApprovalRequest.kind == kind,
                                    ApprovalRequest.status == "approved")
                             .order_by(ApprovalRequest.decided_at.desc()).limit(1))
        if approval is None or approval.decided_by is None:
            raise RuntimeError("No approval of the training plan was found, so there is no account to run on")
        found = connection(db, approval.organization_id, approval.decided_by)
        if found is None:
            raise RuntimeError("The approver's Kaggle account was disconnected after the approval. "
                               "Connect it again and retry, or choose CPU.")
        try:
            return credentials(found)
        except SecretError as exc:
            raise RuntimeError(f"The saved Kaggle token cannot be read on this server ({exc}). "
                               "Connect the account again.") from None


def mark(db: Session, found: ComputeConnection, error: str | None) -> None:
    found.last_error = error[:500] if error else None
    if error is None:
        found.verified_at = datetime.now(timezone.utc)
