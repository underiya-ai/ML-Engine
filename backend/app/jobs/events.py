"""
Live workflow log. Graph nodes run in worker threads without a request session, so
every event is written in its own short transaction and is visible immediately.
"""

import logging
import uuid

from app.db.session import get_sessionmaker
from app.models import WorkflowEvent


logger = logging.getLogger(__name__)


def emit(workflow_id, organization_id, message: str, *, step: str | None = None, level: str = "info",
         data: dict | None = None) -> None:
    if not workflow_id or not organization_id:
        return  # used outside a workflow (unit tests)
    try:
        with get_sessionmaker()() as db:
            db.add(WorkflowEvent(workflow_id=uuid.UUID(str(workflow_id)), organization_id=uuid.UUID(str(organization_id)),
                                 message=message[:2000], step=step, level=level, data=data))
            db.commit()
    except Exception:  # the log must never break the run it describes
        logger.exception("Could not write workflow event")


def emit_for(state, message: str, **kwargs) -> None:
    emit(getattr(state, "workflow_id", None), getattr(state, "organization_id", None), message, **kwargs)
