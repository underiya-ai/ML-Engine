import uuid

from sqlalchemy.orm import Session

from app.core.logging import request_id_var
from app.models import AuditLog


def record(
    db: Session,
    action: str,
    *,
    user_id: uuid.UUID | None = None,
    organization_id: uuid.UUID | None = None,
    resource_type: str | None = None,
    resource_id: uuid.UUID | str | None = None,
    details: dict | None = None,
    ip: str | None = None,
) -> None:
    """Audit entry add karta hai; commit caller ke transaction ke saath hota hai."""

    db.add(
        AuditLog(
            action=action,
            user_id=user_id,
            organization_id=organization_id,
            resource_type=resource_type,
            resource_id=str(resource_id) if resource_id else None,
            details=details,
            ip=ip,
            request_id=request_id_var.get(),
        )
    )
