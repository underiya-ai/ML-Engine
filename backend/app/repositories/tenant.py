"""
Tenant-scoped repositories.

Har query yahan se jaati hai aur HAMESHA organization_id se filter hoti hai.
Doosri organization ka record maango to None milta hai -> API 404 deti hai
(403 nahi, taaki record ke hone ka bhi pata na chale).
"""

import uuid
from dataclasses import dataclass
from typing import Generic, TypeVar

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Dataset, Organization, Project, User, Workflow, Workspace


@dataclass(frozen=True)
class TenantContext:
    user: User
    organization: Organization
    role: str
    workspace: Workspace

    @property
    def organization_id(self) -> uuid.UUID:
        return self.organization.id

    @property
    def workspace_id(self) -> uuid.UUID:
        return self.workspace.id


ModelT = TypeVar("ModelT", Dataset, Workflow, Project, Workspace)


class TenantRepository(Generic[ModelT]):
    model: type[ModelT]

    def __init__(self, db: Session, ctx: TenantContext):
        self.db = db
        self.ctx = ctx

    def _base(self):
        return select(self.model).where(self.model.organization_id == self.ctx.organization_id)

    def get(self, id_: uuid.UUID) -> ModelT | None:
        return self.db.scalar(self._base().where(self.model.id == id_))

    def add(self, obj: ModelT) -> ModelT:
        # Galti se doosre tenant me likhna impossible
        obj.organization_id = self.ctx.organization_id
        self.db.add(obj)
        self.db.flush()
        return obj

    def delete(self, obj: ModelT) -> None:
        assert obj.organization_id == self.ctx.organization_id
        self.db.delete(obj)

    def _page(self, stmt, limit: int, offset: int) -> tuple[list[ModelT], int]:
        total = self.db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
        items = self.db.scalars(stmt.order_by(self.model.created_at.desc()).limit(limit).offset(offset)).all()
        return list(items), total


class WorkspaceRepository(TenantRepository[Workspace]):
    model = Workspace

    def list(self, limit: int = 100, offset: int = 0):
        return self._page(self._base(), limit, offset)

    def get_by_name(self, name: str) -> Workspace | None:
        return self.db.scalar(self._base().where(Workspace.name == name))


class ProjectRepository(TenantRepository[Project]):
    model = Project

    def list(self, workspace_id: uuid.UUID, limit: int = 50, offset: int = 0):
        return self._page(self._base().where(Project.workspace_id == workspace_id), limit, offset)


class DatasetRepository(TenantRepository[Dataset]):
    model = Dataset

    def get_in_workspace(self, id_: uuid.UUID) -> Dataset | None:
        return self.db.scalar(
            self._base().where(Dataset.id == id_, Dataset.workspace_id == self.ctx.workspace_id)
        )

    def list(self, limit: int = 50, offset: int = 0, project_id: uuid.UUID | None = None):
        stmt = self._base().where(Dataset.workspace_id == self.ctx.workspace_id)
        if project_id:
            stmt = stmt.where(Dataset.project_id == project_id)
        return self._page(stmt, limit, offset)


class WorkflowRepository(TenantRepository[Workflow]):
    model = Workflow

    def get_in_workspace(self, id_: uuid.UUID) -> Workflow | None:
        return self.db.scalar(
            self._base().where(Workflow.id == id_, Workflow.workspace_id == self.ctx.workspace_id)
        )

    def list(self, limit: int = 50, offset: int = 0, dataset_id: uuid.UUID | None = None):
        stmt = self._base().where(Workflow.workspace_id == self.ctx.workspace_id)
        if dataset_id:
            stmt = stmt.where(Workflow.dataset_id == dataset_id)
        return self._page(stmt, limit, offset)
