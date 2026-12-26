import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, status
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError

from app.api.deps import DbSession, client_ip, require
from app.core.errors import BadRequest, Conflict, NotFound
from app.models import PredictionSample, Project, RegisteredModel, Workspace
from app.repositories.tenant import ProjectRepository, TenantContext, WorkspaceRepository
from app.schemas.common import Page
from app.schemas.tenancy import ProjectIn, ProjectOut, WorkspaceIn, WorkspaceOut, WorkspaceUpdate
from app.services import audit


router = APIRouter(tags=["Workspaces & Projects"])

Reader = Annotated[TenantContext, Depends(require("workspace:read"))]
WsWriter = Annotated[TenantContext, Depends(require("workspace:write"))]
ProjReader = Annotated[TenantContext, Depends(require("project:read"))]
ProjWriter = Annotated[TenantContext, Depends(require("project:write"))]


def _commit_unique(db, message: str):
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise Conflict(message)


@router.get("/workspaces", response_model=Page[WorkspaceOut])
def list_workspaces(ctx: Reader, db: DbSession, limit: int = Query(100, ge=1, le=200), offset: int = Query(0, ge=0)):
    items, total = WorkspaceRepository(db, ctx).list(limit, offset)
    return Page(items=items, total=total, limit=limit, offset=offset)


@router.post("/workspaces", response_model=WorkspaceOut, status_code=status.HTTP_201_CREATED)
def create_workspace(body: WorkspaceIn, request: Request, ctx: WsWriter, db: DbSession):
    ws = WorkspaceRepository(db, ctx).add(Workspace(name=body.name.strip()))
    audit.record(db, "workspace.create", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="workspace", resource_id=ws.id, ip=client_ip(request))
    _commit_unique(db, "A workspace with this name already exists")
    return ws


def _workspace(db, ctx, workspace_id) -> Workspace:
    ws = WorkspaceRepository(db, ctx).get(workspace_id)
    if ws is None:
        raise NotFound("Workspace")
    return ws


@router.patch("/workspaces/{workspace_id}", response_model=WorkspaceOut)
def update_workspace(workspace_id: uuid.UUID, body: WorkspaceUpdate, request: Request, ctx: WsWriter,
                     db: DbSession):
    """Rename; allow or stop sending data samples to the LLM provider; allow or stop remote GPU training
    on members' own accounts (admins only)."""
    ws = _workspace(db, ctx, workspace_id)
    if body.name is not None and body.name.strip() != ws.name:
        ws.name = body.name.strip()
        audit.record(db, "workspace.rename", user_id=ctx.user.id, organization_id=ctx.organization_id,
                     resource_type="workspace", resource_id=ws.id, ip=client_ip(request))
    if body.llm_data_sharing is not None and body.llm_data_sharing != ws.llm_data_sharing:
        ws.llm_data_sharing = body.llm_data_sharing
        audit.record(db, "workspace.llm_data_sharing", user_id=ctx.user.id, organization_id=ctx.organization_id,
                     resource_type="workspace", resource_id=ws.id, ip=client_ip(request),
                     details={"enabled": body.llm_data_sharing})
    if body.remote_compute is not None and body.remote_compute != ws.remote_compute:
        ws.remote_compute = body.remote_compute
        audit.record(db, "workspace.remote_compute", user_id=ctx.user.id, organization_id=ctx.organization_id,
                     resource_type="workspace", resource_id=ws.id, ip=client_ip(request),
                     details={"enabled": body.remote_compute})
    if body.log_prediction_inputs is not None and body.log_prediction_inputs != ws.log_prediction_inputs:
        ws.log_prediction_inputs = body.log_prediction_inputs
        audit.record(db, "workspace.log_prediction_inputs", user_id=ctx.user.id,
                     organization_id=ctx.organization_id, resource_type="workspace", resource_id=ws.id,
                     ip=client_ip(request), details={"enabled": body.log_prediction_inputs})
        if not body.log_prediction_inputs:  # switching it off also forgets the rows kept so far
            db.execute(delete(PredictionSample).where(PredictionSample.model_id.in_(
                select(RegisteredModel.id).where(RegisteredModel.workspace_id == ws.id))))
    _commit_unique(db, "A workspace with this name already exists")
    return ws


@router.delete("/workspaces/{workspace_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_workspace(workspace_id: uuid.UUID, request: Request, ctx: WsWriter, db: DbSession):
    repo = WorkspaceRepository(db, ctx)
    ws = _workspace(db, ctx, workspace_id)
    if repo.list(1, 0)[1] <= 1:
        raise BadRequest("An organization must keep at least one workspace")

    from app.models import Dataset
    from sqlalchemy import select
    if db.scalar(select(Dataset.id).where(Dataset.workspace_id == ws.id).limit(1)):
        raise Conflict("Delete or move the datasets in this workspace first")

    repo.delete(ws)
    audit.record(db, "workspace.delete", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="workspace", resource_id=ws.id, ip=client_ip(request))
    db.commit()


@router.get("/workspaces/{workspace_id}/projects", response_model=Page[ProjectOut])
def list_projects(
    workspace_id: uuid.UUID, ctx: ProjReader, db: DbSession,
    limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
):
    _workspace(db, ctx, workspace_id)
    items, total = ProjectRepository(db, ctx).list(workspace_id, limit, offset)
    return Page(items=items, total=total, limit=limit, offset=offset)


@router.post("/workspaces/{workspace_id}/projects", response_model=ProjectOut, status_code=status.HTTP_201_CREATED)
def create_project(workspace_id: uuid.UUID, body: ProjectIn, request: Request, ctx: ProjWriter, db: DbSession):
    _workspace(db, ctx, workspace_id)
    project = ProjectRepository(db, ctx).add(
        Project(workspace_id=workspace_id, name=body.name.strip(), description=body.description)
    )
    audit.record(db, "project.create", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="project", resource_id=project.id, ip=client_ip(request))
    _commit_unique(db, "A project with this name already exists in the workspace")
    return project


def _project(db, ctx, project_id) -> Project:
    project = ProjectRepository(db, ctx).get(project_id)
    if project is None:
        raise NotFound("Project")
    return project


@router.patch("/projects/{project_id}", response_model=ProjectOut)
def update_project(project_id: uuid.UUID, body: ProjectIn, request: Request, ctx: ProjWriter, db: DbSession):
    project = _project(db, ctx, project_id)
    project.name = body.name.strip()
    project.description = body.description
    audit.record(db, "project.update", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="project", resource_id=project.id, ip=client_ip(request))
    _commit_unique(db, "A project with this name already exists in the workspace")
    return project


@router.delete("/projects/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(project_id: uuid.UUID, request: Request, ctx: ProjWriter, db: DbSession):
    project = _project(db, ctx, project_id)
    ProjectRepository(db, ctx).delete(project)
    audit.record(db, "project.delete", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="project", resource_id=project.id, ip=client_ip(request))
    db.commit()
