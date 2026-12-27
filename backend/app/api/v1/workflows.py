import uuid
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, Request, status
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel, Field

from app.api.deps import DbSession, client_ip, require
from app.core.errors import NotFound
from app.repositories.tenant import DatasetRepository, TenantContext, WorkflowRepository
from app.schemas.common import Page
from app.schemas.datasets import ResumeWorkflowRequest, StartWorkflowRequest, WorkflowListItem
from app.services import datasets as dataset_service
from app.services import versions
from app.services import model_export
from app.services import models as model_service
from app.services import workflows as workflow_service
from app.services import fit_fix
from app.ml import fit_check


router = APIRouter(prefix="/workflows", tags=["Workflows"])

Reader = Annotated[TenantContext, Depends(require("workflow:read"))]
Writer = Annotated[TenantContext, Depends(require("workflow:write"))]
Approver = Annotated[TenantContext, Depends(require("workflow:approve"))]


def _workflow(db, ctx, workflow_id: uuid.UUID):
    workflow = WorkflowRepository(db, ctx).get_in_workspace(workflow_id)
    if workflow is None:
        raise NotFound("Workflow")
    return workflow


@router.post("", status_code=status.HTTP_201_CREATED)
def start_workflow(body: StartWorkflowRequest, request: Request, ctx: Writer, db: DbSession):
    """
    Orchestrator: modality router → Tabular Lead Agent (profiler, quality, column roles,
    problem identification), then pauses for review. version None -> the latest version that
    can start a run (graph result tables are skipped).
    """
    dataset = DatasetRepository(db, ctx).get_in_workspace(body.dataset_id)
    if dataset is None:
        raise NotFound("Dataset")
    version = dataset_service.get_version(db, ctx, dataset, body.version)
    if body.version is None:
        version = workflow_service.start_version(db, version)
    workflow = workflow_service.start(db, ctx, dataset, version, client_ip(request),
                                      target_column=body.target_column, modality=body.modality)
    return workflow_service.snapshot(db, workflow)


@router.get("", response_model=Page[WorkflowListItem])
def list_workflows(
    ctx: Reader, db: DbSession,
    dataset_id: uuid.UUID | None = None,
    limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
):
    items, total = WorkflowRepository(db, ctx).list(limit, offset, dataset_id)
    for item in items:
        workflow_service.mark_if_stale(db, item)
    return Page(items=items, total=total, limit=limit, offset=offset)


@router.get("/{workflow_id}")
def get_workflow(workflow_id: uuid.UUID, ctx: Reader, db: DbSession):
    return workflow_service.snapshot(db, _workflow(db, ctx, workflow_id))


@router.post("/{workflow_id}/resume")
def resume_workflow(
    workflow_id: uuid.UUID, body: ResumeWorkflowRequest, request: Request, ctx: Approver, db: DbSession
):
    """
    Continues with the user's review: target column + columns to remove, then
    missing values + outliers (parallel) → cleaning → encoding → scaling.
    """
    extra = {"target_column": body.target_column} if "target_column" in body.model_fields_set else {}
    workflow = workflow_service.resume(
        db, ctx, _workflow(db, ctx, workflow_id), body.selected_columns_to_remove, client_ip(request), **extra
    )
    return workflow_service.snapshot(db, workflow)


class CancelRequest(BaseModel):
    comment: str | None = Field(default=None, max_length=2000)


@router.post("/{workflow_id}/retry")
def retry_workflow(workflow_id: uuid.UUID, request: Request, ctx: Writer, db: DbSession):
    """Failed run only: continues from the last checkpoint; finished agents do not run again."""
    workflow = workflow_service.retry(db, ctx, _workflow(db, ctx, workflow_id), client_ip(request))
    return workflow_service.snapshot(db, workflow)


@router.post("/{workflow_id}/cancel")
def cancel_workflow(workflow_id: uuid.UUID, request: Request, ctx: Writer, db: DbSession,
                    body: CancelRequest | None = None):
    """
    Paused, failed or queued run -> cancelled (its open approval too). A running run stops at
    its next safe point (between steps / training trials). Versions and models already made stay.
    """
    workflow = workflow_service.cancel(db, ctx, _workflow(db, ctx, workflow_id), client_ip(request),
                                       comment=body.comment if body else None)
    return workflow_service.snapshot(db, workflow)


@router.get("/{workflow_id}/events")
def list_events(workflow_id: uuid.UUID, ctx: Reader, db: DbSession, after: int = Query(0, ge=0),
                limit: int = Query(500, ge=1, le=1000)):
    """Live log, oldest first. Pass the last seq you have as `after` to get only new lines."""
    return workflow_service.events_after(db, _workflow(db, ctx, workflow_id), after, limit)


@router.get("/{workflow_id}/models")
def list_models(workflow_id: uuid.UUID, ctx: Reader, db: DbSession):
    """Leaderboard: every model of the run, best first (live while training runs)."""
    return model_service.leaderboard(db, _workflow(db, ctx, workflow_id))


@router.get("/{workflow_id}/models/{algorithm}/download")
def download_model(workflow_id: uuid.UUID, algorithm: str, ctx: Reader, db: DbSession):
    """The fitted pipeline (preprocessing + model) as a joblib file."""
    path = model_service.model_file(db, _workflow(db, ctx, workflow_id), algorithm)
    return FileResponse(path, media_type="application/octet-stream", filename=f"{algorithm}.joblib")


@router.get("/{workflow_id}/models/{algorithm}/export")
def export_model(workflow_id: uuid.UUID, algorithm: str, ctx: Reader, db: DbSession):
    """Download for notebook: the fitted model in a ZIP that runs in Jupyter, Colab, Kaggle or a script."""
    path, filename = model_service.export_file(db, _workflow(db, ctx, workflow_id), algorithm)
    return FileResponse(path, filename=filename, media_type="application/zip",
                        background=BackgroundTask(model_export.remove_later, path))


@router.get("/{workflow_id}/models/{algorithm}/fix")
def preview_fix(workflow_id: uuid.UUID, algorithm: str, ctx: Reader, db: DbSession):
    """Fix & retrain, before it starts: the problem found and the new settings the model would get."""
    plan = fit_fix.plan_fix(db, _workflow(db, ctx, workflow_id), algorithm)
    return {k: plan[k] for k in ("algorithm", "direction", "overrides", "before", "before_params")} | {
        "label": fit_check.fix_label(plan["direction"])}


@router.post("/{workflow_id}/models/{algorithm}/fix", status_code=status.HTTP_201_CREATED)
def fix_and_retrain(workflow_id: uuid.UUID, algorithm: str, request: Request, ctx: Approver, db: DbSession):
    """Fix & retrain: a new run on the same data that repeats this run's answers, with only this model
    and settings moved against the over- or underfitting the fit check found. Returns the new run."""
    child = fit_fix.start(db, ctx, _workflow(db, ctx, workflow_id), algorithm, client_ip(request))
    db.refresh(child)
    return workflow_service.snapshot(db, child)


@router.get("/{workflow_id}/agents")
def list_agent_runs(workflow_id: uuid.UUID, ctx: Reader, db: DbSession):
    """Every agent execution of the workflow, oldest first (retries and resumes included)."""
    return workflow_service.agent_runs(db, _workflow(db, ctx, workflow_id))


@router.get("/{workflow_id}/artifacts/{stage}")
def download_artifact(workflow_id: uuid.UUID, stage: str, ctx: Reader, db: DbSession,
                      format: Literal["csv", "parquet"] = "csv"):
    """stage = cleaned | encoded | scaled. Each stage is a dataset version (downloaded as CSV by default)."""
    workflow = _workflow(db, ctx, workflow_id)
    version = workflow_service.artifact_version(db, workflow, stage)

    if version is None:  # Phase 1 workflow: legacy CSV file
        path = workflow_service.legacy_artifact_path(workflow, stage)
        if not path or not Path(path).exists():
            raise NotFound("Artifact")
        return FileResponse(path, media_type="text/csv", filename=f"{stage}.csv")

    dataset = DatasetRepository(db, ctx).get_in_workspace(workflow.dataset_id)
    path = versions.export_path(dataset, version, format)
    return FileResponse(path, media_type="text/csv" if format == "csv" else "application/vnd.apache.parquet",
                        filename=f"{stage}.{format}")
