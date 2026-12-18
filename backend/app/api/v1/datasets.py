import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile, status
from fastapi.responses import FileResponse

from app.api.deps import DbSession, client_ip, require
from app.core.errors import NotFound
from app.repositories.tenant import DatasetRepository, ProjectRepository, TenantContext
from app.schemas.common import Page
from app.schemas.datasets import DatasetOut
from app.services import datasets as dataset_service


router = APIRouter(prefix="/datasets", tags=["Datasets, EDA & Insights"])

Reader = Annotated[TenantContext, Depends(require("dataset:read"))]
Writer = Annotated[TenantContext, Depends(require("dataset:write"))]


def _dataset(db, ctx, dataset_id: uuid.UUID):
    dataset = DatasetRepository(db, ctx).get_in_workspace(dataset_id)
    if dataset is None:
        raise NotFound("Dataset")
    return dataset


@router.post("/upload", response_model=DatasetOut, status_code=status.HTTP_201_CREATED)
def upload(
    request: Request,
    ctx: Writer,
    db: DbSession,
    file: UploadFile = File(...),
    project_id: uuid.UUID | None = Form(default=None),
):
    if project_id and ProjectRepository(db, ctx).get(project_id) is None:
        raise NotFound("Project")

    dataset = dataset_service.upload(
        db, ctx, filename=file.filename, stream=file.file, project_id=project_id, ip=client_ip(request)
    )
    db.commit()
    return dataset


@router.get("", response_model=Page[DatasetOut])
def list_datasets(
    ctx: Reader, db: DbSession,
    project_id: uuid.UUID | None = None,
    limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
):
    items, total = DatasetRepository(db, ctx).list(limit, offset, project_id)
    return Page(items=items, total=total, limit=limit, offset=offset)


@router.get("/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: uuid.UUID, ctx: Reader, db: DbSession):
    return _dataset(db, ctx, dataset_id)


@router.delete("/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_dataset(dataset_id: uuid.UUID, request: Request, ctx: Writer, db: DbSession):
    dataset_service.delete(db, ctx, _dataset(db, ctx, dataset_id), client_ip(request))
    db.commit()


@router.get("/{dataset_id}/preview")
def preview(dataset_id: uuid.UUID, ctx: Reader, db: DbSession, rows: int = Query(20, ge=1, le=200)):
    return dataset_service.preview(_dataset(db, ctx, dataset_id), rows)


@router.get("/{dataset_id}/download")
def download(dataset_id: uuid.UUID, ctx: Reader, db: DbSession):
    dataset = _dataset(db, ctx, dataset_id)
    return FileResponse(dataset_service.file_path(dataset), media_type="text/csv", filename=dataset.name)


@router.get("/{dataset_id}/eda")
def automatic_eda(dataset_id: uuid.UUID, ctx: Reader, db: DbSession, target: str | None = None):
    """Automatic EDA: koi LLM nahi, pure pandas."""
    dataset = _dataset(db, ctx, dataset_id)
    result = dataset_service.eda(db, dataset, target)
    db.commit()  # rows/columns update
    return result


@router.post("/{dataset_id}/insights")
def ai_insights(dataset_id: uuid.UUID, ctx: Reader, db: DbSession, refresh: bool = False):
    """Profile Extractor + Summary Agent (LLM). Data nahi badalta."""
    return dataset_service.insights(_dataset(db, ctx, dataset_id), refresh)


@router.get("/{dataset_id}/report")
def profile_report(dataset_id: uuid.UUID, ctx: Reader, db: DbSession, refresh: bool = False):
    """YData profiling HTML report."""
    path = dataset_service.profile_report(_dataset(db, ctx, dataset_id), refresh)
    return FileResponse(path, media_type="text/html")
