import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse, Response

from app.api.deps import DbSession, client_ip, require
from app.core.errors import BadRequest, NotFound
from app.repositories.tenant import DatasetRepository, DatasetVersionRepository, ProjectRepository, TenantContext
from app.schemas.common import Page
from app.schemas.datasets import (DatasetOut, DatasetUploadOut, DatasetVersionOut, DuplicateOf, ProfileOut,
                                  RefreshProfileRequest)
from app.services import datasets as dataset_service
from app.services import profiles, versions


router = APIRouter(prefix="/datasets", tags=["Datasets, Versions, EDA & Quality"])

Reader = Annotated[TenantContext, Depends(require("dataset:read"))]
Writer = Annotated[TenantContext, Depends(require("dataset:write"))]
VersionQuery = Annotated[int | None, Query(ge=1, description="Version number; default latest")]
TargetQuery = Annotated[str | None, Query(max_length=255)]

MEDIA_TYPES = {"csv": "text/csv", "parquet": "application/vnd.apache.parquet"}


def _dataset(db, ctx, dataset_id: uuid.UUID):
    dataset = DatasetRepository(db, ctx).get_in_workspace(dataset_id)
    if dataset is None:
        raise NotFound("Dataset")
    return dataset


def _profile(db, ctx, dataset_id, version, kind, target=None, refresh=False) -> dict:
    dataset = _dataset(db, ctx, dataset_id)
    v = dataset_service.get_version(db, ctx, dataset, version)
    return profiles.to_out(profiles.get_or_compute(db, ctx, dataset, v, kind, target, refresh), v)


def _download(dataset, version, fmt: str):
    try:
        path = versions.export_path(dataset, version, fmt)
    except ValueError as e:
        raise BadRequest(str(e))
    stem = dataset.name.rsplit(".", 1)[0]
    suffix = "" if version.version == 1 and fmt == "csv" else f"_v{version.version}_{version.label}"
    return FileResponse(path, media_type=MEDIA_TYPES[fmt], filename=f"{stem}{suffix}.{fmt}")


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

@router.post("/upload", response_model=DatasetUploadOut, status_code=status.HTTP_201_CREATED)
def upload(
    request: Request,
    ctx: Writer,
    db: DbSession,
    file: UploadFile = File(...),
    project_id: uuid.UUID | None = Form(default=None),
):
    """The original file is saved as v1, with its SHA-256, encoding and schema."""
    if project_id and ProjectRepository(db, ctx).get(project_id) is None:
        raise NotFound("Project")

    dataset, version, duplicate = dataset_service.upload(
        db, ctx, filename=file.filename, stream=file.file, project_id=project_id, ip=client_ip(request)
    )
    db.commit()
    out = DatasetUploadOut.model_validate(
        {**DatasetOut.model_validate(dataset).model_dump(), "version": DatasetVersionOut.model_validate(version)}
    )
    if duplicate is not None:
        out.duplicate_of = DuplicateOf(dataset_id=duplicate.dataset_id, version=duplicate.version)
    return out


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
    """Deletes the dataset together with ALL its versions, profiles and workflows."""
    dataset_service.delete(db, ctx, _dataset(db, ctx, dataset_id), client_ip(request))
    db.commit()


# ---------------------------------------------------------------------------
# Versions
# ---------------------------------------------------------------------------

@router.get("/{dataset_id}/versions", response_model=list[DatasetVersionOut])
def list_versions(dataset_id: uuid.UUID, ctx: Reader, db: DbSession):
    """All versions, oldest first. parent_version_id gives the lineage."""
    dataset = _dataset(db, ctx, dataset_id)
    return DatasetVersionRepository(db, ctx).list_for_dataset(dataset.id)


@router.get("/{dataset_id}/versions/compare")
def compare_versions(dataset_id: uuid.UUID, ctx: Reader, db: DbSession,
                     a: int = Query(..., ge=1), b: int = Query(..., ge=1)):
    dataset = _dataset(db, ctx, dataset_id)
    result = versions.diff(dataset_service.get_version(db, ctx, dataset, a),
                           dataset_service.get_version(db, ctx, dataset, b))
    db.commit()  # persists the schema if a legacy v1 was filled in just now
    return result


@router.get("/{dataset_id}/versions/{version}", response_model=DatasetVersionOut)
def get_version(dataset_id: uuid.UUID, version: int, ctx: Reader, db: DbSession):
    return dataset_service.get_version(db, ctx, _dataset(db, ctx, dataset_id), version)


@router.get("/{dataset_id}/versions/{version}/preview")
def preview_version(dataset_id: uuid.UUID, version: int, ctx: Reader, db: DbSession,
                    rows: int = Query(20, ge=1, le=200)):
    return dataset_service.preview(dataset_service.get_version(db, ctx, _dataset(db, ctx, dataset_id), version), rows)


@router.get("/{dataset_id}/versions/{version}/images/{row}/thumbnail")
def image_thumbnail(dataset_id: uuid.UUID, version: int, row: int, ctx: Reader, db: DbSession,
                    size: int = Query(256, ge=32, le=512)):
    """Image datasets: a small JPEG of one image (re-encoded; the uploaded file is never served as is)."""
    dataset = _dataset(db, ctx, dataset_id)
    data = dataset_service.thumbnail(dataset, dataset_service.get_version(db, ctx, dataset, version), row, size)
    return Response(content=data, media_type="image/jpeg",
                    headers={"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"})


@router.get("/{dataset_id}/versions/{version}/download")
def download_version(dataset_id: uuid.UUID, version: int, ctx: Reader, db: DbSession,
                     format: Literal["csv", "parquet"] = "csv"):
    dataset = _dataset(db, ctx, dataset_id)
    return _download(dataset, dataset_service.get_version(db, ctx, dataset, version), format)


@router.post("/{dataset_id}/versions/{version}/refresh", response_model=ProfileOut)
def refresh_profile(dataset_id: uuid.UUID, version: int, body: RefreshProfileRequest, ctx: Writer, db: DbSession):
    """Discard the saved result and compute again (e.g. after an analyzer change, or for fresh LLM insights)."""
    return _profile(db, ctx, dataset_id, version, body.kind, body.target, refresh=True)


# ---------------------------------------------------------------------------
# Profiles: EDA, Data Quality, AI Insights, YData report (all saved per version)
# ---------------------------------------------------------------------------

@router.get("/{dataset_id}/profile", response_model=ProfileOut)
def automatic_eda(dataset_id: uuid.UUID, ctx: Reader, db: DbSession, version: VersionQuery = None,
                  target: TargetQuery = None):
    """Automatic EDA (no LLM). Computed and saved on first request, served instantly afterwards."""
    return _profile(db, ctx, dataset_id, version, "eda", target)


@router.get("/{dataset_id}/quality", response_model=ProfileOut)
def data_quality(dataset_id: uuid.UUID, ctx: Reader, db: DbSession, version: VersionQuery = None,
                 target: TargetQuery = None):
    """Data Quality report: rule-based findings + explainable score."""
    return _profile(db, ctx, dataset_id, version, "quality", target)


@router.post("/{dataset_id}/insights", response_model=ProfileOut)
def ai_insights(dataset_id: uuid.UUID, ctx: Reader, db: DbSession, version: VersionQuery = None):
    """Profile Extractor + Summary Agent (LLM). Does not change the data. The result is saved."""
    return _profile(db, ctx, dataset_id, version, "insights")


@router.get("/{dataset_id}/report")
def profile_report(dataset_id: uuid.UUID, ctx: Reader, db: DbSession, version: VersionQuery = None):
    """YData profiling HTML report (saved)."""
    out = _profile(db, ctx, dataset_id, version, "report")
    if out["status"] == "running":  # a worker is building it (big file): the page asks again
        return JSONResponse({"status": "running"}, status_code=status.HTTP_202_ACCEPTED)
    return FileResponse(profiles.artifact_path(db, out["id"]), media_type="text/html")


# ---------------------------------------------------------------------------
# Deprecated (kept for the Phase 1 frontend): these use the latest version
# ---------------------------------------------------------------------------

@router.get("/{dataset_id}/preview", deprecated=True)
def preview(dataset_id: uuid.UUID, ctx: Reader, db: DbSession, rows: int = Query(20, ge=1, le=200)):
    dataset = _dataset(db, ctx, dataset_id)
    return dataset_service.preview(dataset_service.get_version(db, ctx, dataset, None), rows)


@router.get("/{dataset_id}/download", deprecated=True)
def download(dataset_id: uuid.UUID, ctx: Reader, db: DbSession):
    """The original (v1) file, exactly as uploaded."""
    dataset = _dataset(db, ctx, dataset_id)
    return _download(dataset, dataset_service.get_version(db, ctx, dataset, 1), "csv")


@router.get("/{dataset_id}/eda", deprecated=True)
def automatic_eda_legacy(dataset_id: uuid.UUID, ctx: Reader, db: DbSession, target: TargetQuery = None):
    return _profile(db, ctx, dataset_id, None, "eda", target)["result"]
