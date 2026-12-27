import io
from pathlib import Path
import uuid
from typing import Annotated, Any, Literal

import pandas as pd
from fastapi import APIRouter, Depends, File, Header, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials
from starlette.background import BackgroundTask
from pydantic import BaseModel, Field

from app.api.deps import DbSession, _bearer, client_ip, get_current_user, get_tenant_context, require
from app.core.config import get_settings
from app.core.errors import BadRequest, Forbidden, Unauthorized
from app.core.permissions import has_permission
from app.models import MODEL_STAGES
from app.repositories.tenant import TenantContext
from app.services import api_keys, model_api, model_export, registry, tracking, usage


router = APIRouter(prefix="/models", tags=["Models"])
tracking_router = APIRouter(prefix="/tracking", tags=["Models"])

Reader = Annotated[TenantContext, Depends(require("model:read"))]
Writer = Annotated[TenantContext, Depends(require("model:write"))]


class RegisterRequest(BaseModel):
    workflow_id: uuid.UUID
    algorithm: str = Field(min_length=1, max_length=60)
    name: str = Field(min_length=1, max_length=120, pattern=r"^[\w .\-]+$")
    description: str | None = Field(default=None, max_length=2000)


class QuickApiRequest(BaseModel):
    workflow_id: uuid.UUID
    algorithm: str = Field(min_length=1, max_length=60)
    name: str = Field(min_length=1, max_length=120, pattern=r"^[\w .\-]+$")
    key_name: str | None = Field(default=None, max_length=120)
    expires_days: int | None = Field(default=None, ge=1, le=730)


class StageRequest(BaseModel):
    stage: Literal[MODEL_STAGES]  # type: ignore[valid-type]


class PredictRequest(BaseModel):
    records: list[dict[str, Any]] = Field(min_length=1)


class ForecastRequest(BaseModel):
    horizon: int = Field(ge=1, le=365)


def predict_caller(
    model_id: uuid.UUID,
    db: DbSession,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    x_api_key: Annotated[str | None, Header()] = None,
    x_organization_id: Annotated[str | None, Header()] = None,
    x_workspace_id: Annotated[str | None, Header()] = None,
) -> registry.Caller:
    """Inference accepts a workspace API key (X-API-Key) or a signed-in user with 'model:predict'."""
    if x_api_key:
        key = api_keys.authenticate(db, x_api_key, "predict")
        if key is None:
            raise Unauthorized("Invalid, expired or revoked API key")
        if not api_keys.allows_model(key, model_id):
            raise Forbidden("This API key is for another model")
        usage.check_api_key(db, key)
        return registry.Caller(key.organization_id, key.workspace_id, "api_key", api_key_id=key.id)
    user = get_current_user(db, credentials)
    ctx = get_tenant_context(db, user, x_organization_id, x_workspace_id)
    if not has_permission(ctx.role, "model:predict"):
        raise Forbidden(f"Your role '{ctx.role}' cannot perform 'model:predict'")
    return registry.Caller(ctx.organization_id, ctx.workspace_id, "user", user_id=user.id)


Predictor = Annotated[registry.Caller, Depends(predict_caller)]


@tracking_router.get("/status")
def tracking_status(_: Reader):
    """Is MLflow experiment tracking configured on this server?"""
    return tracking.status()


@router.get("")
def list_models(ctx: Reader, db: DbSession):
    return registry.list_models(db, ctx)


@router.post("", status_code=status.HTTP_201_CREATED)
def register_model(body: RegisterRequest, request: Request, ctx: Writer, db: DbSession):
    """Register a trained model from a workflow. An existing name gets a new version."""
    return registry.register(db, ctx, workflow_id=body.workflow_id, algorithm=body.algorithm, name=body.name,
                             description=body.description, ip=client_ip(request))


@router.post("/quick-api", status_code=status.HTTP_201_CREATED)
def quick_api(body: QuickApiRequest, request: Request,
              ctx: Annotated[TenantContext, Depends(require("apikey:manage"))], db: DbSession):
    """
    One step from a trained run to a callable API: register (or reuse), promote to production,
    and create a key for this model only. The key is returned once.
    """
    return model_api.create(db, ctx, workflow_id=body.workflow_id, algorithm=body.algorithm, name=body.name,
                            key_name=body.key_name, expires_days=body.expires_days, ip=client_ip(request))


@router.get("/{model_id}")
def get_model(model_id: uuid.UUID, ctx: Reader, db: DbSession):
    return registry.model_dict(db, registry.get_model(db, ctx, model_id), with_versions=True)


@router.get("/{model_id}/usage")
def model_usage(model_id: uuid.UUID, ctx: Reader, db: DbSession):
    return registry.usage(db, ctx, model_id)


@router.get("/{model_id}/drift")
def model_drift(model_id: uuid.UUID, ctx: Reader, db: DbSession,
                source: Annotated[Literal["dataset", "predictions"], Query()] = "dataset",
                dataset_id: uuid.UUID | None = None, dataset_version: Annotated[int | None, Query(ge=1)] = None,
                version: Annotated[int | None, Query(ge=1)] = None):
    """Compare a dataset (or the rows sent to the model) with the model's training data."""
    from app.services import monitoring
    report = monitoring.drift_report(db, ctx, model_id, version=version, dataset_id=dataset_id,
                                     dataset_version=dataset_version, use_samples=source == "predictions")
    report["kept_prediction_rows"] = monitoring.sample_count(db, model_id)
    return report


@router.post("/{model_id}/versions/{version}/stage")
def set_stage(model_id: uuid.UUID, version: int, body: StageRequest, request: Request, ctx: Writer,
              db: DbSession):
    """staging / none: members. production / archived: admins ('model:deploy')."""
    return registry.set_stage(db, ctx, model_id, version, body.stage, client_ip(request))


@router.get("/{model_id}/versions/{version}/card")
def model_card(model_id: uuid.UUID, version: int, ctx: Reader, db: DbSession):
    return registry.card(db, ctx, model_id, version)


@router.get("/{model_id}/versions/{version}/download")
def download(model_id: uuid.UUID, version: int, ctx: Reader, db: DbSession):
    path, filename = registry.model_file(db, ctx, model_id, version)
    return FileResponse(path, filename=filename, media_type="application/octet-stream")


@router.get("/{model_id}/versions/{version}/export")
def export(model_id: uuid.UUID, version: int, ctx: Reader, db: DbSession):
    """Download for notebook: a ZIP that runs the model in Jupyter, Colab, Kaggle or a script."""
    path, filename = registry.export_file(db, ctx, model_id, version)
    return FileResponse(path, filename=filename, media_type="application/zip",
                        background=BackgroundTask(model_export.remove_later, path))


@router.post("/{model_id}/predict")
def predict(model_id: uuid.UUID, body: PredictRequest, caller: Predictor, db: DbSession,
            version: Annotated[int | None, Query(ge=1)] = None):
    """JSON rows in, predictions out. No version: the production version."""
    limit = get_settings().predict_max_rows
    if len(body.records) > limit:
        raise BadRequest(f"At most {limit} records per request; use /predict-file for more", code="too_many_rows")
    meta, result = registry.predict(db, caller, model_id, version, pd.DataFrame.from_records(body.records))
    return {**meta, **result}


@router.post("/{model_id}/forecast")
def forecast(model_id: uuid.UUID, body: ForecastRequest, caller: Predictor, db: DbSession,
             version: Annotated[int | None, Query(ge=1)] = None):
    """Forecasting models: the next `horizon` steps after the training data, with 80% / 95% intervals."""
    meta, result = registry.forecast(db, caller, model_id, version, body.horizon)
    return {**meta, **result}


@router.post("/{model_id}/predict-image")
def predict_image(model_id: uuid.UUID, caller: Predictor, db: DbSession, files: list[UploadFile] = File(...),
                  version: Annotated[int | None, Query(ge=1)] = None):
    """Image models: up to N image files in, one prediction per file out (in the same order)."""
    from app.ml.vision import images

    settings = get_settings()
    if len(files) > settings.image_predict_max_files:
        raise BadRequest(f"At most {settings.image_predict_max_files} images per request", code="too_many_files")
    max_bytes = settings.image_predict_max_mb * 1024 * 1024
    blobs, names = [], []
    for upload in files:
        raw = upload.file.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise BadRequest(f"'{upload.filename}' is larger than {settings.image_predict_max_mb} MB",
                             code="file_too_large")
        try:
            images.inspect(raw)                 # the same guards as the upload: pixel limit, full decode
        except images.BadImage as exc:
            raise BadRequest(f"'{upload.filename}': {exc}", code="invalid_image")
        blobs.append(raw)
        names.append(Path(upload.filename or "image").name[:200])
    meta, result = registry.predict(db, caller, model_id, version, pd.DataFrame({"image": blobs}),
                                    batch=len(blobs) > 1)
    for name, row in zip(names, result["predictions"]):
        row["file"] = name
    return {**meta, **result}


@router.post("/{model_id}/predict-file")
def predict_file(model_id: uuid.UUID, caller: Predictor, db: DbSession, file: UploadFile = File(...),
                 version: Annotated[int | None, Query(ge=1)] = None):
    """CSV in, the same CSV with prediction columns out."""
    settings = get_settings()
    max_bytes = settings.predict_file_max_mb * 1024 * 1024
    raw = file.file.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise BadRequest(f"File is larger than {settings.predict_file_max_mb} MB", code="file_too_large")
    try:
        frame = pd.read_csv(io.BytesIO(raw), low_memory=False)
    except Exception as exc:  # noqa: BLE001 - any parse error is the caller's input
        raise BadRequest(f"Could not read the CSV: {exc}", code="invalid_file")
    if len(frame) > settings.predict_file_max_rows:
        raise BadRequest(f"At most {settings.predict_file_max_rows} rows per file", code="too_many_rows")
    meta, result = registry.predict(db, caller, model_id, version, frame, batch=True)

    out = frame.copy()
    rows = result["predictions"]
    if rows and "cluster" in rows[0]:
        out["cluster"] = [r["cluster"] for r in rows]
    elif rows and "anomaly_score" in rows[0]:
        out["anomaly_score"] = [r["anomaly_score"] for r in rows]
        out["is_anomaly"] = [r["is_anomaly"] for r in rows]
        out["reasons"] = ["; ".join(r.get("reasons") or []) for r in rows]
    else:
        out["prediction"] = [r["prediction"] for r in rows]
        if rows and "probabilities" in rows[0]:
            for label in rows[0]["probabilities"]:
                out[f"probability_{label}"] = [r["probabilities"][label] for r in rows]
    buffer = io.StringIO()
    out.to_csv(buffer, index=False)
    name = f"predictions-{meta['model']}-v{meta['version']}.csv".replace(" ", "_")
    return StreamingResponse(iter([buffer.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{name}"',
                                      "X-Model-Version": str(meta["version"]),
                                      "X-Rows": str(meta["rows"])})
