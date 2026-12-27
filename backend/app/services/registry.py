"""
Model registry: register trained candidates as named, versioned models; stages; model cards;
export; and inference on a registered version.

Every query is filtered by organization AND workspace. A version's file is a copy inside the
registry folder with its SHA-256 in the database, checked before each load.
"""

import io
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.errors import BadRequest, Conflict, Forbidden, NotFound
from app.core.json_utils import to_jsonable
from app.core.permissions import has_permission
from app.ml import inference
from app.ml.catalog import describe
from app.ml.timeseries import bundle as ts_bundle
from app.models import ModelCandidate, ModelVersion, PredictionRequest, RegisteredModel, Workflow
from app.repositories.tenant import TenantContext, WorkflowRepository
from app.services import audit
from app.services.storage import get_storage
from app.services.tabular_io import replace_with_retry


DEPLOY_STAGES = ("production", "archived")
FORECASTING = "forecasting"
ANOMALY = "anomaly_detection"
CARD_HISTORY = 120  # recent points kept in the model card, for the forecast chart


@dataclass(frozen=True)
class Caller:
    """Who is calling an inference endpoint: a signed-in user or a workspace API key."""
    organization_id: uuid.UUID
    workspace_id: uuid.UUID
    source: str
    user_id: uuid.UUID | None = None
    api_key_id: uuid.UUID | None = None


def registry_key(organization_id, workspace_id, model_id, version: int) -> str:
    return f"{organization_id}/{workspace_id}/models/{model_id}/v{version}.joblib"


def _get_model(db: Session, organization_id, workspace_id, model_id: uuid.UUID) -> RegisteredModel:
    model = db.scalar(select(RegisteredModel).where(
        RegisteredModel.id == model_id, RegisteredModel.organization_id == organization_id,
        RegisteredModel.workspace_id == workspace_id))
    if model is None:
        raise NotFound("Model")
    return model


def get_model(db: Session, ctx: TenantContext, model_id: uuid.UUID) -> RegisteredModel:
    return _get_model(db, ctx.organization_id, ctx.workspace_id, model_id)


def _versions(db: Session, model: RegisteredModel) -> list[ModelVersion]:
    return db.scalars(select(ModelVersion).where(ModelVersion.model_id == model.id)
                      .order_by(ModelVersion.version.desc())).all()


def get_version(db: Session, model: RegisteredModel, version: int) -> ModelVersion:
    row = db.scalar(select(ModelVersion).where(ModelVersion.model_id == model.id, ModelVersion.version == version))
    if row is None:
        raise NotFound("Model version")
    return row


# ---------------------------------------------------------------------------
# Serialization (never exposes storage keys)
# ---------------------------------------------------------------------------

def version_dict(row: ModelVersion) -> dict:
    return {
        "id": str(row.id), "version": row.version, "algorithm": row.algorithm,
        "label": describe(row.algorithm)[0], "stage": row.stage, "metric": row.metric,
        "cv_mean": row.cv_mean, "cv_std": row.cv_std, "test_metrics": row.test_metrics,
        "workflow_id": str(row.workflow_id) if row.workflow_id else None, "mlflow_run_id": row.mlflow_run_id,
        "input_schema": row.signature.get("input_schema"), "size_bytes": row.size_bytes,
        "created_at": row.created_at, "updated_at": row.updated_at,
    }


def model_dict(db: Session, model: RegisteredModel, with_versions: bool = False) -> dict:
    versions = _versions(db, model)
    production = next((v for v in versions if v.stage == "production"), None)
    out = {
        "id": str(model.id), "name": model.name, "description": model.description,
        "problem_type": model.problem_type, "created_at": model.created_at, "updated_at": model.updated_at,
        "version_count": len(versions), "latest_version": versions[0].version if versions else None,
        "production_version": production.version if production else None,
    }
    if with_versions:
        out["versions"] = [version_dict(v) for v in versions]
    return out


def list_models(db: Session, ctx: TenantContext) -> list[dict]:
    rows = db.scalars(select(RegisteredModel).where(
        RegisteredModel.organization_id == ctx.organization_id, RegisteredModel.workspace_id == ctx.workspace_id)
        .order_by(RegisteredModel.updated_at.desc())).all()
    return [model_dict(db, m) for m in rows]


# ---------------------------------------------------------------------------
# Register
# ---------------------------------------------------------------------------

def _copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    import os
    os.close(fd)
    shutil.copyfile(src, tmp)
    replace_with_retry(Path(tmp), dest)


def register(db: Session, ctx: TenantContext, *, workflow_id: uuid.UUID, algorithm: str, name: str,
             description: str | None, ip: str | None) -> dict:
    workflow = WorkflowRepository(db, ctx).get_in_workspace(workflow_id)
    if workflow is None:
        raise NotFound("Workflow")
    candidate = db.scalar(select(ModelCandidate).where(ModelCandidate.workflow_id == workflow.id,
                                                       ModelCandidate.algorithm == algorithm))
    if candidate is None or candidate.status != "trained" or not candidate.artifact_key:
        raise BadRequest(f"'{algorithm}' has no trained model file in this workflow", code="not_trained")
    storage = get_storage()
    source = storage.path(candidate.artifact_key)
    if not source.exists():
        raise Conflict("The trained model file is missing from storage", code="model_file_missing")
    bundle = joblib.load(source)  # our own file, written by the evaluation node

    name = name.strip()
    model = db.scalar(select(RegisteredModel).where(
        RegisteredModel.organization_id == ctx.organization_id, RegisteredModel.workspace_id == ctx.workspace_id,
        RegisteredModel.name == name).with_for_update())
    if model is None:
        model = RegisteredModel(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id, name=name,
                                description=description, problem_type=bundle["problem_type"],
                                created_by=ctx.user.id)
        db.add(model)
        db.flush()
    elif model.problem_type != bundle["problem_type"]:
        raise Conflict(f"'{name}' is a {model.problem_type} model; this one is {bundle['problem_type']}",
                       code="problem_type_mismatch")
    else:
        same = db.scalar(select(ModelVersion).where(ModelVersion.model_id == model.id,
                                                    ModelVersion.workflow_id == workflow.id,
                                                    ModelVersion.algorithm == algorithm))
        if same is not None:
            raise Conflict(f"This model is already registered as '{name}' version {same.version}",
                           code="already_registered")
        if description:
            model.description = description

    number = (db.scalar(select(func.max(ModelVersion.version)).where(ModelVersion.model_id == model.id)) or 0) + 1
    key = registry_key(ctx.organization_id, ctx.workspace_id, model.id, number)
    dest = storage.path(key)
    _copy(source, dest)

    details = candidate.details or {}
    version = ModelVersion(
        organization_id=ctx.organization_id, model_id=model.id, version=number, workflow_id=workflow.id,
        algorithm=algorithm, artifact_key=key, sha256=inference.sha256_of(dest), size_bytes=dest.stat().st_size,
        metric=candidate.metric, cv_mean=candidate.cv_mean, cv_std=candidate.cv_std,
        test_metrics=candidate.test_metrics,
        signature=to_jsonable({
            "problem_type": bundle["problem_type"], "target": bundle.get("target"),
            "classes": [str(c) for c in bundle["classes"]] if bundle.get("classes") else None,
            "input_schema": inference.bundle_schema(bundle), "features": bundle["features"],
            "feature_plan": bundle.get("feature_plan") or [], "legacy_file": "input_schema" not in bundle,
            **({"forecast": _forecast_signature(bundle)} if bundle["problem_type"] == FORECASTING else {}),
            **({"anomaly": _anomaly_signature(bundle)} if bundle["problem_type"] == ANOMALY else {}),
        }),
        library_versions=bundle.get("library_versions") or {},
        training_info=to_jsonable({
            "dataset_id": str(workflow.dataset_id), "dataset_version_id": str(workflow.dataset_version_id),
            "params": candidate.params, "trials": candidate.trials, "rank": candidate.rank,
            "fit_seconds": candidate.fit_seconds, "importance": details.get("importance"),
        }),
        mlflow_run_id=candidate.mlflow_run_id, created_by=ctx.user.id,
    )
    db.add(version)
    model.updated_at = datetime.now(timezone.utc)
    audit.record(db, "model.registered", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="model", resource_id=model.id,
                 details={"version": number, "algorithm": algorithm, "workflow_id": str(workflow.id)}, ip=ip)
    db.commit()
    return {"model": model_dict(db, model), "version": version_dict(version)}


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------

def set_stage(db: Session, ctx: TenantContext, model_id: uuid.UUID, number: int, stage: str,
              ip: str | None) -> dict:
    needed = "model:deploy" if stage in DEPLOY_STAGES else "model:write"
    if not has_permission(ctx.role, needed):
        raise Forbidden(f"Your role '{ctx.role}' cannot move a model to '{stage}' (needs '{needed}')")
    model = db.scalar(select(RegisteredModel).where(
        RegisteredModel.id == model_id, RegisteredModel.organization_id == ctx.organization_id,
        RegisteredModel.workspace_id == ctx.workspace_id).with_for_update())
    if model is None:
        raise NotFound("Model")
    version = get_version(db, model, number)
    previous = version.stage
    archived = []
    if stage == "production" and previous != "production":
        current = db.scalars(select(ModelVersion).where(ModelVersion.model_id == model.id,
                                                        ModelVersion.stage == "production")).all()
        for row in current:  # one production version per model (also a unique index)
            row.stage = "archived"
            archived.append(row.version)
        db.flush()
    version.stage = stage
    model.updated_at = datetime.now(timezone.utc)
    audit.record(db, "model.stage_changed", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="model", resource_id=model.id,
                 details={"version": number, "from": previous, "to": stage, "archived": archived}, ip=ip)
    db.commit()
    return {"model": model_dict(db, model, with_versions=True), "archived_versions": archived}


# ---------------------------------------------------------------------------
# Card and export
# ---------------------------------------------------------------------------

def _forecast_signature(bundle: dict) -> dict:
    return {"horizon": bundle["horizon"], "max_horizon": ts_bundle.max_horizon(bundle),
            "frequency": bundle["frequency"], "freq_alias": bundle["freq_alias"],
            "last_timestamp": bundle["last_timestamp"], "series": bundle.get("series") or {},
            "history": {k: v[-CARD_HISTORY:] for k, v in (bundle.get("history") or {}).items()}}


def _anomaly_signature(bundle: dict) -> dict:
    return {"threshold": bundle["threshold"], "share": bundle["share"], "numeric": bundle["numeric"],
            "categorical": bundle["categorical"], "evaluation_label": bundle.get("evaluation_label")}


def _anomaly_usage(model: RegisteredModel, v: ModelVersion) -> dict:
    return {
        "api": f"POST /api/v1/models/{model.id}/predict?version={v.version}  "
               "with header X-API-Key and body {\"records\": [<example_record>]}  "
               "-> anomaly_score (0-1), is_anomaly, reasons per row",
        "python": ("import joblib, pandas as pd\n"
                   f"bundle = joblib.load('{model.name}-v{v.version}.joblib')\n"
                   "raw = bundle['detector'].raw_scores(pd.DataFrame(rows)[bundle['features']])\n"
                   "is_anomaly = raw >= bundle['threshold']  # higher raw score = more unusual"),
        "note": "Only load model files you trust: joblib files can run code when loaded.",
    }


def _forecast_usage(model: RegisteredModel, v: ModelVersion) -> dict:
    info = v.signature.get("forecast") or {}
    return {
        "api": f"POST /api/v1/models/{model.id}/forecast?version={v.version}  "
               f"with header X-API-Key and body {{\"horizon\": {info.get('horizon', 7)}}}",
        "python": ("import joblib\n"
                   f"bundle = joblib.load('{model.name}-v{v.version}.joblib')\n"
                   "values = bundle['forecaster'].predict(bundle['horizon'])  # steps after bundle['last_timestamp']"),
        "note": "Only load model files you trust: joblib files can run code when loaded.",
    }


def card(db: Session, ctx: TenantContext, model_id: uuid.UUID, number: int) -> dict:
    model = get_model(db, ctx, model_id)
    v = get_version(db, model, number)
    schema = v.signature.get("input_schema") or []
    example = {c["name"]: c.get("example") for c in schema}
    forecasting = v.signature.get("problem_type") == FORECASTING
    return {
        "forecast": v.signature.get("forecast"),
        "anomaly": v.signature.get("anomaly"),
        "model": {"id": str(model.id), "name": model.name, "description": model.description},
        "version": version_dict(v),
        "problem_type": v.signature.get("problem_type"), "target": v.signature.get("target"),
        "classes": v.signature.get("classes"), "input_schema": schema,
        "engineered_features": v.signature.get("feature_plan"), "model_features": v.signature.get("features"),
        "legacy_file": v.signature.get("legacy_file", False),
        "training": v.training_info, "library_versions": v.library_versions, "sha256": v.sha256,
        "warnings": inference.version_warnings(v.library_versions),
        "example_record": example,
        "usage": _forecast_usage(model, v) if forecasting else _anomaly_usage(model, v)
        if v.signature.get("problem_type") == ANOMALY else {
            "api": f"POST /api/v1/models/{model.id}/predict?version={v.version}  "
                   "with header X-API-Key and body {\"records\": [<example_record>]}",
            "python": ("import joblib, pandas as pd\n"
                       f"bundle = joblib.load('{model.name}-v{v.version}.joblib')\n"
                       "# columns: bundle['features']; engineered features: bundle['feature_plan']\n"
                       "pred = bundle['pipeline'].predict(pd.DataFrame(rows)[bundle['features']])"),
            "note": "Only load model files you trust: joblib files can run code when loaded.",
        },
    }


def model_file(db: Session, ctx: TenantContext, model_id: uuid.UUID, number: int) -> tuple[Path, str]:
    model = get_model(db, ctx, model_id)
    v = get_version(db, model, number)
    path = get_storage().path(v.artifact_key)
    if not path.exists():
        raise NotFound("Model file")
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in model.name)[:60] or "model"
    return path, f"{safe}-v{v.version}.joblib"


def export_file(db: Session, ctx: TenantContext, model_id: uuid.UUID, number: int) -> tuple[Path, str]:
    """The notebook-ready ZIP of one version (its file is checked against the stored sha256 first)."""
    from app.services import model_export

    model = get_model(db, ctx, model_id)
    v = get_version(db, model, number)
    path = get_storage().path(v.artifact_key)
    if not path.exists():
        raise NotFound("Model file")
    bundle = inference.load_verified(path, v.sha256, get_settings().model_cache_size)
    scores = {f"cv_{v.metric}": v.cv_mean, **{f"holdout_{k}": val for k, val in (v.test_metrics or {}).items()}}
    out = model_export.build(path, bundle, name=model.name, version=v.version, scores=scores)
    return out, f"{model_export.folder_name(model.name, v.version)}.zip"


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def resolve(db: Session, caller: Caller, model_id: uuid.UUID, number: int | None) -> tuple[RegisteredModel, ModelVersion]:
    model = _get_model(db, caller.organization_id, caller.workspace_id, model_id)
    if number is None:
        version = db.scalar(select(ModelVersion).where(ModelVersion.model_id == model.id,
                                                       ModelVersion.stage == "production"))
        if version is None:
            raise Conflict("This model has no production version; pass ?version=N or promote one",
                           code="no_production_version")
        return model, version
    version = get_version(db, model, number)
    if version.stage == "archived":
        raise Conflict(f"Version {number} is archived", code="version_archived")
    return model, version


def predict(db: Session, caller: Caller, model_id: uuid.UUID, number: int | None, frame: pd.DataFrame,
            batch: bool = False) -> tuple[dict, dict]:
    model, version = resolve(db, caller, model_id, number)
    if model.problem_type == FORECASTING:
        raise BadRequest("This is a forecasting model: use /forecast with a horizon", code="use_forecast")
    started = time.perf_counter()
    result = inference.predict(_load(version), frame)
    from app.services import monitoring  # Phase 9: kept only when the workspace allows it
    monitoring.keep_samples(db, caller.workspace_id, model, frame)
    return _record(db, caller, model, version, rows=len(frame), started=started, batch=batch), result


def forecast(db: Session, caller: Caller, model_id: uuid.UUID, number: int | None, horizon: int) -> tuple[dict, dict]:
    model, version = resolve(db, caller, model_id, number)
    if model.problem_type != FORECASTING:
        raise BadRequest("Only forecasting models have /forecast; use /predict", code="not_forecasting")
    started = time.perf_counter()
    bundle = _load(version)
    rows = ts_bundle.forecast(bundle, horizon)
    meta = _record(db, caller, model, version, rows=horizon, started=started, batch=False)
    return meta, {"target": bundle["target"], "frequency": bundle["frequency"],
                  "last_timestamp": bundle["last_timestamp"], "forecast": rows,
                  "interval_note": "80% / 95% intervals come from the model's backtest errors"}


def _load(version: ModelVersion) -> dict:
    return inference.load_verified(get_storage().path(version.artifact_key), version.sha256,
                                   get_settings().model_cache_size)


def _record(db: Session, caller: Caller, model: RegisteredModel, version: ModelVersion, *, rows: int, started: float,
            batch: bool) -> dict:
    latency = round((time.perf_counter() - started) * 1000, 2)
    db.add(PredictionRequest(organization_id=caller.organization_id, model_version_id=version.id,
                             source=caller.source, user_id=caller.user_id, api_key_id=caller.api_key_id,
                             rows=rows, latency_ms=latency, batch=batch))
    db.commit()
    return {"model_id": str(model.id), "model": model.name, "version": version.version, "stage": version.stage,
            "problem_type": model.problem_type, "rows": rows, "latency_ms": latency,
            "warnings": inference.version_warnings(version.library_versions)}


def usage(db: Session, ctx: TenantContext, model_id: uuid.UUID) -> dict:
    model = get_model(db, ctx, model_id)
    rows = db.execute(select(ModelVersion.version, func.count(PredictionRequest.id), func.sum(PredictionRequest.rows),
                             func.avg(PredictionRequest.latency_ms), func.max(PredictionRequest.created_at))
                      .join(PredictionRequest, PredictionRequest.model_version_id == ModelVersion.id)
                      .where(ModelVersion.model_id == model.id).group_by(ModelVersion.version)).all()
    return {"versions": [{"version": v, "requests": n, "rows": int(r or 0),
                          "avg_latency_ms": round(float(a), 2) if a is not None else None, "last_used": last}
                         for v, n, r, a, last in rows]}
