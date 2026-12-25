"""
"Use this model as an API" in one step, from a training run's leaderboard:
register the model (or reuse its existing registration), make that version the production
version, and create an API key that can call this model only.

The key is returned once, like any API key. The steps reuse the registry and key services,
so their checks (trained file present, roles, audit records) all apply.
"""

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import ModelVersion, RegisteredModel
from app.repositories.tenant import TenantContext
from app.services import api_keys, registry


def _existing(db: Session, ctx: TenantContext, workflow_id: uuid.UUID, algorithm: str):
    """This run's model, if it is already registered in the workspace."""
    return db.execute(
        select(RegisteredModel, ModelVersion)
        .join(ModelVersion, ModelVersion.model_id == RegisteredModel.id)
        .where(RegisteredModel.organization_id == ctx.organization_id,
               RegisteredModel.workspace_id == ctx.workspace_id,
               ModelVersion.workflow_id == workflow_id, ModelVersion.algorithm == algorithm)
        .order_by(ModelVersion.created_at.desc())
    ).first()


def input_kind(card: dict) -> str:
    """Which endpoint the model takes: records (JSON rows), forecast (a horizon) or image (files)."""
    if card.get("problem_type") == "forecasting":
        return "forecast"
    if any(col.get("kind") == "image" for col in card.get("input_schema") or []):
        return "image"
    return "records"


def create(db: Session, ctx: TenantContext, *, workflow_id: uuid.UUID, algorithm: str, name: str,
           key_name: str | None, expires_days: int | None, ip: str | None) -> dict:
    found = _existing(db, ctx, workflow_id, algorithm)
    if found is not None:
        model, version = found
        number, reused = version.version, True
    else:
        out = registry.register(db, ctx, workflow_id=workflow_id, algorithm=algorithm, name=name,
                                description=None, ip=ip)
        model = registry.get_model(db, ctx, uuid.UUID(out["model"]["id"]))
        number, reused = out["version"]["version"], False

    version = registry.get_version(db, model, number)
    if version.stage != "production":
        registry.set_stage(db, ctx, model.id, number, "production", ip)

    key = api_keys.create(db, ctx, (key_name or f"{model.name} API").strip()[:120], expires_days, ip,
                          model_id=model.id)
    card = registry.card(db, ctx, model.id, number)
    kind = input_kind(card)
    path = {"records": "predict", "forecast": "forecast", "image": "predict-image"}[kind]
    return {
        "model": registry.model_dict(db, model),
        "version": number,
        "reused_registration": reused,
        "key": key,
        "input_kind": kind,
        # Without ?version= the call always uses the production version: a later model promoted
        # to production is picked up without changing the caller
        "endpoint": f"/api/v1/models/{model.id}/{path}",
        "example_record": card.get("example_record"),
        "forecast_horizon": (card.get("forecast") or {}).get("horizon"),
        "batch_endpoint": f"/api/v1/models/{model.id}/predict-file" if kind == "records" else None,
    }
