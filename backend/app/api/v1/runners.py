"""
Local runners (Phase 10).

/runners        the signed-in user's own runners: list, add (the token is shown once), remove, download
/runner/...     called by the runner program with X-Runner-Token: hello, claim, data, progress, finish
"""

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, Response, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.api.deps import DbSession, require
from app.core.config import get_settings
from app.models import ComputeRunner
from app.repositories.tenant import TenantContext
from app.services import audit, runner_bundle, runners

router = APIRouter(tags=["Runners"])

Approver = Annotated[TenantContext, Depends(require("workflow:approve"))]


class CreateRunnerRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)


@router.get("/runners")
def list_runners(ctx: Approver, db: DbSession):
    return [runners.describe(r) for r in runners.mine(db, ctx.organization_id, ctx.user.id)]


@router.post("/runners", status_code=status.HTTP_201_CREATED)
def create_runner(body: CreateRunnerRequest, ctx: Approver, db: DbSession):
    """The token is returned once; only its hash is stored."""
    runner, token = runners.create(db, ctx.organization_id, ctx.user.id, body.name)
    audit.record(db, "runner.created", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="runner", resource_id=runner.id, details={"name": runner.name})
    db.commit()
    return {"runner": runners.describe(runner), "token": token}


@router.delete("/runners/{runner_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_runner(runner_id: uuid.UUID, ctx: Approver, db: DbSession):
    runners.revoke(db, ctx.organization_id, ctx.user.id, runner_id)
    audit.record(db, "runner.revoked", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="runner", resource_id=runner_id)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/runners/download")
def download_runner(ctx: Approver):
    data = runner_bundle.build_zip(get_settings().public_base_url.rstrip("/"))
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="MLEngineRunner.zip"'})


# --- the runner program ---------------------------------------------------------------------------

def current_runner(db: DbSession, x_runner_token: Annotated[str | None, Header()] = None) -> ComputeRunner:
    runner = runners.authenticate(db, x_runner_token)
    db.commit()
    return runner


Runner = Annotated[ComputeRunner, Depends(current_runner)]


class HelloRequest(BaseModel):
    info: dict[str, Any] = Field(default_factory=dict)


class ProgressRequest(BaseModel):
    lines: list[dict[str, Any]] = Field(default_factory=list, max_length=100)
    results: list[dict[str, Any]] | None = Field(default=None, max_length=runners.MAX_RESULTS)


class FinishRequest(BaseModel):
    results: list[dict[str, Any]] | None = Field(default=None, max_length=runners.MAX_RESULTS)
    error: str | None = Field(default=None, max_length=2000)


@router.post("/runner/hello")
def runner_hello(body: HelloRequest, runner: Runner, db: DbSession):
    out = runners.hello(db, runner, body.info)
    db.commit()
    return out


@router.post("/runner/claim")
def runner_claim(runner: Runner, db: DbSession):
    task = runners.claim(db, runner)
    db.commit()
    if task is None:
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    return {"id": task.id, "spec": task.spec}


@router.get("/runner/tasks/{task_id}/data")
def runner_data(task_id: uuid.UUID, runner: Runner, db: DbSession):
    task = runners.task_of(db, runner, task_id)
    return FileResponse(runners.data_file(task), media_type="application/octet-stream", filename="train.parquet")


@router.post("/runner/tasks/{task_id}/progress")
def runner_progress(task_id: uuid.UUID, body: ProgressRequest, runner: Runner, db: DbSession):
    task = runners.task_of(db, runner, task_id)
    cancel = runners.progress(db, task, body.lines, body.results)
    db.commit()
    return {"cancel": cancel}


@router.post("/runner/tasks/{task_id}/finish")
def runner_finish(task_id: uuid.UUID, body: FinishRequest, runner: Runner, db: DbSession):
    task = runners.task_of(db, runner, task_id)
    runners.finish(db, task, body.results, body.error)
    db.commit()
    return {"ok": True}
