"""
Local runners (Phase 10): a user's own computer runs hyperparameter searches for trainings that
user approved. The runner calls this server over HTTPS (no port opens on the user's computer):

    hello -> claim a task -> download its training rows -> progress (heartbeat, best results so far,
    a few log lines; the answer says whether the user pressed Stop) -> finish

Everything a runner sends is data: results are checked by app.ml.search on the server before they
reach the leaderboard, and log lines are shortened and shown as the runner's words.
"""

import hashlib
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.core.errors import BadRequest, Forbidden, NotFound, Unauthorized
from app.jobs import events
from app.models import ComputeRunner, OrganizationMember, RunnerTask, User
from app.services.storage import get_storage

TOKEN_PREFIX = "mlr_"
ONLINE_SECONDS = 60          # a runner asks for work every few seconds; quiet this long = offline
STALE_SECONDS = 120          # a running task with no heartbeat this long goes back to the queue
SEEN_WRITE_SECONDS = 15      # last_seen_at is written at most this often
MAX_EVENTS, MAX_EVENT_CHARS = 20, 300
MAX_RESULTS = 50
MAX_RUNNERS_PER_USER = 10


def _now() -> datetime:
    return datetime.now(timezone.utc)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def online(runner: ComputeRunner) -> bool:
    return bool(runner.last_seen_at and runner.revoked_at is None
                and (_now() - runner.last_seen_at).total_seconds() <= ONLINE_SECONDS)


def describe(runner: ComputeRunner) -> dict:
    return {"id": runner.id, "name": runner.name, "token_prefix": runner.token_prefix, "info": runner.info or {},
            "created_at": runner.created_at, "last_seen_at": runner.last_seen_at, "online": online(runner)}


# --- the user's side ----------------------------------------------------------------------------

def mine(db: Session, organization_id, user_id) -> list[ComputeRunner]:
    return db.scalars(select(ComputeRunner).where(
        ComputeRunner.organization_id == organization_id, ComputeRunner.user_id == user_id,
        ComputeRunner.revoked_at.is_(None)).order_by(ComputeRunner.created_at)).all()


def create(db: Session, organization_id, user_id, name: str) -> tuple[ComputeRunner, str]:
    name = (name or "").strip()[:80]
    if not name:
        raise BadRequest("Give the runner a name, for example the computer's name", code="invalid_name")
    if len(mine(db, organization_id, user_id)) >= MAX_RUNNERS_PER_USER:
        raise BadRequest(f"You can have up to {MAX_RUNNERS_PER_USER} runners; remove one first",
                         code="too_many_runners")
    token = TOKEN_PREFIX + secrets.token_urlsafe(32)
    runner = ComputeRunner(organization_id=organization_id, user_id=user_id, name=name,
                           token_hash=hash_token(token), token_prefix=token[:12], info={})
    db.add(runner)
    db.flush()
    return runner, token


def revoke(db: Session, organization_id, user_id, runner_id) -> None:
    runner = db.get(ComputeRunner, runner_id)
    if runner is None or runner.organization_id != organization_id or runner.user_id != user_id \
            or runner.revoked_at is not None:
        raise NotFound("Runner")
    runner.revoked_at = _now()
    # Its running task goes back to the queue (another runner of this user can take it)
    for task in db.scalars(select(RunnerTask).where(RunnerTask.runner_id == runner.id,
                                                    RunnerTask.status == "running")):
        task.status, task.runner_id, task.heartbeat_at = "queued", None, None
    db.flush()


def require_runner(db: Session, organization_id, user_id) -> None:
    """At approval time: "My computer" needs at least one runner of the approver."""
    if not mine(db, organization_id, user_id):
        raise BadRequest("You chose 'My computer', but you have no runner yet. Add one on the Compute page "
                         "and start it on your computer, or choose Server.", code="no_runner")


def any_online(db: Session, organization_id, user_id) -> bool:
    return any(online(r) for r in mine(db, organization_id, user_id))


# --- the runner's side --------------------------------------------------------------------------

def authenticate(db: Session, token: str | None) -> ComputeRunner:
    if not token or not token.startswith(TOKEN_PREFIX):
        raise Unauthorized("Runner token missing or not valid")
    runner = db.scalar(select(ComputeRunner).where(ComputeRunner.token_hash == hash_token(token)))
    if runner is None or runner.revoked_at is not None:
        raise Unauthorized("Runner token missing or not valid")
    user = db.get(User, runner.user_id)
    member = db.scalar(select(OrganizationMember).where(OrganizationMember.organization_id == runner.organization_id,
                                                        OrganizationMember.user_id == runner.user_id))
    if user is None or not user.is_active or user.approval_status != "approved" or member is None:
        raise Forbidden("The owner of this runner can no longer use this organization", code="runner_owner_inactive")
    now = _now()
    if runner.last_seen_at is None or (now - runner.last_seen_at).total_seconds() > SEEN_WRITE_SECONDS:
        runner.last_seen_at = now
    return runner


INFO_KEYS = ("cpus", "python", "platform", "runner_version", "libraries")


def hello(db: Session, runner: ComputeRunner, info: dict) -> dict:
    clean = {}
    for key in INFO_KEYS:
        value = (info or {}).get(key)
        if key == "libraries" and isinstance(value, dict):
            clean[key] = {str(k)[:40]: str(v)[:40] for k, v in list(value.items())[:20]}
        elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
            clean[key] = value if not isinstance(value, str) else value[:120]
    runner.info = clean
    runner.last_seen_at = _now()
    return describe(runner)


def _requeue_stale(db: Session) -> None:
    cutoff = _now() - timedelta(seconds=STALE_SECONDS)
    for task in db.scalars(select(RunnerTask).where(RunnerTask.status == "running",
                                                    or_(RunnerTask.heartbeat_at.is_(None),
                                                        RunnerTask.heartbeat_at < cutoff))
                           .with_for_update(skip_locked=True)):
        task.status, task.runner_id, task.heartbeat_at = "queued", None, None
        events.emit(task.workflow_id, task.organization_id,
                    "Your computer stopped answering: the search goes back to the queue", step="training",
                    level="warning")
    db.flush()                       # the claim below must see these (autoflush is off)


def claim(db: Session, runner: ComputeRunner) -> RunnerTask | None:
    """The oldest queued task of trainings this runner's owner approved (one task per call)."""
    _requeue_stale(db)
    task = db.scalar(select(RunnerTask).where(
        RunnerTask.status == "queued", RunnerTask.user_id == runner.user_id,
        RunnerTask.organization_id == runner.organization_id, RunnerTask.cancel_requested.is_(False))
        .order_by(RunnerTask.created_at).limit(1).with_for_update(skip_locked=True))
    if task is None:
        return None
    now = _now()
    task.status, task.runner_id, task.heartbeat_at = "running", runner.id, now
    task.started_at = task.started_at or now
    task.attempts += 1
    events.emit(task.workflow_id, task.organization_id, f"Your computer ({runner.name}) started the search",
                step="training", level="progress", data={"remote": "local", "state": "running"})
    return task


def task_of(db: Session, runner: ComputeRunner, task_id) -> RunnerTask:
    task = db.get(RunnerTask, task_id)
    if task is None or task.runner_id != runner.id or task.status != "running":
        raise NotFound("Task")
    return task


def data_file(task: RunnerTask) -> Path:
    path = get_storage().path(task.data_key) / "train.parquet"
    if not path.is_file():
        raise NotFound("Task data")
    return path


def _results(results) -> list | None:
    if results is None:
        return None
    if not isinstance(results, list) or len(results) > MAX_RESULTS:
        raise BadRequest("results must be a list of at most 50 objects", code="invalid_results")
    return results


def progress(db: Session, task: RunnerTask, lines: list, results) -> bool:
    """Heartbeat + the best results so far + log lines. Returns True when the user asked to stop."""
    task.heartbeat_at = _now()
    clean = _results(results)
    if clean is not None:
        task.results = clean
    for line in (lines or [])[:MAX_EVENTS]:
        if isinstance(line, dict) and isinstance(line.get("message"), str):
            level = line.get("level") if line.get("level") in ("info", "progress", "warning") else "info"
            events.emit(task.workflow_id, task.organization_id,
                        f"Your computer: {line['message'][:MAX_EVENT_CHARS]}", step="training", level=level)
    return bool(task.cancel_requested)


def finish(db: Session, task: RunnerTask, results, error: str | None) -> None:
    clean = _results(results)
    if clean is not None:
        task.results = clean
    task.status = "failed" if error else "done"
    task.error = str(error)[:1000] if error else None
    task.finished_at, task.heartbeat_at = _now(), _now()


# --- the training's side (worker) ---------------------------------------------------------------

def get_or_create_task(db: Session, *, organization_id, workflow_id, user_id, target: str, spec: dict,
                       data_key: str) -> RunnerTask:
    task = db.scalar(select(RunnerTask).where(RunnerTask.workflow_id == workflow_id, RunnerTask.target == target))
    if task is not None and task.status in ("failed", "cancelled"):
        db.delete(task)              # a retry after a failure starts a fresh search
        db.flush()
        task = None
    if task is None:
        task = RunnerTask(id=uuid.uuid4(), organization_id=organization_id, workflow_id=workflow_id, user_id=user_id,
                          target=target, status="queued", spec=spec, data_key=data_key, attempts=0,
                          cancel_requested=False)
        db.add(task)
        db.flush()
    return task
