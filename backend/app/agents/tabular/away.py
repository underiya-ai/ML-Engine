"""
Hyperparameter search away from this server (Phase 10): on the approver's own computer (the ML
Engine runner) or on the approver's Kaggle account (CPU). Only the TRAINING split leaves; what
comes back is checked by app.ml.search (each raw choice inside the model's search space, the
parameters rebuilt here) before it reaches the leaderboard. Final fit and holdout score stay on
this server (the evaluation step), as for models searched here.
"""

import json
import secrets
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from sqlalchemy import select

from app.agents import remote_plan
from app.db.session import get_sessionmaker
from app.jobs import events, signals
from app.jobs.signals import JobStopped
from app.ml import search
from app.ml.models import ALGORITHMS
from app.ml.train import Result
from app.models import ApprovalRequest, RunnerTask
from app.services import runner_bundle, runners
from app.services.remote_gpu import access as remote_access
from app.services.remote_gpu import runner as remote_runner
from app.services.remote_gpu.provider import get_provider
from app.services.storage import get_storage

LOCAL = "local"
KAGGLE = "kaggle"
TASK_TARGET = "tabular_search"
POLL_SECONDS = 2.0
CLAIM_WAIT_SECONDS = 600          # no runner of the approver picked the search up: give up
GRACE_SECONDS = 1800              # on top of the budget, for a slow start or a slow computer
KAGGLE_EXTRA_SECONDS = 600        # Kaggle run limit = budget + this (start-up, writing results)
TEMPLATE = Path(__file__).resolve().parents[2] / "services" / "remote_gpu" / "templates" / "tabular_search.py"
LABELS = {LOCAL: "your computer", KAGGLE: "Kaggle CPU"}


def split(plan: dict, models: list[str]) -> tuple[list[str], list[str], list[str]]:
    where = plan.get("where") or {}
    return ([m for m in models if where.get(m) not in remote_plan.AWAY],
            [m for m in models if where.get(m) == LOCAL], [m for m in models if where.get(m) == KAGGLE])


def _approver(state, kind: str = "training_plan") -> uuid.UUID:
    with get_sessionmaker()() as db:
        approval = db.scalar(select(ApprovalRequest).where(
            ApprovalRequest.workflow_id == uuid.UUID(state.workflow_id), ApprovalRequest.kind == kind,
            ApprovalRequest.status == "approved").order_by(ApprovalRequest.decided_at.desc()).limit(1))
    if approval is None or approval.decided_by is None:
        raise RuntimeError("No approval of the training plan was found, so there is no computer to run on")
    return approval.decided_by


class Away:
    """One training's searches away from this server. on_result is the leaderboard writer.

    The defaults are the tabular training; the time-series training passes its own step, gate,
    model registry, spec maker and input writer (the same search code runs both)."""

    def __init__(self, state, data, plan: dict, metric: str, budget: float, on_result: Callable[[Result], None],
                 upsert: Callable[..., None], *, step: str = "training", kind: str = "training_plan",
                 registry=ALGORITHMS, target: str = TASK_TARGET, make_spec: Callable[[list[str]], dict] | None = None,
                 write: Callable[[Path, dict], None] | None = None):
        self.state, self.data, self.plan, self.metric, self.budget = state, data, plan, metric, budget
        self.on_result, self.upsert = on_result, upsert
        self.step, self.kind, self.registry, self.target = step, kind, registry, target
        self.make_spec, self.write_fn = make_spec, write
        # A short folder: the Kaggle upload nests the code (code/app/ml/timeseries/...), and a deep
        # workflow folder would pass Windows' 260-character path limit
        self.root = (Path(get_storage().path("")) / "away" / uuid.UUID(state.workflow_id).hex
                     / ("search" if step == "training" else step))

    def emit(self, message: str, level: str = "info", data: dict | None = None) -> None:
        events.emit_for(self.state, message, step=self.step, level=level, data=data)

    def spec(self, models: list[str]) -> dict:
        if self.make_spec is not None:
            return self.make_spec(models)
        return search.make_spec(self.data, self.state.approved, models, self.metric, self.plan["cv_folds"],
                                self.budget, self.plan.get("hyperparams") or {}, self.plan.get("imbalance"))

    def write(self, folder: Path, spec: dict) -> None:
        if self.write_fn is not None:
            return self.write_fn(folder, spec)
        search.write_inputs(folder, self.data, spec)

    def mark(self, models: list[str], where: str, phase: str, **extra) -> None:
        for m in models:
            self.upsert(self.state, m, status="training",
                        details={"away": {"where": where, "phase": phase, "since": time.time(), **extra}})

    def fail(self, models: list[str], where: str, reason: str) -> None:
        self.emit(f"Search on {LABELS[where]} failed: {reason}", level="warning")
        for m in models:
            self.on_result(Result(m, status="failed", reason=f"{LABELS[where]}: {reason}"[:500]))

    def apply(self, spec: dict, items, where: str, final: bool, seen: dict) -> set[str]:
        """Checked results -> leaderboard. Returns the models that got a valid result."""
        got = set()
        for item in items if isinstance(items, list) else []:
            algorithm = item.get("algorithm") if isinstance(item, dict) else None
            key = json.dumps(item, sort_keys=True, default=str)
            if not final and seen.get(algorithm) == key:
                got.add(algorithm)
                continue
            try:
                result = search.check_result(spec, item, self.registry)
            except ValueError as exc:
                if algorithm in spec["plan"]["models"]:
                    self.on_result(Result(algorithm, status="failed",
                                          reason=f"{LABELS[where]} returned a result that was refused: {exc}"[:500]))
                self.emit(f"A result from {LABELS[where]} was refused: {str(exc)[:200]}", level="warning")
                continue
            seen[algorithm] = key
            got.add(algorithm)
            if not final and result.status == "trained":
                result.status = "pending"          # still searching: shown as training
            self.on_result(result)
            if final and where == LOCAL:
                self.upsert(self.state, algorithm, details={"away": {"where": where, "phase": "done"}})
        return got

    # --- the user's computer ---------------------------------------------------------------------

    def start_local(self, models: list[str]) -> uuid.UUID:
        spec = self.spec(models)
        folder = self.root / LOCAL
        self.write(folder, spec)
        key = folder.resolve().relative_to(Path(get_storage().path("")).resolve()).as_posix()
        with get_sessionmaker()() as db:
            task = runners.get_or_create_task(db, organization_id=uuid.UUID(self.state.organization_id),
                                              workflow_id=uuid.UUID(self.state.workflow_id),
                                              user_id=_approver(self.state, self.kind), target=self.target, spec=spec,
                                              data_key=key)
            online = runners.any_online(db, task.organization_id, task.user_id)
            task_id, status = task.id, task.status
            db.commit()
        self.mark(models, LOCAL, "waiting" if status == "queued" else "running")
        self.emit("The search of " + ", ".join(self.registry[m].label for m in models) + " waits for your computer"
                  + ("" if online else ": no runner of yours is online now; start it with 'run.cmd run'"),
                  level="progress" if online else "warning", data={"remote": LOCAL, "state": "waiting"})
        return task_id

    def cancel_local(self, task_id: uuid.UUID) -> None:
        with get_sessionmaker()() as db:
            task = db.get(RunnerTask, task_id)
            if task is not None and task.status in ("queued", "running"):
                task.cancel_requested = True
                if task.status == "queued":
                    task.status = "cancelled"
                db.commit()

    def wait_local(self, task_id: uuid.UUID, models: list[str]) -> None:
        seen, phase = {}, None
        while True:
            reason = signals.stop_reason(self.state.workflow_id)
            with get_sessionmaker()() as db:
                task = db.get(RunnerTask, task_id)
                if task is None:
                    return self.fail(models, LOCAL, "the search task was removed")
                if reason:
                    task.cancel_requested = True
                    if task.status == "queued":
                        task.status = "cancelled"
                    db.commit()
                    raise JobStopped(reason)
                status, results, error, spec = task.status, task.results, task.error, task.spec
                created, started = task.created_at, task.started_at
                if status == "running" and phase != "running":
                    phase = "running"
                    self.mark(models, LOCAL, "running", started=started.timestamp() if started else None)
                now = datetime.now(timezone.utc)
                if status == "queued" and started is None and (now - created).total_seconds() > CLAIM_WAIT_SECONDS:
                    task.status, task.error = "cancelled", "no runner picked the search up"
                    db.commit()
                    return self.fail(models, LOCAL, f"no runner of yours picked the search up in "
                                                    f"{CLAIM_WAIT_SECONDS // 60} min. Start the runner on your "
                                                    "computer ('run.cmd run') and retry, or choose Server")
                if started and (now - started).total_seconds() > self.budget + GRACE_SECONDS \
                        and status in ("queued", "running"):
                    task.cancel_requested, task.status, task.error = True, "failed", "took too long"
                    db.commit()
                    return self.fail(models, LOCAL, f"the search did not finish within the budget + "
                                                    f"{GRACE_SECONDS // 60} min")
            if status in ("done", "failed"):
                got = self.apply(spec, results, LOCAL, final=True, seen={})
                missing = [m for m in models if m not in got]
                if missing:
                    self.fail(missing, LOCAL, error or "the computer sent no result for this model")
                elif error:
                    self.emit(f"Your computer ended with: {error[:300]}", level="warning")
                if got:
                    self.emit("Results from your computer checked and saved", level="progress")
                return
            if status == "cancelled":
                return self.fail(models, LOCAL, error or "the search was cancelled")
            if results:
                self.apply(spec, results, LOCAL, final=False, seen=seen)
            time.sleep(POLL_SECONDS)

    # --- Kaggle CPU --------------------------------------------------------------------------------

    def run_kaggle(self, models: list[str]) -> None:
        details = remote_plan.Details(self.state)
        saved = details.remote(models[0])
        job_state = dict(saved.get("job") or {})
        slug = saved.get("slug") if job_state.get("dataset_ref") or job_state.get("fetched") else None
        folder = self.root / KAGGLE
        upload, output = folder / "u", folder / "o"
        spec = self.spec(models)
        if not job_state.get("fetched") and not job_state.get("dataset_ref"):
            runner_bundle.clear(folder)
            self.write(upload, spec)
            runner_bundle.copy_code(upload / "code")
        slug = slug or f"mle-{self.state.workflow_id[:8]}-{'ts' if self.kind != 'training_plan' else 'search'}-" \
                       f"{secrets.token_hex(2)}"
        info = {"slug": slug, "job": job_state}

        def save(job: dict) -> None:
            info["job"] = job
            for m in models:
                details.save_remote(m, {**info, "where": "kaggle_cpu",
                                        "progress": {"phase": job.get("phase"), "since": job.get("phase_at"),
                                                     "started_at": job.get("started_at")}})

        try:
            creds = remote_access.approver_credentials(self.state, self.kind)
        except RuntimeError as exc:
            return self.fail(models, KAGGLE, str(exc))
        save(job_state)
        job = remote_runner.RemoteJob(slug=slug, upload_dir=upload, script=TEMPLATE, output_dir=output,
                                      run_seconds=int(self.budget + KAGGLE_EXTRA_SECONDS),
                                      on_event=lambda message, level="info", data=None: self.emit(message, level, data),
                                      should_stop=lambda: signals.stop_reason(self.state.workflow_id),
                                      save_state=save, state=job_state, gpu=False)
        try:
            remote_runner.run(get_provider(), creds, job)
        except remote_runner.RemoteFailed as exc:
            return self.fail(models, KAGGLE, exc.message)
        path = output / search.RESULTS_FILE
        try:
            payload = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        except (ValueError, UnicodeDecodeError):
            payload = {}
        runner_bundle.clear(upload)                 # the run is over: the uploaded copy is not needed here
        got = self.apply(spec, payload.get("results"), KAGGLE, final=True, seen={})
        missing = [m for m in models if m not in got]
        if missing:
            self.fail(missing, KAGGLE, "the Kaggle run sent no result for this model")
        else:
            self.emit("Results from Kaggle CPU checked and saved", level="progress")
