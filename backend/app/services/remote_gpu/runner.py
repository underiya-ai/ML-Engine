"""
Runs one remote training job from upload to cleanup, with live events, Stop and timeouts.

The caller builds a folder (data + config) and names a training script; the runner:
    upload (private dataset) -> wait until ready -> push the script (GPU, time limit)
    -> poll the run -> download the outputs -> delete the run and the dataset.

`state` is a dict the caller persists (model_candidates.details.remote): after a crash or a
retry the runner continues from it (an already running Kaggle run is polled, not started
again; downloaded outputs are not fetched twice), so the user's GPU quota is not wasted.
"""

import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from app.core.config import get_settings
from app.jobs.signals import JobStopped
from app.services.remote_gpu.provider import (
    CANCELLED, COMPLETE, FAILED, FINISHED, Credentials, Provider, RemoteError,
)
from app.services.remote_gpu.secrets import redact

DATASET_WAIT_SECONDS = 600
LOG_LINES_ON_FAILURE = 8
TRANSIENT = {"timeout", "rate_limited", "error"}   # a status check may fail now and then
STATUS_RETRIES = 3
FRESH = {"dataset_ref": None, "dataset_ready": False, "kernel_ref": None, "url": None, "started_at": None,
         "kernel_ref_deleted": False, "dataset_ref_deleted": False}


@dataclass
class RemoteJob:
    slug: str                     # unique per run + model, e.g. "mle-1a2b3c4d-graph-gcn"
    upload_dir: Path              # data + config.json (never test data)
    script: Path                  # our fixed training script
    output_dir: Path              # where the downloaded files go
    run_seconds: int              # time limit of the remote run (the training budget)
    on_event: Callable[..., None]
    should_stop: Callable[[], str | None]
    save_state: Callable[[dict], None]
    state: dict = field(default_factory=dict)
    internet: bool = False        # the run downloads a pinned model (Phase 7R2); graph runs stay offline
    gpu: bool = True              # False: a CPU run (Phase 10 hyperparameter search), no GPU quota used


class RemoteFailed(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind, self.message = kind, message


def _sleep(job: RemoteJob, seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        reason = job.should_stop()
        if reason:
            raise JobStopped(reason)
        time.sleep(min(1.0, max(end - time.monotonic(), 0)))


def _save(job: RemoteJob, **values) -> None:
    job.state.update(values)
    job.save_state(dict(job.state))


def _phase(job: RemoteJob, phase: str) -> None:
    """The step the remote run is at, with the time it started: the UI shows it live."""
    if job.state.get("phase") != phase:
        _save(job, phase=phase, phase_at=time.time())


def _call(job: RemoteJob, creds: Credentials, what: str, fn, *args):
    try:
        return fn(creds, *args)
    except RemoteError as exc:
        advice = f" {exc.advice}" if exc.advice else ""
        raise RemoteFailed(exc.kind, f"{what}: {redact(exc.message, creds.token)}.{advice}") from None


def cleanup(provider: Provider, creds: Credentials, job: RemoteJob) -> list[str]:
    """Delete the run and the dataset; returns what could NOT be deleted (shown to the user)."""
    left = []
    for key, delete in (("kernel_ref", provider.delete_kernel), ("dataset_ref", provider.delete_dataset)):
        ref = job.state.get(key)
        if not ref or job.state.get(f"{key}_deleted"):
            continue
        try:
            delete(creds, ref)
            _save(job, **{f"{key}_deleted": True})
        except RemoteError:
            left.append(ref)
    if left:
        job.on_event(f"Could not delete {', '.join(left)} from your {provider.label} account: "
                     "you can remove it there yourself", level="warning")
    return left


def run(provider: Provider, creds: Credentials, job: RemoteJob) -> list[Path]:
    """Returns the downloaded files. Raises JobStopped (user Stop) or RemoteFailed."""
    settings = get_settings()
    label = provider.label
    if job.state.get("fetched"):
        files = [p for p in job.output_dir.rglob("*") if p.is_file()]
        if files:
            job.on_event(f"{label}: results already downloaded in an earlier attempt")
            return files
    try:
        if not job.state.get("dataset_ref"):
            job.on_event(f"{label}: uploading the training data to a private dataset")
            _phase(job, "uploading")
            ref = _call(job, creds, "Upload failed", provider.upload, job.upload_dir, job.slug)
            _save(job, dataset_ref=ref)
        if not job.state.get("dataset_ready"):
            _phase(job, "preparing")
            waited = 0.0
            while True:
                status = _call(job, creds, "Dataset check failed", provider.dataset_ready, job.state["dataset_ref"])
                if status == "ready":
                    break
                if status == "error":
                    raise RemoteFailed("error", f"{label} could not process the uploaded data")
                if waited > DATASET_WAIT_SECONDS:
                    raise RemoteFailed("timeout", f"{label} did not finish processing the data in "
                                                  f"{DATASET_WAIT_SECONDS // 60} min")
                _sleep(job, 5)
                waited += 5
            _save(job, dataset_ready=True)
        if not job.state.get("kernel_ref"):
            work = job.upload_dir.parent / "c"            # the script alone (short path: Windows)
            work.mkdir(parents=True, exist_ok=True)
            shutil.copy2(job.script, work / job.script.name)
            job.on_event(f"{label}: starting the run on a {'GPU' if job.gpu else 'CPU'} (time limit {job.run_seconds // 60} min)")
            _phase(job, "starting")
            sub = _call(job, creds, "Starting the run failed", provider.submit, work, job.slug, job.script.name,
                        [job.state["dataset_ref"]], job.run_seconds, job.internet, job.gpu)
            _save(job, kernel_ref=sub.kernel_ref, url=sub.url, started_at=time.time())
        started = job.state.get("started_at") or time.time()
        deadline = started + job.run_seconds + settings.remote_queue_minutes * 60
        last, misses = None, 0
        while True:
            try:
                state = _call(job, creds, "Status check failed", provider.status, job.state["kernel_ref"])
                misses = 0
            except RemoteFailed as exc:
                misses += 1
                if exc.kind not in TRANSIENT or misses > STATUS_RETRIES:
                    raise
                job.on_event(f"{label}: status check failed ({exc.message[:120]}), trying again", level="warning")
                _sleep(job, settings.remote_poll_seconds)
                continue
            if state.state != last:
                job.on_event(f"{label}: {state.state}", level="progress",
                             data={"remote": provider.name, "state": state.state})
                last = state.state
                _phase(job, str(state.state).lower())
            if state.state in FINISHED:
                break
            if time.time() > deadline:
                raise RemoteFailed("timeout", f"{label} run did not finish within "
                                              f"{(deadline - started) / 60:.0f} min (queue + time limit)")
            _sleep(job, settings.remote_poll_seconds)
        if state.state != COMPLETE:
            tail = ""
            try:
                lines = [l for l in provider.logs(creds, job.state["kernel_ref"]).splitlines() if l.strip()]
                tail = " | ".join(lines[-LOG_LINES_ON_FAILURE:])[-800:]
            except RemoteError:
                pass
            what = "was cancelled" if state.state == CANCELLED else "failed"
            raise RemoteFailed("error" if state.state == FAILED else "cancelled",
                               f"{label} run {what}: {redact(state.message or tail or 'no details', creds.token)}")
        job.on_event(f"{label}: downloading the results")
        _phase(job, "downloading")
        job.output_dir.mkdir(parents=True, exist_ok=True)
        files = _call(job, creds, "Download failed", provider.fetch, job.state["kernel_ref"], job.output_dir)
        limit = settings.remote_max_output_mb * 1024 * 1024
        too_big = [f.name for f in files if f.stat().st_size > limit]
        if too_big:
            raise RemoteFailed("invalid", f"result file(s) larger than {settings.remote_max_output_mb} MB were "
                                          f"refused: {', '.join(too_big)}")
        _save(job, fetched=True)
        return files
    except JobStopped:
        job.on_event(f"{label}: stopping the run there too", level="warning")
        raise
    finally:
        # Done, failed or stopped: remove the run and the data from the user's account. (A crashed
        # worker never gets here, so a retry can still pick up a run that is going on.)
        if job.state.get("dataset_ref") or job.state.get("kernel_ref"):
            left = cleanup(provider, creds, job)
            _save(job, leftovers=left)
            if not job.state.get("fetched"):
                _save(job, **FRESH)   # a retry after a failure starts a new run
