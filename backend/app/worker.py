"""
Background worker: `python -m app.worker`

Claims workflow jobs from the Postgres queue and runs them. Run one or more of these
next to the API (Phase 8: as Windows Services). Ctrl+C / Ctrl+Break / service stop: the
current job stops at its next safe point and goes back to the queue.

A Windows service has no console to send Ctrl+C to: the worker also watches a stop file
(app/jobs/service_control.py), which the service's stop command drops.
"""

import argparse
import logging
import os
import signal
import socket
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import delete
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.core.config import get_settings
from app.core.logging import setup_logging
from app.db.session import get_sessionmaker
from app.jobs import queue, service_control, signals
from app.models import WorkerHeartbeat as WorkerHeartbeatRow
from app.services import profiles, workflows
from app.services.storage import check_path_budget
from app.workflows import runtime


logger = logging.getLogger("app.worker")

POLL_SECONDS = 1.0
SWEEP_SECONDS = 30.0
STOP_POLL_SECONDS = 1.0
# WinSW v2 waits for the worker without a time limit once a stop command is set, so the worker
# ends itself if the current step has not finished this long after a stop was asked for.
FORCE_EXIT_SECONDS = 110.0


def _force_exit_later(seconds: float) -> None:
    def _exit() -> None:
        logger.warning("The current step did not finish within %.0f s of the stop: exiting now; "
                       "the job goes back to the queue and continues from its checkpoint", seconds)
        for handler in logging.getLogger().handlers:
            handler.flush()
        os._exit(1)
    timer = threading.Timer(seconds, _exit)
    timer.daemon = True
    timer.start()


def _watch_stop_file(stop_file: Path) -> None:
    while not signals.SHUTDOWN.is_set():
        if stop_file.exists():
            logger.info("Stop requested by the service: finishing the current step, then exiting")
            signals.SHUTDOWN.set()
            _force_exit_later(FORCE_EXIT_SECONDS)
            return
        signals.SHUTDOWN.wait(STOP_POLL_SECONDS)


def _on_signal(signum, _frame) -> None:
    if signals.SHUTDOWN.is_set():
        logger.warning("Second stop signal: exiting now")
        os._exit(1)
    logger.info("Stop signal %s: finishing the current step, then exiting", signum)
    signals.SHUTDOWN.set()
    _force_exit_later(FORCE_EXIT_SECONDS)


def _install_signal_handlers() -> None:
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    if hasattr(signal, "SIGBREAK"):  # Windows: Ctrl+Break and service stop
        signal.signal(signal.SIGBREAK, _on_signal)


def _limit_threads() -> None:
    """One job at a time per worker; ML libraries share these cores (no oversubscription)."""
    cpus = get_settings().worker_cpus or max(1, (os.cpu_count() or 2) - 1)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, str(cpus))
    os.environ["AML_WORKER_CPUS"] = str(cpus)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # see app/ml/nlp/pretrained.py


def sweep() -> None:
    with get_sessionmaker()() as db:
        failed = queue.requeue_stale(db)
        if failed:
            workflows.fail_abandoned(db, failed)


QUEUE_CHOICES = {"all": queue.QUEUES, "default": ("default",), "remote": ("remote",)}
HEARTBEAT_SECONDS = 10.0


class WorkerHeartbeat:
    """Tells the System page this worker is alive, and which job it runs (worker_heartbeats table)."""

    def __init__(self, worker_id: str, queue_name: str):
        self.worker_id, self.queue_name = worker_id, queue_name
        self.job_id = None
        self.started = datetime.now(timezone.utc)
        self._stop = threading.Event()

    def write(self) -> None:
        now = datetime.now(timezone.utc)
        with get_sessionmaker()() as db:
            db.execute(pg_insert(WorkerHeartbeatRow).values(
                worker_id=self.worker_id, queue=self.queue_name, started_at=self.started, seen_at=now,
                job_id=self.job_id).on_conflict_do_update(
                index_elements=["worker_id"], set_={"seen_at": now, "job_id": self.job_id, "queue": self.queue_name}))
            # Rows of workers gone for a day are history, not workers
            db.execute(delete(WorkerHeartbeatRow).where(WorkerHeartbeatRow.seen_at < now - timedelta(days=1)))
            db.commit()

    def _loop(self) -> None:
        while not self._stop.wait(HEARTBEAT_SECONDS):
            try:
                self.write()
            except Exception:
                logger.exception("Worker heartbeat failed")

    def start(self) -> None:
        try:
            self.write()
        except Exception:
            logger.exception("Worker heartbeat failed")
        threading.Thread(target=self._loop, name="worker-heartbeat", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        try:
            with get_sessionmaker()() as db:
                db.execute(delete(WorkerHeartbeatRow).where(WorkerHeartbeatRow.worker_id == self.worker_id))
                db.commit()
        except Exception:
            logger.exception("Could not remove the worker heartbeat")


def run_once(worker_id: str, queues: tuple[str, ...] = queue.QUEUES, heartbeat: WorkerHeartbeat | None = None) -> bool:
    """Claim and run one job. False if the queue was empty."""
    with get_sessionmaker()() as db:
        job = queue.claim(db, worker_id, queues=queues)
    if job is None:
        return False
    logger.info("Job %s (%s, workflow %s) attempt %s", job.id, job.kind, job.workflow_id, job.attempts)
    if heartbeat:
        heartbeat.job_id = job.id
    try:
        if job.kind == "profile":
            with queue.Heartbeat(job):
                status = profiles.run_job(job)
            queue.finish(job.id, status)
        else:
            workflows.run_job(job)
    except Exception as e:  # never let one job kill the worker
        logger.exception("Job %s crashed", job.id)
        queue.finish(job.id, "failed", f"{type(e).__name__}: {e}")
    finally:
        if heartbeat:
            heartbeat.job_id = None
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.worker", description="ML Engine background worker")
    parser.add_argument("--service-id", default=os.environ.get("MLENGINE_SERVICE_ID") or "worker",
                        help="name of this worker's stop file (the Windows service id)")
    parser.add_argument("--control-dir", help="folder of the stop / pid files (default: LOG_DIR/run)")
    parser.add_argument("--stop", action="store_true", help="ask the running worker to stop, and wait for it")
    parser.add_argument("--wait", type=float, default=110.0, help="seconds --stop waits (default 110)")
    parser.add_argument("--queue", choices=sorted(QUEUE_CHOICES), default="all",
                        help="which jobs to take: all (default), default (CPU work) or remote (runs that only "
                             "wait for a remote GPU)")
    args = parser.parse_args(argv)
    control_dir = args.control_dir or Path(get_settings().log_dir) / "run"
    if args.stop:
        return service_control.request_stop(control_dir, args.service_id, args.wait)

    setup_logging()
    _limit_threads()
    _install_signal_handlers()
    check_path_budget(get_settings().storage_root)
    worker_id = f"{socket.gethostname()}:{os.getpid()}"
    stop_file, pid_file = service_control.files(control_dir, args.service_id)
    stop_file.parent.mkdir(parents=True, exist_ok=True)
    stop_file.unlink(missing_ok=True)          # left over from an earlier stop
    pid_file.write_text(str(os.getpid()), encoding="utf-8")
    threading.Thread(target=_watch_stop_file, args=(stop_file,), name="stop-file", daemon=True).start()
    logger.info("Worker %s started (queue %s, %s CPU threads per job)", worker_id, args.queue,
                os.environ["AML_WORKER_CPUS"])
    queues = QUEUE_CHOICES[args.queue]
    heartbeat = WorkerHeartbeat(worker_id, args.queue)
    heartbeat.start()

    last_sweep = 0.0
    try:
        while not signals.SHUTDOWN.is_set():
            if time.monotonic() - last_sweep > SWEEP_SECONDS:
                sweep()
                last_sweep = time.monotonic()
            if not run_once(worker_id, queues, heartbeat):
                signals.SHUTDOWN.wait(POLL_SECONDS)
    finally:
        heartbeat.stop()
        runtime.shutdown()
        try:
            if pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                pid_file.unlink()
        except OSError:
            pass
        stop_file.unlink(missing_ok=True)
        logger.info("Worker %s stopped", worker_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
