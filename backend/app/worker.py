"""
Background worker: `python -m app.worker`

Claims workflow jobs from the Postgres queue and runs them. Run one or more of these
next to the API (Phase 8: as Windows Services). Ctrl+C / Ctrl+Break / service stop: the
current job stops at its next safe point and goes back to the queue.
"""

import logging
import os
import signal
import socket
import time

from app.core.config import get_settings
from app.core.logging import setup_logging
from app.db.session import get_sessionmaker
from app.jobs import queue, signals
from app.services import workflows
from app.services.storage import check_path_budget
from app.workflows import runtime


logger = logging.getLogger("app.worker")

POLL_SECONDS = 1.0
SWEEP_SECONDS = 30.0


def _on_signal(signum, _frame) -> None:
    if signals.SHUTDOWN.is_set():
        logger.warning("Second stop signal: exiting now")
        os._exit(1)
    logger.info("Stop signal %s: finishing the current step, then exiting", signum)
    signals.SHUTDOWN.set()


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


def run_once(worker_id: str) -> bool:
    """Claim and run one job. False if the queue was empty."""
    with get_sessionmaker()() as db:
        job = queue.claim(db, worker_id)
    if job is None:
        return False
    logger.info("Job %s (workflow %s) attempt %s", job.id, job.workflow_id, job.attempts)
    try:
        workflows.run_job(job)
    except Exception as e:  # never let one job kill the worker
        logger.exception("Job %s crashed", job.id)
        queue.finish(job.id, "failed", f"{type(e).__name__}: {e}")
    return True


def main() -> None:
    setup_logging()
    _limit_threads()
    _install_signal_handlers()
    check_path_budget(get_settings().storage_root)
    worker_id = f"{socket.gethostname()}:{os.getpid()}"
    logger.info("Worker %s started (%s CPU threads per job)", worker_id, os.environ["AML_WORKER_CPUS"])

    last_sweep = 0.0
    try:
        while not signals.SHUTDOWN.is_set():
            if time.monotonic() - last_sweep > SWEEP_SECONDS:
                sweep()
                last_sweep = time.monotonic()
            if not run_once(worker_id):
                signals.SHUTDOWN.wait(POLL_SECONDS)
    finally:
        runtime.shutdown()
        logger.info("Worker %s stopped", worker_id)


if __name__ == "__main__":
    main()
