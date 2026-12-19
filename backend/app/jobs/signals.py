"""
Stop signals for running jobs, checked at safe points (between graph steps, between
training trials). Process-wide, keyed by workflow id: graph nodes run in LangGraph's
thread pool, where context variables are not reliable.
"""

import threading


class JobStopped(Exception):
    """Raised at a safe point when the job must stop (cancel or worker shutdown)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


SHUTDOWN = threading.Event()        # the worker process is stopping
_cancelled: set[str] = set()        # workflow ids whose user pressed Stop
_lock = threading.Lock()


def request_cancel(workflow_id) -> None:
    with _lock:
        _cancelled.add(str(workflow_id))


def clear(workflow_id) -> None:
    with _lock:
        _cancelled.discard(str(workflow_id))


def stop_reason(workflow_id) -> str | None:
    if str(workflow_id) in _cancelled:
        return "cancel"
    if SHUTDOWN.is_set():
        return "shutdown"
    return None


def check(workflow_id) -> None:
    reason = stop_reason(workflow_id)
    if reason:
        raise JobStopped(reason)
