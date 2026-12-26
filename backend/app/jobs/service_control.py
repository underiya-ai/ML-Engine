"""
Stopping a worker that runs as a Windows service.

A service has no console to send Ctrl+C to. The worker therefore watches a stop file, and the
service's stop command drops that file and waits until the worker has exited (it finishes its
current step first; the job goes back to the queue).

Standard library only: the service runs this file directly, from any working folder,
with `python -I <path>\\service_control.py --stop --service-id ... --control-dir ...`.
"""

import argparse
import ctypes
import os
import re
import sys
import time
from pathlib import Path


def clean_id(raw: str | None) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", raw or "worker")[:60] or "worker"


def files(control_dir: str | Path, service_id: str) -> tuple[Path, Path]:
    """(stop file, pid file) of one worker."""
    folder = Path(control_dir)
    name = clean_id(service_id)
    return folder / f"{name}.stop", folder / f"{name}.pid"


def alive(pid: int) -> bool:
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x00100000 | 0x1000, False, pid)  # SYNCHRONIZE | QUERY_LIMITED_INFORMATION
    if not handle:
        return ctypes.GetLastError() == 5   # access denied: the process exists
    try:
        return kernel32.WaitForSingleObject(handle, 0) == 0x102  # WAIT_TIMEOUT: still running
    finally:
        kernel32.CloseHandle(handle)


def _log(control_dir: str | Path, message: str) -> None:
    """One line in <control dir>/stop.log, so a stop that did not work can be explained later."""
    try:
        with open(Path(control_dir) / "stop.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} pid {os.getpid()}: {message}\n")
    except OSError:
        pass


def request_stop(control_dir: str | Path, service_id: str, wait_seconds: float) -> int:
    """Ask the worker to stop and wait for it. 0 = it exited (or was not running), 1 = still running."""
    stop_file, pid_file = files(control_dir, service_id)
    stop_file.parent.mkdir(parents=True, exist_ok=True)
    stop_file.write_text(str(time.time()), encoding="utf-8")
    _log(control_dir, f"stop requested for {service_id} (waiting up to {wait_seconds:.0f} s)")
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
        except (FileNotFoundError, ValueError):
            _log(control_dir, f"{service_id} has exited")
            return 0
        if not alive(pid):
            _log(control_dir, f"{service_id} (pid {pid}) has exited")
            return 0
        time.sleep(0.5)
    _log(control_dir, f"{service_id} still running after {wait_seconds:.0f} s")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stop an ML Engine worker service gracefully.")
    parser.add_argument("--stop", action="store_true", required=True)
    parser.add_argument("--service-id", required=True)
    parser.add_argument("--control-dir", required=True)
    parser.add_argument("--wait", type=float, default=110.0)
    # WinSW v2 appends the service's own arguments (-m app.worker --service-id ...) to the stop command.
    # argparse would keep the last value of a repeated option, so that part is cut off before parsing.
    argv = list(sys.argv[1:] if argv is None else argv)
    if "-m" in argv:
        argv = argv[:argv.index("-m")]
    args, _ = parser.parse_known_args(argv)
    try:
        return request_stop(args.control_dir, args.service_id, args.wait)
    except Exception as e:  # the service log does not show this process: keep the reason
        _log(args.control_dir, f"stop failed: {type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    sys.exit(main())
