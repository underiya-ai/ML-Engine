"""
ML Engine runner: runs hyperparameter searches of your trainings on this computer.

    python mlengine_runner.py connect     paste the runner token once (saved encrypted for this Windows user)
    python mlengine_runner.py run         wait for work and run it (Ctrl+C stops)
    python mlengine_runner.py forget      delete the saved token

The runner only calls the ML Engine server (HTTPS); nothing on this computer is opened to the
network. It gets the training rows of trainings you approved with "Run on: My computer", runs
the search with the same code as the server, and sends back the chosen settings and their
cross-validated scores. The server re-checks those and does the final fit and the test score.
"""

import argparse
import ctypes
import getpass
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from ctypes import wintypes
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))          # app/ml/... : the same search code as the server

RUNNER_VERSION = "1"
POLL_SECONDS = 5
PROGRESS_SECONDS = 5
TIMEOUT_SECONDS = 60
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
# MLENGINE_RUNNER_HOME: another folder for the saved token (tests, or a second runner on one computer)
CONFIG_DIR = Path(os.environ.get("MLENGINE_RUNNER_HOME") or Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "MLEngineRunner")
TOKEN_FILE = CONFIG_DIR / "token.bin"
_ENTROPY = b"ml-engine/runner-token/v1"


# --- the token, encrypted with Windows DPAPI (only this Windows user can read it) ---------------

class _Blob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _blob(data: bytes):
    buffer = ctypes.create_string_buffer(data, len(data))
    return _Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char))), buffer


def _dpapi(data: bytes, encrypt: bool) -> bytes:
    if sys.platform != "win32":
        raise SystemExit("The runner needs Windows (the token is kept with Windows DPAPI).")
    crypt32, kernel32 = ctypes.windll.crypt32, ctypes.windll.kernel32
    data_in, keep_in = _blob(data)
    entropy, keep_entropy = _blob(_ENTROPY)
    data_out = _Blob()
    fn = crypt32.CryptProtectData if encrypt else crypt32.CryptUnprotectData
    if not fn(ctypes.byref(data_in), None, ctypes.byref(entropy), None, None, 0x01, ctypes.byref(data_out)):
        raise SystemExit("Windows could not " + ("encrypt" if encrypt else "read") + " the saved token. "
                         "Run 'connect' again.")
    try:
        return ctypes.string_at(data_out.pbData, data_out.cbData)
    finally:
        kernel32.LocalFree(data_out.pbData)
        del keep_in, keep_entropy


def save_token(token: str) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    TOKEN_FILE.write_bytes(_dpapi(token.encode("utf-8"), True))


def load_token() -> str:
    if not TOKEN_FILE.exists():
        raise SystemExit("No runner token yet. Run:  python mlengine_runner.py connect")
    return _dpapi(TOKEN_FILE.read_bytes(), False).decode("utf-8")


# --- talking to the server ----------------------------------------------------------------------

def server_url(override: str | None) -> str:
    url = override
    if not url:
        config = HERE / "runner.json"
        url = json.loads(config.read_text(encoding="utf-8")).get("server") if config.exists() else None
    if not url:
        raise SystemExit("No server address: pass --server https://your-ml-engine")
    parts = urllib.parse.urlsplit(url.rstrip("/"))
    if parts.scheme != "https" and not (parts.scheme == "http" and parts.hostname in LOCAL_HOSTS):
        raise SystemExit("The server address must start with https:// (http:// only for localhost).")
    return f"{parts.scheme}://{parts.netloc}{parts.path}"


class ServerError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _json_default(value):
    if hasattr(value, "item"):          # numpy numbers
        return value.item()
    raise TypeError(f"cannot send {type(value).__name__}")


class Client:
    def __init__(self, base: str, token: str):
        self.base, self.token = base + "/api/v1/runner", token

    def call(self, method: str, path: str, body=None, raw: bool = False):
        data = None if body is None else json.dumps(body, default=_json_default).encode("utf-8")
        request = urllib.request.Request(self.base + path, data=data, method=method,
                                         headers={"X-Runner-Token": self.token, "Content-Type": "application/json",
                                                  "User-Agent": f"ml-engine-runner/{RUNNER_VERSION}"})
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                payload = response.read()
                if response.status == 204:
                    return None
                return payload if raw else json.loads(payload or b"null")
        except urllib.error.HTTPError as exc:
            try:
                message = json.loads(exc.read()).get("error", {}).get("message")
            except Exception:
                message = None
            raise ServerError(exc.code, message or f"HTTP {exc.code}") from None


def _info() -> dict:
    import importlib.metadata as md
    libs = {}
    for name in ("scikit-learn", "numpy", "pandas", "optuna", "lightgbm", "xgboost", "catboost", "pyarrow"):
        try:
            libs[name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    import platform
    return {"cpus": os.cpu_count() or 1, "python": platform.python_version(), "platform": platform.platform(),
            "runner_version": RUNNER_VERSION, "libraries": libs}


# --- one task -----------------------------------------------------------------------------------

class Task:
    def __init__(self, client: Client, task: dict, cpus: int):
        self.client, self.id, self.cpus = client, task["id"], cpus
        self.spec = task["spec"]
        self.lines, self.results, self.lock = [], {}, threading.Lock()
        self.stop_reason, self.done = None, threading.Event()

    def on_event(self, message, level="info", data=None):
        print(f"  {message}")
        with self.lock:
            self.lines.append({"message": str(message), "level": level})

    def on_result(self, result: dict):
        with self.lock:
            self.results[result["algorithm"]] = result

    def should_stop(self):
        return self.stop_reason

    def _send_progress(self):
        with self.lock:
            lines, self.lines = self.lines[:20], self.lines[20:]
            results = list(self.results.values())
        try:
            answer = self.client.call("POST", f"/tasks/{self.id}/progress", {"lines": lines, "results": results})
            if answer and answer.get("cancel"):
                self.stop_reason = "cancel"
        except ServerError as exc:
            if exc.status in (401, 403, 404):
                self.stop_reason = "cancel"       # revoked, or the task was taken back
        except (urllib.error.URLError, OSError, TimeoutError):
            pass                                  # the next beat tries again

    def _beat(self):
        while not self.done.wait(PROGRESS_SECONDS):
            self._send_progress()

    def run(self):
        import optuna
        from app.ml import search

        optuna.logging.set_verbosity(optuna.logging.ERROR)   # a trial cut by the time budget is normal
        work = Path(tempfile.mkdtemp(prefix="mle-"))
        beat = threading.Thread(target=self._beat, daemon=True)
        try:
            (work / search.SPEC_FILE).write_text(json.dumps(self.spec), encoding="utf-8")
            (work / search.DATA_FILE).write_bytes(self.client.call("GET", f"/tasks/{self.id}/data", raw=True))
            plan = self.spec["plan"]
            print(f"Task {self.id}: {len(plan['models'])} model(s), {self.spec['rows']:,} rows, "
                  f"budget {plan['budget_seconds'] / 60:.0f} min, {self.cpus} CPU threads")
            beat.start()
            final = search.run(work, self.cpus, self.on_event, self.on_result, self.should_stop)
            self.done.set()
            self._send_progress()
            self.client.call("POST", f"/tasks/{self.id}/finish", {"results": final})
            print("Task finished: results sent")
        except KeyboardInterrupt:
            self.done.set()
            self._finish_error("stopped on the runner computer")
            raise
        except Exception as exc:          # noqa: BLE001 - report every failure to the server
            self.done.set()
            if type(exc).__name__ == "JobStopped":
                self._finish_error("stopped by the user")
            else:
                traceback.print_exc()
                self._finish_error(f"{type(exc).__name__}: {str(exc)[:400]}")
        finally:
            self.done.set()
            shutil.rmtree(work, ignore_errors=True)

    def _finish_error(self, message: str):
        try:
            with self.lock:
                results = list(self.results.values())
            self.client.call("POST", f"/tasks/{self.id}/finish", {"results": results, "error": message})
        except Exception:                 # noqa: BLE001 - the server re-queues a silent task anyway
            pass
        print(f"Task ended: {message}")


# --- commands -----------------------------------------------------------------------------------

def cmd_connect(args):
    base = server_url(args.server)
    if sys.stdin.isatty():
        token = getpass.getpass("Paste the runner token (it is not shown): ").strip()
    else:                                   # piped in (scripts); never pass it as an argument
        token = sys.stdin.readline().strip()
    runner = Client(base, token).call("POST", "/hello", {"info": _info()})
    save_token(token)
    print(f"Connected as runner '{runner['name']}'. Start it with:  python mlengine_runner.py run")


def cmd_run(args):
    base = server_url(args.server)
    client = Client(base, load_token())
    cpus = max(1, min(args.cpus or (os.cpu_count() or 2) - 1, os.cpu_count() or 1))
    runner = client.call("POST", "/hello", {"info": _info()})
    print(f"Runner '{runner['name']}' is waiting for work from {base} (Ctrl+C stops)")
    delay = POLL_SECONDS
    while True:
        try:
            task = client.call("POST", "/claim")
            delay = POLL_SECONDS
            if task:
                Task(client, task, cpus).run()
                continue
        except ServerError as exc:
            if exc.status in (401, 403):
                raise SystemExit(f"The server refused this runner: {exc}. Make a new token and run 'connect'.")
            print(f"Server answered: {exc}")
            delay = min(delay * 2, 120)
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            print(f"Cannot reach the server ({exc}); trying again")
            delay = min(delay * 2, 120)
        time.sleep(delay)


def cmd_forget(args):
    TOKEN_FILE.unlink(missing_ok=True)
    print("The saved token is deleted.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="ML Engine runner")
    parser.add_argument("--server", help="the ML Engine address (default: from runner.json)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("connect").set_defaults(fn=cmd_connect)
    run = sub.add_parser("run")
    run.add_argument("--cpus", type=int, help="CPU threads per search (default: all but one)")
    run.set_defaults(fn=cmd_run)
    sub.add_parser("forget").set_defaults(fn=cmd_forget)
    args = parser.parse_args(argv)
    try:
        args.fn(args)
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
