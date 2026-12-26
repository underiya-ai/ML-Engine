"""
An offline stand-in for Kaggle (tests and demos without an account).

It behaves like the real service where it matters: tokens map to usernames, uploads become
"datasets", a pushed script really runs (on this machine's CPU, in a separate process, with the
dataset mounted like /kaggle/input and outputs written like /kaggle/working), runs go
queued -> running -> complete / error, and deletes are recorded. Tests switch on failures
(auth, quota, a hanging run, tampered outputs) through attributes.
"""

import os
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path

from app.core.config import get_settings
from app.services.remote_gpu.provider import (
    COMPLETE, FAILED, QUEUED, RUNNING, Account, Credentials, RemoteError, RunState, Submission,
)


class FakeProvider:
    name = "fake"
    label = "Kaggle GPU"
    _shared = None
    _lock = threading.Lock()

    def __init__(self):
        self.reset()

    @classmethod
    def shared(cls) -> "FakeProvider":
        with cls._lock:
            if cls._shared is None:
                cls._shared = cls()
            return cls._shared

    def reset(self) -> None:
        self.accounts = {"KGAT_fake_token_alice": "alice-k", "KGAT_fake_token_bob": "bob-k"}
        self.fail = {}             # command -> error kind, e.g. {"submit": "quota"}
        self.queued_polls = 1      # status calls answered "queued" before the run starts
        self.hang = False          # the run never finishes
        self.tamper = None         # callable(output_dir) run after the script
        self.calls = []            # (command, username)
        self.uploads = {}          # dataset ref -> folder copy (tests open the files)
        self.runs = {}             # kernel ref -> dict
        self.deleted = []

    # --- helpers ------------------------------------------------------------------------
    def _root(self) -> Path:
        return Path(get_settings().storage_root) / "fake_kaggle"

    def _user(self, creds: Credentials, command: str) -> str:
        if command in self.fail:
            kind = self.fail[command]
            raise RemoteError(kind, f"fake {kind} failure in {command}")
        if creds.kind == "api_token":
            user = self.accounts.get(creds.token)
        else:
            user = creds.username if self.accounts.get(creds.token) == creds.username else None
        if not user:
            raise RemoteError("auth", "authentication failed: the Kaggle token is not valid or has expired")
        self.calls.append((command, user))
        return user

    # --- the interface ------------------------------------------------------------------
    def verify(self, creds: Credentials) -> Account:
        user = self._user(creds, "verify")
        return Account(username=user, gpu_hours_left=29.5, gpu_hours_allowed=30.0, quota_refresh=None)

    def upload(self, creds: Credentials, folder: Path, slug: str) -> str:
        user = self._user(creds, "upload")
        ref = f"{user}/{slug}"
        target = self._root() / "datasets" / user / slug
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(folder, target)
        self.uploads[ref] = target
        return ref

    def dataset_ready(self, creds: Credentials, ref: str) -> str:
        self._user(creds, "dataset_ready")
        return "ready" if ref in self.uploads else "error"

    def submit(self, creds: Credentials, folder: Path, slug: str, code_file: str, datasets: list[str],
               timeout_seconds: int, internet: bool = False, gpu: bool = True) -> Submission:
        user = self._user(creds, "submit")
        ref = f"{user}/{slug}"
        workdir = self._root() / "runs" / user / f"{slug}-{uuid.uuid4().hex[:6]}"
        (workdir / "input").mkdir(parents=True)
        for dataset in datasets:
            shutil.copytree(self.uploads[dataset], workdir / "input" / dataset.split("/", 1)[1])
        shutil.copy2(folder / code_file, workdir / code_file)
        self.runs[ref] = {"workdir": workdir, "code": code_file, "polls": 0, "state": QUEUED, "message": None,
                          "timeout": timeout_seconds, "datasets": list(datasets), "internet": bool(internet),
                          "gpu": bool(gpu)}
        return Submission(kernel_ref=ref, url=f"https://www.kaggle.com/code/{ref}")

    def _execute(self, run: dict) -> None:
        workdir = run["workdir"]
        out = workdir / "working"
        out.mkdir(exist_ok=True)
        env = {"MLE_INPUT_ROOT": str(workdir / "input"), "MLE_OUTPUT_DIR": str(out), "PYTHONIOENCODING": "utf-8"}
        # MLE_MODEL_DIR: tests give the NLP template a local model instead of the internet
        env.update({key: os.environ[key] for key in ("SYSTEMROOT", "PATH", "TEMP", "TMP", "MLE_MODEL_DIR")
                    if key in os.environ})
        try:
            done = subprocess.run([sys.executable, "-I", str(workdir / run["code"])], env=env, capture_output=True,
                                  text=True, timeout=max(run["timeout"], 30) + 60, encoding="utf-8",
                                  errors="replace")
        except subprocess.TimeoutExpired:
            run["state"], run["message"] = FAILED, "time limit reached"
            return
        run["log"] = (done.stdout or "") + (done.stderr or "")
        if done.returncode != 0:
            run["state"], run["message"] = FAILED, (done.stderr or "script failed")[-600:]
            return
        if self.tamper:
            self.tamper(out)
        run["state"] = COMPLETE

    def status(self, creds: Credentials, kernel_ref: str) -> RunState:
        self._user(creds, "status")
        run = self.runs.get(kernel_ref)
        if run is None:
            raise RemoteError("not_found", "run not found")
        if run["state"] in (QUEUED, RUNNING) and not self.hang:
            run["polls"] += 1
            if run["polls"] > self.queued_polls:
                run["state"] = RUNNING
                self._execute(run)
        return RunState(state=run["state"], message=run.get("message"))

    def logs(self, creds: Credentials, kernel_ref: str) -> str:
        self._user(creds, "logs")
        return (self.runs.get(kernel_ref) or {}).get("log", "")

    def fetch(self, creds: Credentials, kernel_ref: str, dest: Path) -> list[Path]:
        self._user(creds, "fetch")
        src = self.runs[kernel_ref]["workdir"] / "working"
        dest.mkdir(parents=True, exist_ok=True)
        files = []
        for f in src.rglob("*"):
            if f.is_file():
                target = dest / f.relative_to(src)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, target)
                files.append(target)
        return files

    def delete_kernel(self, creds: Credentials, kernel_ref: str) -> None:
        self._user(creds, "delete_kernel")
        self.deleted.append(kernel_ref)

    def delete_dataset(self, creds: Credentials, ref: str) -> None:
        self._user(creds, "delete_dataset")
        self.deleted.append(ref)
