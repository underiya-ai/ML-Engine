"""
Kaggle provider: every API call runs `kaggle_helper.py` in a fresh, isolated Python process.

Why a process per call: the `kaggle` package logs in on import and falls back to files in the
home folder (~/.kaggle) when no token is given. In a fresh process with a clean environment
(only this user's token, an empty temporary home) two tenants can never share a login, and the
worker's own Windows profile is never read.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from app.core.config import get_settings
from app.services.remote_gpu.kaggle_helper import RESULT_MARKER
from app.services.remote_gpu.provider import (
    CANCELLED, COMPLETE, FAILED, QUEUED, RUNNING, Account, Credentials, RemoteError, RunState, Submission,
)
from app.services.remote_gpu.secrets import redact

HELPER = Path(__file__).with_name("kaggle_helper.py")
# Kept from the parent environment: Windows needs these to start Python and open TLS connections
PASS_THROUGH = ("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "NUMBER_OF_PROCESSORS",
                "PROCESSOR_ARCHITECTURE", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "REQUESTS_CA_BUNDLE",
                "SSL_CERT_FILE")
STATES = {"queued": QUEUED, "running": RUNNING, "complete": COMPLETE, "error": FAILED,
          "cancel_requested": CANCELLED, "cancel_acknowledged": CANCELLED}
SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{4,48}[a-z0-9]$")


def isolated_env(creds: Credentials, home: Path) -> dict[str, str]:
    """Only what Python needs, this user's credentials, and an empty home: nothing else."""
    env = {key: os.environ[key] for key in PASS_THROUGH if key in os.environ}
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("SYSTEMROOT", r"C:\Windows")
                                   + r"\System32"])
    for key in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP"):
        env[key] = str(home)
    env["KAGGLE_CONFIG_DIR"] = str(home / ".kaggle")
    env["PYTHONIOENCODING"] = "utf-8"
    if creds.kind == "api_token":
        env["KAGGLE_API_TOKEN"] = creds.token
    else:
        env["KAGGLE_USERNAME"] = creds.username or ""
        env["KAGGLE_KEY"] = creds.token
    return env


def kernel_ref(value: str | None, fallback: str | None = None) -> str:
    """'owner/slug' from whatever Kaggle returned: 'owner/slug', '/code/owner/slug',
    'https://www.kaggle.com/code/owner/slug/edit'. Status, logs, output and delete accept only
    'owner/slug' (the push answers with the URL path)."""
    path = re.sub(r"^https?://[^/]+", "", (value or "").strip()).split("?")[0].split("#")[0]
    parts = [p for p in path.split("/") if p]
    if parts and parts[0] in ("code", "kernels"):
        parts = parts[1:]
    if len(parts) >= 2 and all(re.fullmatch(r"[A-Za-z0-9_.-]+", p) for p in parts[:2]):
        return f"{parts[0]}/{parts[1]}"
    if fallback:
        return kernel_ref(fallback)
    raise RemoteError("invalid", f"Kaggle returned an unexpected notebook reference: {value!r}")


def dataset_slug(run_slug: str) -> str:
    """'mle-1a2b-graph-gcn-e9a2' -> 'mle-1a2b-graph-gcn-e9a2-data' (at most 50 characters)."""
    return f"{run_slug[:45].rstrip('-')}-data"


def _title(slug: str) -> str:
    # Kaggle derives the slug from the title: "mle 1a2b gcn" -> "mle-1a2b-gcn"
    return slug.replace("-", " ")


class KaggleProvider:
    name = "kaggle"
    label = "Kaggle GPU"

    def _call(self, creds: Credentials, cmd: str, **args) -> dict:
        settings = get_settings()
        home = Path(settings.storage_root) / "rt" / uuid.uuid4().hex[:10]    # short: Windows 260-char paths
        (home / ".kaggle").mkdir(parents=True, exist_ok=True)
        try:
            done = subprocess.run(
                [sys.executable, "-I", str(HELPER)], input=json.dumps({"cmd": cmd, **args}), text=True,
                capture_output=True, env=isolated_env(creds, home), timeout=settings.remote_call_timeout_seconds,
                encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired:
            raise RemoteError("timeout", f"Kaggle did not answer within {settings.remote_call_timeout_seconds} s ({cmd})")
        finally:
            shutil.rmtree(home, ignore_errors=True)
        lines = [line for line in (done.stdout or "").splitlines() if line.startswith(RESULT_MARKER)]
        if not lines:
            tail = redact((done.stderr or done.stdout or "")[-400:], creds.token)
            raise RemoteError("error", f"The Kaggle helper ended without a result ({cmd}): {tail}")
        result = json.loads(lines[-1][len(RESULT_MARKER):])
        if not result.get("ok"):
            raise RemoteError(result.get("kind", "error"), redact(result.get("message"), creds.token))
        return result

    def verify(self, creds: Credentials) -> Account:
        r = self._call(creds, "verify")
        return Account(username=r["username"], gpu_hours_left=r.get("gpu_hours_left"),
                       gpu_hours_allowed=r.get("gpu_hours_allowed"), quota_refresh=r.get("quota_refresh"))

    def upload(self, creds: Credentials, folder: Path, slug: str) -> str:
        # The dataset never gets the run's own name: Kaggle answered 409 Conflict when the notebook
        # was saved with the same slug and title as the dataset it reads
        name = dataset_slug(slug)
        if not SLUG.match(name):
            raise RemoteError("invalid", f"bad dataset name {name!r}")
        return self._call(creds, "dataset_create", folder=str(folder), slug=name, title=_title(name))["ref"]

    def dataset_ready(self, creds: Credentials, ref: str) -> str:
        status = self._call(creds, "dataset_status", ref=ref)["status"]
        if "ready" in status or "complete" in status:
            return "ready"
        if "error" in status or "fail" in status:
            return "error"
        return "pending"

    def submit(self, creds: Credentials, folder: Path, slug: str, code_file: str, datasets: list[str],
               timeout_seconds: int, internet: bool = False, gpu: bool = True) -> Submission:
        if not SLUG.match(slug):
            raise RemoteError("invalid", f"bad run name {slug!r}")
        r = self._call(creds, "kernel_push", folder=str(folder), slug=slug, title=_title(slug), code_file=code_file,
                       datasets=datasets, timeout_seconds=timeout_seconds, internet=bool(internet), gpu=bool(gpu),
                       accelerator=get_settings().kaggle_accelerator if gpu else None)
        return Submission(kernel_ref=kernel_ref(r.get("ref"), r.get("own_ref")), url=r.get("url"),
                          extra={"version": r.get("version")})

    def status(self, creds: Credentials, ref: str) -> RunState:
        r = self._call(creds, "kernel_status", ref=kernel_ref(ref))
        return RunState(state=STATES.get(r["status"], QUEUED), message=r.get("message"))

    def logs(self, creds: Credentials, ref: str) -> str:
        return redact(self._call(creds, "kernel_logs", ref=kernel_ref(ref)).get("log", ""), creds.token)

    def fetch(self, creds: Credentials, ref: str, dest: Path) -> list[Path]:
        self._call(creds, "kernel_output", ref=kernel_ref(ref), dest=str(dest))
        return [p for p in dest.rglob("*") if p.is_file()]

    def delete_kernel(self, creds: Credentials, ref: str) -> None:
        self._call(creds, "kernel_delete", ref=kernel_ref(ref))

    def delete_dataset(self, creds: Credentials, ref: str) -> None:
        self._call(creds, "dataset_delete", ref=ref)
