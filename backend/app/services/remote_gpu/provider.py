"""
The remote GPU provider interface. One implementation talks to Kaggle (a subprocess per call),
another is an offline fake for tests. The runner only ever uses this interface.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

# Normalised run states (Kaggle: queued / running / complete / error / cancel_*)
QUEUED, RUNNING, COMPLETE, FAILED, CANCELLED = "queued", "running", "complete", "error", "cancelled"
FINISHED = {COMPLETE, FAILED, CANCELLED}

# What a person can do about each failure kind
ADVICE = {
    "auth": "The Kaggle token is not valid any more. Create a new one (Kaggle > Settings > API) and connect again.",
    "phone_verification": "Kaggle gives GPUs only to phone-verified accounts. Verify your phone on Kaggle, then retry.",
    "quota": "Your weekly Kaggle GPU hours are used up. Train on CPU, or wait until your quota refreshes.",
    "forbidden": "Kaggle refused the request for this account.",
    "rate_limited": "Kaggle is limiting requests right now. Retry in a few minutes.",
    "timeout": "Kaggle did not answer in time.",
    "not_found": "The Kaggle run or dataset no longer exists.",
}


@dataclass(frozen=True)
class Credentials:
    kind: str                 # api_token | legacy_key
    token: str                # the API token, or the legacy key
    username: str | None = None  # needed for a legacy key

    def __repr__(self) -> str:  # never print the token
        return f"Credentials(kind={self.kind!r}, username={self.username!r})"


@dataclass
class Account:
    username: str
    gpu_hours_left: float | None = None
    gpu_hours_allowed: float | None = None
    quota_refresh: str | None = None


@dataclass
class RunState:
    state: str
    message: str | None = None


@dataclass
class Submission:
    kernel_ref: str
    url: str | None = None
    extra: dict = field(default_factory=dict)


class RemoteError(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message

    @property
    def advice(self) -> str:
        return ADVICE.get(self.kind, "")


class Provider(Protocol):
    name: str
    label: str

    def verify(self, creds: Credentials) -> Account: ...
    def upload(self, creds: Credentials, folder: Path, slug: str) -> str: ...
    def dataset_ready(self, creds: Credentials, ref: str) -> str: ...  # ready | pending | error
    def submit(self, creds: Credentials, folder: Path, slug: str, code_file: str, datasets: list[str],
               timeout_seconds: int, internet: bool = False, gpu: bool = True) -> Submission: ...
    def status(self, creds: Credentials, kernel_ref: str) -> RunState: ...
    def logs(self, creds: Credentials, kernel_ref: str) -> str: ...
    def fetch(self, creds: Credentials, kernel_ref: str, dest: Path) -> list[Path]: ...
    def delete_kernel(self, creds: Credentials, kernel_ref: str) -> None: ...
    def delete_dataset(self, creds: Credentials, ref: str) -> None: ...


def get_provider() -> Provider:
    from app.core.config import get_settings
    if get_settings().remote_gpu_provider == "fake":
        from app.services.remote_gpu.fake import FakeProvider
        return FakeProvider.shared()
    from app.services.remote_gpu.kaggle import KaggleProvider
    return KaggleProvider()
