"""
Storage abstraction. LocalStorage for now; S3 / Azure Blob plug in behind the same interface in Phase 8.

Names on disk are always UUID-based (no trouble with Windows reserved names like CON/NUL,
long paths, or two files with the same name).
"""

import os
import shutil
import time
import uuid
from pathlib import Path
from typing import BinaryIO, Protocol

from app.core.config import get_settings
from app.core.errors import BadRequest
from app.services.tabular_io import StreamStats, replace_with_retry


class StorageBackend(Protocol):
    def save_stream(self, key: str, stream: BinaryIO, max_bytes: int) -> StreamStats: ...
    def key_of(self, path: Path) -> str: ...
    def path(self, key: str) -> Path: ...
    def exists(self, key: str) -> bool: ...
    def delete_prefix(self, prefix: str) -> None: ...


def dataset_prefix(org_id: uuid.UUID, workspace_id: uuid.UUID, dataset_id: uuid.UUID) -> str:
    return f"{org_id}/{workspace_id}/datasets/{dataset_id}"


def workflow_prefix(org_id: uuid.UUID, workspace_id: uuid.UUID, workflow_id: uuid.UUID) -> str:
    return f"{org_id}/{workspace_id}/workflows/{workflow_id}"


class LocalStorage:

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        # a key can never escape the storage root
        if self.root not in path.parents and path != self.root:
            raise BadRequest("Invalid storage key")
        return path

    def exists(self, key: str) -> bool:
        return self.path(key).exists()

    def key_of(self, path: Path) -> str:
        """Absolute path inside storage -> key (the DB always stores keys, never paths)."""
        path = Path(path).resolve()
        if self.root not in path.parents:
            raise ValueError("Path is outside storage root")
        return path.relative_to(self.root).as_posix()

    def save_stream(self, key: str, stream: BinaryIO, max_bytes: int) -> StreamStats:
        """
        Write the stream to disk and, in the SAME pass, compute size + SHA-256 + UTF-8 validity
        (a 500 MB file never has to be read twice).
        """
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        stats = StreamStats()

        try:
            with open(tmp, "wb") as out:
                while chunk := stream.read(1024 * 1024):
                    if stats.size + len(chunk) > max_bytes:
                        raise BadRequest(f"File is larger than {max_bytes // (1024 * 1024)} MB", code="file_too_large")
                    stats.update(chunk)
                    out.write(chunk)
            replace_with_retry(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()

        return stats.finish()

    def delete_prefix(self, prefix: str) -> None:
        target = self.path(prefix)
        # On Windows an open file cannot be deleted right away; wait briefly and retry
        for attempt in range(3):
            try:
                if target.is_dir():
                    shutil.rmtree(target)
                elif target.exists():
                    target.unlink()
                return
            except PermissionError:
                if attempt == 2:
                    raise
                time.sleep(0.5)


_storage: LocalStorage | None = None


def get_storage() -> LocalStorage:
    global _storage
    if _storage is None:
        _storage = LocalStorage(get_settings().storage_root)
    return _storage


# Longest key the app writes, relative to storage_root:
# {org}/{workspace}/datasets/{dataset}/workflows/{workflow}/models/hist_gradient_boosting.joblib
# (Phase 5; before that: .../workflows/{workflow}/encoded.parquet.part)
LONGEST_KEY = len("/".join(["0" * 36, "0" * 36, "datasets", "0" * 36, "workflows", "0" * 36, "models",
                            "hist_gradient_boosting.joblib"]))
WINDOWS_MAX_PATH = 259  # 260 including the terminating NUL


def long_paths_enabled() -> bool:
    if os.name != "nt":
        return True
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
            return winreg.QueryValueEx(key, "LongPathsEnabled")[0] == 1
    except OSError:
        return False


def check_path_budget(root: Path) -> None:
    """
    Windows refuses paths over 260 characters unless long paths are enabled. Fail at startup
    with a clear message instead of failing later inside a pipeline.
    """
    needed = len(str(Path(root).resolve())) + 1 + LONGEST_KEY
    if needed > WINDOWS_MAX_PATH and not long_paths_enabled():
        raise RuntimeError(
            f"STORAGE_ROOT is too long for Windows paths: files would need {needed} characters "
            f"(limit {WINDOWS_MAX_PATH}). Use a root of at most {WINDOWS_MAX_PATH - 1 - LONGEST_KEY} "
            f"characters (for example D:\\aml-storage) or enable LongPathsEnabled."
        )
