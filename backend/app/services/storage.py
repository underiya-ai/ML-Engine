"""
Storage abstraction. Abhi LocalStorage; Phase 8 me S3 / Azure Blob isi interface ke peeche aayenge.

Disk pe naam hamesha UUID based hote hain (Windows reserved names jaise CON/NUL,
lambe paths aur same naam ki do files ki dikkat khatam).
"""

import shutil
import time
import uuid
from pathlib import Path
from typing import BinaryIO, Protocol

from app.core.config import get_settings
from app.core.errors import BadRequest


class StorageBackend(Protocol):
    def save_stream(self, key: str, stream: BinaryIO, max_bytes: int) -> int: ...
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
        # key se root ke bahar nikalna impossible
        if self.root not in path.parents and path != self.root:
            raise BadRequest("Invalid storage key")
        return path

    def exists(self, key: str) -> bool:
        return self.path(key).exists()

    def save_stream(self, key: str, stream: BinaryIO, max_bytes: int) -> int:
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        written = 0

        try:
            with open(tmp, "wb") as out:
                while chunk := stream.read(1024 * 1024):
                    written += len(chunk)
                    if written > max_bytes:
                        raise BadRequest(f"File is larger than {max_bytes // (1024 * 1024)} MB", code="file_too_large")
                    out.write(chunk)
            tmp.replace(path)
        finally:
            if tmp.exists():
                tmp.unlink()

        return written

    def delete_prefix(self, prefix: str) -> None:
        target = self.path(prefix)
        # Windows pe khuli file turant delete nahi hoti; thoda ruk ke retry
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
