"""
Nightly backup: the PostgreSQL database (pg_dump) and the storage folder (datasets, models).

    python -m scripts.backup --dest D:\\MLEngineBackups            # keep 7 days
    python -m scripts.backup --dest D:\\MLEngineBackups --keep-days 14 --include-model-cache

Layout of the backup folder:

    db/<db>_<stamp>.dump        pg_dump custom format, checked with pg_restore --list
    storage/<key>               files of STORAGE_ROOT; only new or changed files are copied
    manifests/<stamp>.json      dump file + sha256, alembic revision, every storage file (size, mtime)
    last_backup.json            status of the last run (ok / failed), for admins and monitoring

The database is dumped first and the storage copied after it: a file is written before the row
that names it is committed, so every file the dump refers to is in the copy.

Dumps older than --keep-days are removed, but the newest good backup is always kept. Storage
files that no remaining manifest lists are removed too. The password reaches pg_dump through the
PGPASSWORD environment variable, never the command line.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import unquote, urlsplit

STAMP_FORMAT = "%Y%m%dT%H%M%SZ"
TEMP_DIRS = {"rt", "remote_tmp"}   # Kaggle run folders, rebuilt on every run
MODEL_CACHE = "model_cache"        # pretrained models: `python -m scripts.download_models` gets them again
LOCK_NAME = ".backup.lock"
LOCK_STALE_HOURS = 12
DUMP_TIMEOUT_SECONDS = 6 * 3600


class BackupError(RuntimeError):
    pass


@dataclass(frozen=True)
class DbParams:
    host: str
    port: int
    user: str
    password: str
    dbname: str

    def env(self, user: str | None = None, password: str | None = None) -> dict[str, str]:
        """libpq environment for pg_dump / pg_restore: the password stays off the command line."""
        env = dict(os.environ)
        env.update(PGHOST=self.host, PGPORT=str(self.port), PGUSER=user or self.user,
                   PGDATABASE=self.dbname, PGPASSWORD=password if password is not None else self.password,
                   PGCONNECT_TIMEOUT="15")
        return env


def db_params(url: str) -> DbParams:
    parts = urlsplit(url.replace("postgresql+psycopg://", "postgresql://", 1))
    if parts.scheme != "postgresql" or not parts.path.strip("/"):
        raise BackupError("DATABASE_URL must be postgresql://user:password@host:port/database")
    return DbParams(host=parts.hostname or "localhost", port=parts.port or 5432,
                    user=unquote(parts.username or ""), password=unquote(parts.password or ""),
                    dbname=unquote(parts.path.strip("/")))


def find_pg_bin(explicit: str | Path | None = None) -> Path:
    """pg_dump's folder: --pg-bin, PG_BIN, the newest C:\\Program Files\\PostgreSQL\\<ver>\\bin, or PATH."""
    candidates: list[Path] = []
    for value in (explicit, os.environ.get("PG_BIN")):
        if value:
            candidates.append(Path(value))
    root = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "PostgreSQL"
    if root.is_dir():
        versions = sorted((p for p in root.iterdir() if p.is_dir()),
                          key=lambda p: int("".join(c for c in p.name if c.isdigit()) or 0), reverse=True)
        candidates.extend(v / "bin" for v in versions)
    found = shutil.which("pg_dump")
    if found:
        candidates.append(Path(found).parent)
    for folder in candidates:
        if (folder / _exe("pg_dump")).is_file():
            return folder
    raise BackupError("pg_dump not found: pass --pg-bin \"C:\\Program Files\\PostgreSQL\\<ver>\\bin\"")


def long_path(path: Path) -> Path:
    """
    Windows extended-length form (\\\\?\\C:\\...): the backup folder plus a deep storage key
    (org/workspace/datasets/<id>/workflows/<id>/models/...) easily passes the 260-character limit.
    """
    path = Path(path).resolve()
    text = str(path)
    if os.name != "nt" or text.startswith("\\\\?\\"):
        return path
    if text.startswith("\\\\"):                      # \\server\share -> \\?\UNC\server\share
        return Path("\\\\?\\UNC\\" + text[2:])
    return Path("\\\\?\\" + text)


def _exe(name: str) -> str:
    return f"{name}.exe" if os.name == "nt" else name


def run(cmd: list[str], env: dict[str, str], timeout: float = DUMP_TIMEOUT_SECONDS) -> str:
    try:
        done = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout,
                              encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired as e:
        raise BackupError(f"{Path(cmd[0]).name} did not finish in {timeout:.0f} s") from e
    if done.returncode != 0:
        tail = " | ".join(done.stderr.strip().splitlines()[-3:])
        raise BackupError(f"{Path(cmd[0]).name} failed ({done.returncode}): {tail}")
    return done.stdout


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class BackupLock:
    """One backup at a time per folder. A lock older than 12 hours is from a crashed run."""

    def __init__(self, dest: Path):
        self.path = dest / LOCK_NAME
        self.fd: int | None = None

    def __enter__(self):
        if self.path.exists() and time.time() - self.path.stat().st_mtime > LOCK_STALE_HOURS * 3600:
            self.path.unlink(missing_ok=True)
        try:
            self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as e:
            raise BackupError(f"Another backup is running (lock file {self.path})") from e
        os.write(self.fd, str(os.getpid()).encode())
        return self

    def __exit__(self, *_):
        if self.fd is not None:
            os.close(self.fd)
        self.path.unlink(missing_ok=True)


def dump_database(pg_bin: Path, params: DbParams, folder: Path, stamp: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / f"{params.dbname}_{stamp}.dump"
    partial = final.with_name(final.name + ".partial")
    env = params.env()
    run([str(pg_bin / _exe("pg_dump")), "--format=custom", "--compress=6", "--no-password",
         f"--file={partial}", params.dbname], env)
    # A dump pg_restore cannot list is broken: never give it the real name
    run([str(pg_bin / _exe("pg_restore")), "--list", str(partial)], env, timeout=600)
    os.replace(partial, final)
    return final


def alembic_revision(url: str) -> list[str]:
    from alembic.runtime.migration import MigrationContext
    from sqlalchemy import create_engine

    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            return sorted(MigrationContext.configure(conn).get_current_heads())
    finally:
        engine.dispose()


def _walk(root: Path, skip_top: set[str]):
    """Regular files under root (no links or junctions), as (posix key, stat)."""
    stack = [root]
    while stack:
        folder = stack.pop()
        with os.scandir(folder) as entries:
            for entry in entries:
                if entry.is_symlink() or (os.name == "nt" and entry.is_junction()):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if folder == root and entry.name in skip_top:
                        continue
                    stack.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    path = Path(entry.path)
                    yield path.relative_to(root).as_posix(), entry.stat(follow_symlinks=False)


def copy_storage(root: Path, store: Path, include_model_cache: bool = False) -> tuple[dict, int, int]:
    """Copy new or changed files. Returns ({key: [size, mtime_ns]}, files copied, bytes copied)."""
    skip = set(TEMP_DIRS) | (set() if include_model_cache else {MODEL_CACHE})
    files: dict[str, list[int]] = {}
    copied = copied_bytes = 0
    root, store = long_path(root), long_path(store)
    if not root.is_dir():
        return files, 0, 0
    for key, st in _walk(root, skip):
        target = store / key
        files[key] = [st.st_size, st.st_mtime_ns]
        try:
            same = target.stat()
            if same.st_size == st.st_size and same.st_mtime_ns == st.st_mtime_ns:
                continue
        except FileNotFoundError:
            pass
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(target.name + ".copying")
        try:
            shutil.copy2(root / key, temp)
            os.replace(temp, target)
        except FileNotFoundError:  # removed while the backup ran (a dataset was deleted)
            temp.unlink(missing_ok=True)
            files.pop(key, None)
            continue
        copied += 1
        copied_bytes += st.st_size
    return files, copied, copied_bytes


def manifests(dest: Path) -> list[Path]:
    folder = dest / "manifests"
    return sorted(folder.glob("*.json")) if folder.is_dir() else []


def read_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def prune(dest: Path, keep_days: int, now: datetime) -> dict:
    """Remove backups older than keep_days (never the newest one) and storage files no manifest lists."""
    cutoff = now - timedelta(days=keep_days)
    all_manifests = manifests(dest)
    removed_backups = 0
    for path in all_manifests[:-1]:   # the newest backup always stays
        stamp = datetime.strptime(path.stem, STAMP_FORMAT).replace(tzinfo=timezone.utc)
        if stamp >= cutoff:
            continue
        dump = dest / "db" / read_manifest(path)["database"]["file"]
        dump.unlink(missing_ok=True)
        path.unlink()
        removed_backups += 1

    # A dump left by a crashed run
    for partial in (dest / "db").glob("*.partial") if (dest / "db").is_dir() else []:
        if now.timestamp() - partial.stat().st_mtime > 86400:
            partial.unlink(missing_ok=True)

    keep: set[str] = set()
    for path in manifests(dest):
        keep.update(read_manifest(path)["storage"]["files"])
    store = long_path(dest / "storage")
    removed_files = 0
    if store.is_dir():
        for key, _ in list(_walk(store, set())):
            if key not in keep:
                (store / key).unlink(missing_ok=True)
                removed_files += 1
        for folder in sorted((p for p in store.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
            try:
                folder.rmdir()  # only empty folders
            except OSError:
                pass
    return {"backups": removed_backups, "storage_files": removed_files}


def _write_status(dest: Path, status: dict) -> None:
    temp = dest / "last_backup.json.tmp"
    temp.write_text(json.dumps(status, indent=2), encoding="utf-8")
    os.replace(temp, dest / "last_backup.json")


def run_backup(dest: Path, keep_days: int = 7, include_model_cache: bool = False,
               pg_bin: str | Path | None = None, now: datetime | None = None) -> dict:
    from app.core.config import get_settings

    if keep_days < 1:
        raise BackupError("--keep-days must be at least 1")
    settings = get_settings()
    dest = Path(dest).resolve()
    storage_root = Path(settings.storage_root).resolve()
    if dest == storage_root or storage_root in dest.parents or dest in storage_root.parents:
        raise BackupError("The backup folder must not be inside STORAGE_ROOT (or contain it)")
    dest.mkdir(parents=True, exist_ok=True)
    now = now or datetime.now(timezone.utc)
    stamp = now.strftime(STAMP_FORMAT)
    started = time.monotonic()

    with BackupLock(dest):
        try:
            if (dest / "manifests" / f"{stamp}.json").exists():
                raise BackupError(f"A backup named {stamp} already exists")
            params = db_params(settings.database_url)
            pg = find_pg_bin(pg_bin)
            revision = alembic_revision(settings.database_url)
            dump = dump_database(pg, params, dest / "db", stamp)
            files, copied, copied_bytes = copy_storage(storage_root, dest / "storage", include_model_cache)
            manifest = {
                "created_at": now.isoformat(),
                "database": {"name": params.dbname, "file": dump.name, "bytes": dump.stat().st_size,
                             "sha256": sha256_of(dump), "alembic_revision": revision},
                "storage": {"root": str(storage_root), "model_cache": include_model_cache,
                            "file_count": len(files), "bytes": sum(v[0] for v in files.values()),
                            "files": files},
            }
            (dest / "manifests").mkdir(exist_ok=True)
            temp = dest / "manifests" / f"{stamp}.json.tmp"
            temp.write_text(json.dumps(manifest), encoding="utf-8")
            os.replace(temp, dest / "manifests" / f"{stamp}.json")
            removed = prune(dest, keep_days, now)
            summary = {"status": "ok", "stamp": stamp, "finished_at": datetime.now(timezone.utc).isoformat(),
                       "seconds": round(time.monotonic() - started, 1), "dump": dump.name,
                       "dump_mb": round(dump.stat().st_size / 2**20, 1), "storage_files": len(files),
                       "copied_files": copied, "copied_mb": round(copied_bytes / 2**20, 1),
                       "removed": removed, "keep_days": keep_days}
            _write_status(dest, summary)
            return summary
        except Exception as e:
            _write_status(dest, {"status": "failed", "stamp": stamp,
                                 "finished_at": datetime.now(timezone.utc).isoformat(),
                                 "error": f"{type(e).__name__}: {e}"})
            raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Back up the ML Engine database and storage folder.")
    parser.add_argument("--dest", required=True, help="backup folder, e.g. D:\\MLEngineBackups")
    parser.add_argument("--keep-days", type=int, default=7, help="days of dumps to keep (default 7)")
    parser.add_argument("--include-model-cache", action="store_true", help="also copy the pretrained models")
    parser.add_argument("--pg-bin", help="folder of pg_dump.exe")
    args = parser.parse_args(argv)
    try:
        summary = run_backup(Path(args.dest), args.keep_days, args.include_model_cache, args.pg_bin)
    except BackupError as e:
        print(f"Backup failed: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # e.g. the database is down: one clear line, never the connection URL
        print(f"Backup failed: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
