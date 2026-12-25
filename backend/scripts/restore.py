"""
Restore or check a backup made by scripts.backup.

    # Check the newest backup: restore it into a temporary database, check it, drop it
    python -m scripts.restore --dest D:\\MLEngineBackups --verify

    # Restore into a NEW database (an existing database is never overwritten) and a new storage folder
    python -m scripts.restore --dest D:\\MLEngineBackups --backup 20261225T020000Z \\
        --target-db aml_platform_restored --storage-to D:\\MLEngineData\\storage_restored

Creating a database needs a PostgreSQL role with CREATEDB (usually postgres): --admin-user, and its
password from PG_ADMIN_PASSWORD or a hidden prompt. Restored objects belong to the app's own role
(the user in DATABASE_URL). After a restore, point DATABASE_URL / STORAGE_ROOT at the new names.
"""

import argparse
import getpass
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from scripts.backup import (STAMP_FORMAT, BackupError, DbParams, _exe, db_params, find_pg_bin, long_path,
                            manifests, read_manifest, run, sha256_of)

DB_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
CHECK_PREFIX = "aml_restore_check_"
# Columns that name a file or folder under STORAGE_ROOT
STORAGE_COLUMNS = [("datasets", "storage_key"), ("dataset_versions", "storage_key"),
                   ("dataset_profiles", "artifact_key"), ("model_candidates", "artifact_key"),
                   ("model_versions", "artifact_key")]
COUNT_TABLES = ["organizations", "users", "datasets", "dataset_versions", "workflows", "model_versions"]


def pick_manifest(dest: Path, backup: str | None) -> Path:
    found = manifests(dest)
    if not found:
        raise BackupError(f"No backups in {dest}")
    if not backup or backup == "latest":
        return found[-1]
    path = dest / "manifests" / f"{backup}.json"
    if not path.is_file():
        raise BackupError(f"Backup {backup} not found; have: {', '.join(p.stem for p in found[-7:])}")
    return path


def _connect(params: DbParams, user: str, password: str, dbname: str):
    import psycopg

    return psycopg.connect(host=params.host, port=params.port, user=user, password=password,
                           dbname=dbname, autocommit=True, connect_timeout=15)


def database_exists(params: DbParams, user: str, password: str, name: str) -> bool:
    with _connect(params, user, password, "postgres") as conn:
        return conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone() is not None


def create_database(params: DbParams, user: str, password: str, name: str, owner: str) -> None:
    from psycopg import sql

    if not DB_NAME.match(name):
        raise BackupError("Database names must be lowercase letters, digits and underscores")
    if database_exists(params, user, password, name):
        raise BackupError(f"Database {name} already exists: restore never overwrites a database")
    with _connect(params, user, password, "postgres") as conn:
        conn.execute(sql.SQL("CREATE DATABASE {} OWNER {}").format(sql.Identifier(name), sql.Identifier(owner)))


def drop_database(params: DbParams, user: str, password: str, name: str) -> None:
    from psycopg import sql

    if not name.startswith(CHECK_PREFIX):  # only the temporary check databases are ever dropped
        raise BackupError(f"Refusing to drop {name}")
    with _connect(params, user, password, "postgres") as conn:
        conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


def restore_database(pg_bin: Path, params: DbParams, admin_user: str, admin_password: str,
                     dump: Path, target: str) -> None:
    create_database(params, admin_user, admin_password, target, owner=params.user)
    env = params.env(user=admin_user, password=admin_password)
    run([str(pg_bin / _exe("pg_restore")), "--no-owner", f"--role={params.user}", "--no-password",
         "--exit-on-error", "--single-transaction", f"--dbname={target}", str(dump)], env)


def _check_dump(dest: Path, manifest: dict) -> Path:
    dump = dest / "db" / manifest["database"]["file"]
    if not dump.is_file():
        raise BackupError(f"Dump file {dump.name} is missing")
    if sha256_of(dump) != manifest["database"]["sha256"]:
        raise BackupError(f"Dump file {dump.name} does not match its checksum (damaged)")
    return dump


def check_restored(params: DbParams, user: str, password: str, dbname: str, dest: Path, manifest: dict) -> dict:
    """Compare a restored database with its manifest and the backup's storage folder."""
    from psycopg import sql

    problems: list[str] = []
    store = long_path(dest / "storage")
    listed = manifest["storage"]["files"]
    with _connect(params, user, password, dbname) as conn:
        revision = sorted(r[0] for r in conn.execute("SELECT version_num FROM alembic_version"))
        if revision != manifest["database"]["alembic_revision"]:
            problems.append(f"alembic revision {revision} differs from the manifest "
                            f"{manifest['database']['alembic_revision']}")
        counts = {t: conn.execute(sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(t))).fetchone()[0]
                  for t in COUNT_TABLES}
        keys: set[str] = set()
        for table, column in STORAGE_COLUMNS:
            rows = conn.execute(sql.SQL("SELECT DISTINCT {} FROM {} WHERE {} IS NOT NULL").format(
                sql.Identifier(column), sql.Identifier(table), sql.Identifier(column)))
            keys.update(r[0] for r in rows)

    listed_dirs = {k.rsplit("/", 1)[0] for k in listed}
    missing = sorted(k for k in keys if k not in listed and not any(d == k or d.startswith(k + "/")
                                                                    for d in listed_dirs))
    if missing:
        problems.append(f"{len(missing)} file(s) named in the database are not in the backup, e.g. {missing[0]}")
    absent, changed = [], []
    for key, (size, mtime_ns) in listed.items():
        try:
            st = (store / key).stat()
        except FileNotFoundError:
            absent.append(key)
            continue
        if st.st_size != size or st.st_mtime_ns != mtime_ns:
            changed.append(key)
    if absent:
        problems.append(f"{len(absent)} listed file(s) missing from the backup storage, e.g. {absent[0]}")
    return {"ok": not problems, "problems": problems, "counts": counts, "storage_keys": len(keys),
            "files_listed": len(listed), "missing_keys": missing[:50],
            # A file overwritten after this backup (e.g. a cache): restoring gives its newer version
            "changed_since": len(changed)}


def restore_storage(dest: Path, manifest: dict, target: Path) -> int:
    shown = Path(target).resolve()
    target = long_path(target)
    if target.exists() and any(target.iterdir()):
        raise BackupError(f"{shown} is not empty: restore storage into a new folder")
    store = long_path(dest / "storage")
    count = 0
    for key in manifest["storage"]["files"]:
        source = store / key
        if not source.is_file():
            continue
        out = target / key
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, out)
        count += 1
    return count


def verify(dest: Path, manifest_path: Path, params: DbParams, admin_user: str, admin_password: str,
           pg_bin: Path) -> dict:
    manifest = read_manifest(manifest_path)
    dump = _check_dump(dest, manifest)
    name = CHECK_PREFIX + datetime.now(timezone.utc).strftime(STAMP_FORMAT).lower()
    try:
        restore_database(pg_bin, params, admin_user, admin_password, dump, name)
        report = check_restored(params, admin_user, admin_password, name, dest, manifest)
    finally:
        drop_database(params, admin_user, admin_password, name)
    report["backup"] = manifest_path.stem
    return report


def _admin_password(user: str) -> str:
    password = os.environ.get("PG_ADMIN_PASSWORD")
    if password is None:
        if not sys.stdin.isatty():
            raise BackupError("Set PG_ADMIN_PASSWORD or run in a console to type the password")
        password = getpass.getpass(f"Password for PostgreSQL role '{user}': ")
    return password


def main(argv: list[str] | None = None) -> int:
    from app.core.config import get_settings

    parser = argparse.ArgumentParser(description="Restore or check an ML Engine backup.")
    parser.add_argument("--dest", required=True, help="backup folder")
    parser.add_argument("--backup", default="latest", help="backup stamp, e.g. 20261225T020000Z (default: newest)")
    parser.add_argument("--verify", action="store_true", help="restore into a temporary database, check, drop it")
    parser.add_argument("--target-db", help="new database to restore into (must not exist)")
    parser.add_argument("--storage-to", help="new, empty folder to restore the storage files into")
    parser.add_argument("--admin-user", default="postgres", help="role with CREATEDB (default postgres)")
    parser.add_argument("--pg-bin", help="folder of pg_restore.exe")
    args = parser.parse_args(argv)
    if not args.verify and not (args.target_db or args.storage_to):
        parser.error("give --verify, or --target-db and/or --storage-to")

    dest = Path(args.dest).resolve()
    try:
        manifest_path = pick_manifest(dest, args.backup)
        params = db_params(get_settings().database_url)
        pg_bin = find_pg_bin(args.pg_bin)
        if args.verify:
            report = verify(dest, manifest_path, params, args.admin_user, _admin_password(args.admin_user), pg_bin)
            print(json.dumps(report, indent=2))
            return 0 if report["ok"] else 1
        manifest = read_manifest(manifest_path)
        result = {"backup": manifest_path.stem}
        if args.target_db:
            dump = _check_dump(dest, manifest)
            restore_database(pg_bin, params, args.admin_user, _admin_password(args.admin_user), dump, args.target_db)
            result["database"] = args.target_db
        if args.storage_to:
            result["storage_files"] = restore_storage(dest, manifest, Path(args.storage_to))
            result["storage_to"] = str(Path(args.storage_to).resolve())
        print(json.dumps(result, indent=2))
        return 0
    except BackupError as e:
        print(f"Restore failed: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # e.g. the database is down: one clear line, never the connection URL
        print(f"Restore failed: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
