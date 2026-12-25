"""Phase 8: backup, restore check and deploy checks (real pg_dump / pg_restore on the test database)."""

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import text

from app.core.config import BACKEND_DIR, get_settings
from app.db.session import get_engine
from scripts import backup, restore

DAY0 = datetime(2026, 12, 1, 2, 0, tzinfo=timezone.utc)

try:
    PG_BIN = backup.find_pg_bin()
except backup.BackupError:  # no PostgreSQL client tools on this machine
    PG_BIN = None
needs_pg = pytest.mark.skipif(PG_BIN is None, reason="pg_dump not installed")


@pytest.fixture
def admin(monkeypatch):
    params = backup.db_params(get_settings().database_url)
    monkeypatch.setenv("PG_ADMIN_PASSWORD", params.password)
    return params


def _dataset_keys(dataset_id: str) -> set[str]:
    with get_engine().connect() as conn:
        rows = conn.execute(text("SELECT storage_key FROM dataset_versions WHERE dataset_id = :d"), {"d": dataset_id})
        return {r[0] for r in rows}


def _check_databases() -> list[str]:
    with get_engine().connect() as conn:
        return [r[0] for r in conn.execute(text("SELECT datname FROM pg_database WHERE datname LIKE 'aml_restore_check_%'"))]


@needs_pg
def test_backup_then_verify_restore(register, tmp_path, admin):
    user = register()
    upload = user.upload()
    assert upload.status_code == 201, upload.text
    keys = _dataset_keys(upload.json()["id"])
    assert keys

    dest = tmp_path / "backups"
    summary = backup.run_backup(dest, now=DAY0)
    assert summary["status"] == "ok"
    assert (dest / "db" / summary["dump"]).is_file()
    status = json.loads((dest / "last_backup.json").read_text(encoding="utf-8"))
    assert status["status"] == "ok" and status["keep_days"] == 7

    manifest = backup.read_manifest(dest / "manifests" / f"{summary['stamp']}.json")
    assert keys <= set(manifest["storage"]["files"])
    assert manifest["database"]["alembic_revision"]
    assert not any(k.startswith(("rt/", "remote_tmp/", "model_cache/")) for k in manifest["storage"]["files"])
    for key in keys:
        assert (backup.long_path(dest / "storage") / key).read_bytes() == \
            (Path(get_settings().storage_root) / key).read_bytes()

    # Nothing changed: the second run copies no file
    again = backup.run_backup(dest, now=DAY0 + timedelta(hours=1))
    assert again["copied_files"] == 0

    report = restore.verify(dest, dest / "manifests" / f"{again['stamp']}.json", admin, admin.user,
                            os.environ["PG_ADMIN_PASSWORD"], PG_BIN)
    assert not [p for p in report["problems"] if "alembic" in p]
    assert report["counts"]["datasets"] >= 1 and report["storage_keys"] >= len(keys)
    assert not keys & set(report["missing_keys"])
    # Only files that are gone from STORAGE_ROOT itself (left by other tests) may be missing
    assert all(not (Path(get_settings().storage_root) / k).exists() for k in report["missing_keys"])
    assert _check_databases() == []  # the temporary database is always dropped

    # A file lost from the backup is reported
    lost = sorted(keys)[0]
    (backup.long_path(dest / "storage") / lost).unlink()
    report = restore.verify(dest, dest / "manifests" / f"{again['stamp']}.json", admin, admin.user,
                            os.environ["PG_ADMIN_PASSWORD"], PG_BIN)
    assert not report["ok"] and any("missing from the backup storage" in p for p in report["problems"])
    assert _check_databases() == []


@needs_pg
def test_restore_into_new_database_and_folder(register, tmp_path, admin):
    user = register()
    dataset_id = user.upload().json()["id"]
    dest = tmp_path / "b"
    summary = backup.run_backup(dest, now=DAY0)
    manifest = backup.read_manifest(dest / "manifests" / f"{summary['stamp']}.json")
    password = os.environ["PG_ADMIN_PASSWORD"]

    with pytest.raises(backup.BackupError, match="already exists"):
        restore.restore_database(PG_BIN, admin, admin.user, password, dest / "db" / summary["dump"], admin.dbname)

    name = restore.CHECK_PREFIX + "newdb_test"
    try:
        restore.restore_database(PG_BIN, admin, admin.user, password, dest / "db" / summary["dump"], name)
        with restore._connect(admin, admin.user, password, name) as conn:
            found = conn.execute("SELECT count(*) FROM datasets WHERE id = %s", (dataset_id,)).fetchone()[0]
        assert found == 1
    finally:
        restore.drop_database(admin, admin.user, password, name)

    out = tmp_path / "restored"
    count = restore.restore_storage(dest, manifest, out)
    assert count == manifest["storage"]["file_count"]
    with pytest.raises(backup.BackupError, match="not empty"):
        restore.restore_storage(dest, manifest, out)
    with pytest.raises(backup.BackupError, match="Refusing"):
        restore.drop_database(admin, admin.user, password, admin.dbname)


@needs_pg
def test_retention_keeps_seven_days_and_prunes_storage(register, tmp_path):
    user = register()
    dest = tmp_path / "r"
    first = backup.run_backup(dest, now=DAY0)
    # A storage file that exists only in the first backup
    ghost = "zz_backup_test/ghost.bin"
    (backup.long_path(dest / "storage") / "zz_backup_test").mkdir(parents=True)
    (backup.long_path(dest / "storage") / ghost).write_bytes(b"x")
    path = dest / "manifests" / f"{first['stamp']}.json"
    data = backup.read_manifest(path)
    data["storage"]["files"][ghost] = [1, 0]
    path.write_text(json.dumps(data), encoding="utf-8")

    user.upload(name="second.csv")
    backup.run_backup(dest, now=DAY0 + timedelta(days=3))
    third = backup.run_backup(dest, now=DAY0 + timedelta(days=10))

    stamps = [p.stem for p in backup.manifests(dest)]
    assert first["stamp"] not in stamps and len(stamps) == 2     # day 0 is older than 7 days
    assert third["removed"]["backups"] == 1 and third["removed"]["storage_files"] >= 1
    assert not (backup.long_path(dest / "storage") / ghost).exists()
    assert len(list((dest / "db").glob("*.dump"))) == 2

    # Even a very old newest backup is never removed
    backup.prune(dest, 7, DAY0 + timedelta(days=400))
    assert [p.stem for p in backup.manifests(dest)] == [third["stamp"]]


@needs_pg
def test_damaged_dump_and_lock_and_bad_folder(tmp_path):
    dest = tmp_path / "d"
    summary = backup.run_backup(dest, now=DAY0)
    manifest = backup.read_manifest(dest / "manifests" / f"{summary['stamp']}.json")
    dump = dest / "db" / summary["dump"]
    with dump.open("r+b") as f:
        f.seek(100)
        f.write(b"broken!")
    with pytest.raises(backup.BackupError, match="checksum"):
        restore._check_dump(dest, manifest)

    (dest / backup.LOCK_NAME).write_text("1")
    with pytest.raises(backup.BackupError, match="Another backup"):
        backup.run_backup(dest, now=DAY0 + timedelta(days=1))
    (dest / backup.LOCK_NAME).unlink()

    with pytest.raises(backup.BackupError, match="inside STORAGE_ROOT"):
        backup.run_backup(Path(get_settings().storage_root) / "backups")


def test_db_params_reads_encoded_password():
    params = backup.db_params("postgresql+psycopg://app%40user:p%40ss%2Fw@db.local:6543/aml")
    assert (params.user, params.password, params.host, params.port, params.dbname) == \
        ("app@user", "p@ss/w", "db.local", 6543, "aml")
    env = params.env()
    assert env["PGPASSWORD"] == "p@ss/w" and env["PGDATABASE"] == "aml"
    with pytest.raises(backup.BackupError):
        backup.db_params("postgresql://u:p@host:5432/")


def test_check_deploy_flags_development_settings():
    from scripts import check_deploy

    report = check_deploy.check(production=True, https=True)
    text_out = json.dumps(report)
    assert not report["ok"]
    assert any("ENVIRONMENT" in e for e in report["errors"])
    assert any("RUN_JOBS_INLINE" in e for e in report["errors"])
    assert any("COOKIE_SECURE" in e for e in report["errors"])
    assert not any("migrations" in e for e in report["errors"])   # the test database is at head
    assert get_settings().secret_key.get_secret_value() not in text_out
    params = backup.db_params(get_settings().database_url)
    assert not params.password or params.password not in text_out


def test_env_file_outside_the_repo(tmp_path):
    env_file = tmp_path / "mlengine.env"
    env_file.write_text("GROQ_MODEL=model-from-env-file\n", encoding="utf-8")
    env = dict(os.environ, MLENGINE_ENV_FILE=str(env_file))
    env.pop("GROQ_MODEL", None)
    out = subprocess.run([sys.executable, "-c", "from app.core.config import get_settings; print(get_settings().groq_model)"],
                         cwd=BACKEND_DIR, env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "model-from-env-file"


@needs_pg
def test_backup_and_restore_paths_longer_than_windows_limit(tmp_path):
    """A deep storage key under a long backup folder is over 260 characters."""
    root = Path(get_settings().storage_root)
    key = "/".join(["0" * 36, "1" * 36, "datasets", "2" * 36, "workflows", "3" * 36, "models", "deep_model.joblib"])
    (root / key).parent.mkdir(parents=True, exist_ok=True)
    (root / key).write_bytes(b"model bytes")
    try:
        dest = tmp_path / ("very_long_backup_folder_name_" * 3)
        assert len(str(dest / "storage" / key)) > 260
        summary = backup.run_backup(dest, now=DAY0)
        manifest = backup.read_manifest(dest / "manifests" / f"{summary['stamp']}.json")
        assert key in manifest["storage"]["files"]
        out = tmp_path / ("restored_storage_folder_" * 3)
        assert restore.restore_storage(dest, manifest, out) == manifest["storage"]["file_count"]
        assert (backup.long_path(out) / key).read_bytes() == b"model bytes"
    finally:
        (root / key).unlink()
