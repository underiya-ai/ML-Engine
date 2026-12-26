"""
Checks the settings a Windows service install needs, before anything is installed.

    python -m scripts.check_deploy            # development checks
    python -m scripts.check_deploy --production --https

Prints one JSON object ({"ok", "errors", "warnings", "info"}) and exits 1 when there are errors.
Never prints a secret: the database is shown as host:port/name only.
"""

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

from app.core.config import BACKEND_DIR, get_settings

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _alembic_heads() -> set[str]:
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    config = Config(str(BACKEND_DIR / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    return set(ScriptDirectory.from_config(config).get_heads())


def _database_revision(url: str) -> set[str]:
    from alembic.runtime.migration import MigrationContext
    from sqlalchemy import create_engine

    engine = create_engine(url, pool_pre_ping=True)
    try:
        with engine.connect() as conn:
            return set(MigrationContext.configure(conn).get_current_heads())
    finally:
        engine.dispose()


def _writable(folder: Path) -> bool:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / ".write_check"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def check(production: bool, https: bool, migrations: bool = True) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    settings = get_settings()
    db = urlsplit(settings.database_url)
    info = {
        "environment": settings.environment,
        "database": f"{db.hostname}:{db.port or 5432}{db.path}",
        "storage_root": str(Path(settings.storage_root).resolve()),
        "log_dir": str(Path(settings.log_dir).resolve()),
        "mlflow": settings.mlflow_tracking_uri or None,
    }

    if production and settings.environment != "production":
        errors.append(f"ENVIRONMENT is '{settings.environment}'; set ENVIRONMENT=production")
    if settings.run_jobs_inline:
        errors.append("RUN_JOBS_INLINE=true runs training inside web requests; remove it (the worker service runs jobs)")
    if https and not settings.cookie_secure:
        errors.append("COOKIE_SECURE must be true behind HTTPS (the refresh cookie would travel without it)")
    if production and not https:
        warnings.append("No HTTPS certificate: logins travel in plain text. Use HTTP only for a local test")
    if production and not settings.rate_limit_enabled:
        warnings.append("RATE_LIMIT_ENABLED=false: the login endpoints are not rate limited")
    # Phase 9: going live
    if production and settings.signup_mode == "open":
        warnings.append("SIGNUP_MODE=open: anyone can create an account and use this machine; "
                        "use SIGNUP_MODE=approval (a platform admin approves new accounts)")
    if not (settings.smtp_host and settings.smtp_from):
        warnings.append("SMTP_HOST / SMTP_FROM are not set: password reset, invites and approval emails "
                        "cannot be sent")
    if production and "localhost" in settings.public_base_url:
        warnings.append(f"PUBLIC_BASE_URL is {settings.public_base_url}: links in emails will not open for "
                        f"other people; set it to the public address (https://...)")
    if https and not settings.public_base_url.startswith("https://"):
        errors.append("PUBLIC_BASE_URL must start with https:// behind HTTPS")
    if production and settings.malware_scan != "required":
        warnings.append(f"MALWARE_SCAN={settings.malware_scan}: uploads may be stored without a virus scan; "
                        f"use MALWARE_SCAN=required")
    if settings.malware_scan != "off":
        from app.services import malware
        if malware.defender_path() is None:
            (errors if settings.malware_scan == "required" else warnings).append(
                "Microsoft Defender (MpCmdRun.exe) was not found: uploads cannot be scanned")
    if not (settings.groq_api_key or settings.google_api_key):
        warnings.append("No LLM key (GROQ_API_KEY or GOOGLE_API_KEY): agents use their rule-based fallbacks")

    if settings.mlflow_tracking_uri:
        uri = urlsplit(settings.mlflow_tracking_uri)
        if uri.scheme in ("http", "https") and uri.hostname not in LOCAL_HOSTS:
            errors.append("MLFLOW_TRACKING_URI must point to 127.0.0.1 (MLflow is never public)")

    try:
        from app.services.storage import check_path_budget

        check_path_budget(Path(settings.storage_root))
    except RuntimeError as e:
        errors.append(str(e))
    for name, folder in (("STORAGE_ROOT", settings.storage_root), ("LOG_DIR", settings.log_dir)):
        if not _writable(Path(folder)):
            errors.append(f"{name} {folder} is not writable")

    try:
        current = _database_revision(settings.database_url)
        info["database_revision"] = sorted(current)
        if migrations:
            heads = _alembic_heads()
            if current != heads:
                errors.append(f"Database migrations are not at head (database {sorted(current) or 'empty'}, "
                              f"code {sorted(heads)}): run `alembic upgrade head`")
    except Exception as e:  # a wrong password or a stopped server: say so, without the URL
        errors.append(f"Database not reachable at {info['database']}: {type(e).__name__}")

    return {"ok": not errors, "errors": errors, "warnings": warnings, "info": info}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--production", action="store_true", help="require ENVIRONMENT=production")
    parser.add_argument("--https", action="store_true", help="the site is served over HTTPS")
    parser.add_argument("--skip-migrations", action="store_true", help="do not compare migrations (before upgrade)")
    args = parser.parse_args(argv)
    report = check(args.production, args.https, migrations=not args.skip_migrations)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
