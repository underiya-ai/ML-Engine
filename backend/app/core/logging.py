"""Structured JSON logging + request correlation id."""

import json
import logging
import logging.handlers
from contextvars import ContextVar
from datetime import datetime, timezone

from app.core.config import get_settings


request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
user_id_var: ContextVar[str | None] = ContextVar("user_id", default=None)
org_id_var: ContextVar[str | None] = ContextVar("org_id", default=None)


class JsonFormatter(logging.Formatter):

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id_var.get(),
            "user_id": user_id_var.get(),
            "org_id": org_id_var.get(),
        }
        extra = getattr(record, "extra_fields", None)
        if extra:
            entry.update(extra)
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


class ContextFilter(logging.Filter):

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get() or "-"
        return True


def setup_logging() -> None:
    settings = get_settings()
    root = logging.getLogger()

    if getattr(root, "_aml_configured", False):
        return

    root.setLevel(logging.INFO)

    console = logging.StreamHandler()
    console.addFilter(ContextFilter())
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s"))
    root.addHandler(console)

    if settings.environment != "test":
        settings.log_dir.mkdir(parents=True, exist_ok=True)
        # Windows pe file rotate tabhi hoti hai jab koi aur process use khule na rakhe
        file_handler = logging.handlers.RotatingFileHandler(
            settings.log_dir / "app.log", maxBytes=10 * 1024 * 1024, backupCount=10, encoding="utf-8", delay=True
        )
        file_handler.setFormatter(JsonFormatter())
        root.addHandler(file_handler)

    root._aml_configured = True
