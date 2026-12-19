"""App settings: read from .env and validated at startup."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        # Later files override earlier ones
        env_file=(PROJECT_DIR / ".env", BACKEND_DIR / ".env"),
        # utf-8-sig: a .env written by PowerShell with a BOM is still read correctly
        env_file_encoding="utf-8-sig",
        extra="ignore",
    )

    app_name: str = "Autonomous ML Platform"
    environment: Literal["development", "test", "production"] = "development"

    # Database (sync psycopg 3 driver, which avoids the Windows ProactorEventLoop issue)
    database_url: str = Field(..., description="postgresql+psycopg://user:pass@localhost:5432/db")

    # Auth
    secret_key: SecretStr = Field(..., min_length=32)
    access_token_minutes: int = 15
    refresh_token_days: int = 30
    cookie_secure: bool = False  # True in production (HTTPS)

    # LLM providers (configurable)
    groq_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"
    gemini_model: str = "gemini-3-flash-preview"

    # Storage
    storage_root: Path = BACKEND_DIR / "storage"
    max_upload_mb: int = 500

    # Background jobs (Phase 5). run_jobs_inline: the API runs the job itself, in the
    # request (tests, quick demos). Production: false + one or more `python -m app.worker`.
    run_jobs_inline: bool = False
    job_heartbeat_seconds: int = 10
    job_stale_seconds: int = 120
    worker_cpus: int | None = None  # threads one training job may use; default: all cores - 1
    # Upper limit on any training budget, in seconds (tests and demos). None = the approved budget.
    training_budget_cap_seconds: float | None = None

    # HTTP
    frontend_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    rate_limit_enabled: bool = True
    log_dir: Path = BACKEND_DIR / "logs"

    @field_validator("database_url")
    @classmethod
    def _psycopg_driver(cls, value: str) -> str:
        if value.startswith("postgresql://"):
            value = value.replace("postgresql://", "postgresql+psycopg://", 1)
        if not value.startswith("postgresql+psycopg://"):
            raise ValueError("DATABASE_URL must be a postgresql+psycopg:// URL")
        return value

    @property
    def psycopg_conninfo(self) -> str:
        """Plain libpq URL for the LangGraph checkpointer."""
        return self.database_url.replace("postgresql+psycopg://", "postgresql://", 1)

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.frontend_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
