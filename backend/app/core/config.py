"""App settings: read from .env and validated at startup."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_DIR = BACKEND_DIR.parent


def _env_files() -> tuple[Path, ...]:
    """The repo .env files, then MLENGINE_ENV_FILE (production: a file outside the repo, ACL-locked)."""
    files = [PROJECT_DIR / ".env", BACKEND_DIR / ".env"]
    extra = os.environ.get("MLENGINE_ENV_FILE")
    if extra:
        files.append(Path(extra))
    return tuple(files)


class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        # Later files override earlier ones
        env_file=_env_files(),
        # utf-8-sig: a .env written by PowerShell with a BOM is still read correctly
        env_file_encoding="utf-8-sig",
        extra="ignore",
        # A missing setting must never print the others (API keys) in the error message
        hide_input_in_errors=True,
    )

    app_name: str = "ML Engine"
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

    # Experiment tracking (Phase 6). None = MLflow off. Dev: sqlite:///C:/aml/mlflow.db;
    # production: the MLflow server service on 127.0.0.1 (never public).
    mlflow_tracking_uri: str | None = None
    mlflow_experiment_prefix: str = "aml"
    mlflow_artifact_root: str | None = None  # None: local storage (sqlite) or the server default
    mlflow_ui_url: str | None = None         # link shown in the app, e.g. http://127.0.0.1:5000

    # Inference (Phase 6)
    predict_max_rows: int = 1000
    predict_file_max_rows: int = 100_000
    predict_file_max_mb: int = 50
    model_cache_size: int = 8

    # NLP (Phase 7c). Pretrained models live in plain folders here (no Hugging Face cache);
    # fill it once with `python -m scripts.download_models`. None = storage_root / "model_cache".
    nlp_model_dir: Path | None = None
    nlp_embed_max_rows: int = 50_000    # above this, embedding models are left out by the rules
    nlp_setfit_max_rows: int = 20_000   # above this, the fine-tuned model is left out by the rules
    nlp_setfit_remote_max_rows: int = 100_000  # the same on a remote GPU (Phase 7R2)
    # Phase 7e: image datasets (a ZIP with one folder per class)
    image_zip_max_images: int = 20_000
    image_zip_max_upload_mb: int = 2_048      # an image ZIP may be bigger than a CSV (Phase 7e3)
    image_zip_max_unzipped_mb: int = 3_072
    image_zip_max_ratio: int = 100          # compressed -> unzipped, per file (zip bomb guard)
    image_max_pixels: int = 25_000_000      # Pillow decompression bomb guard
    image_predict_max_files: int = 10
    image_predict_max_mb: int = 10
    graph_max_edges: int = 2_000_000     # a larger edge list stops at the graph review with a clear message
    graph_gnn_max_edges: int = 500_000   # above this, GNNs are left out by the rules (user may still pick them)
    graph_link_top_nodes: int = 1_000    # new-link suggestions are written for this many most active nodes

    # Remote GPU (Phase 7R). Each user connects their own Kaggle account; the workspace admin
    # must allow it and the user consents per run. "fake" = an offline provider for tests.
    remote_gpu_provider: Literal["kaggle", "fake"] = "kaggle"
    remote_poll_seconds: float = 15.0
    remote_queue_minutes: int = 20        # extra wait on top of the training budget (Kaggle queue + start)
    remote_call_timeout_seconds: int = 300  # one Kaggle API call (upload / download may be slow)
    remote_max_output_mb: int = 512       # larger result files are refused
    kaggle_accelerator: str = "NvidiaTeslaT4"

    # Accounts and email (Phase 9). approval: new accounts wait until a platform admin approves them.
    signup_mode: Literal["open", "approval", "closed"] = "open"
    # Links in emails are built from this, never from the request's Host header
    public_base_url: str = "http://localhost:5173"
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_username: str | None = None
    smtp_password: SecretStr | None = None
    smtp_from: str | None = None
    smtp_tls: Literal["starttls", "ssl", "none"] = "starttls"
    smtp_timeout_seconds: int = 20
    password_reset_minutes: int = 30
    invite_days: int = 7

    # Usage limits per organization (Phase 9). 0 = no limit.
    org_storage_limit_gb: float = 5.0
    org_max_running_jobs: int = 1
    org_max_runs_per_day: int = 20
    api_key_per_minute: int = 60
    api_key_per_day: int = 10_000

    # Workers (Phase 9): bigger datasets are profiled by a worker instead of inside the request
    profile_inline_max_mb: float = 25.0
    # Uploads are scanned with Microsoft Defender. auto: scan when Defender is there, warn otherwise.
    malware_scan: Literal["off", "auto", "required"] = "auto"
    malware_scan_timeout_seconds: int = 300
    defender_path: Path | None = None  # None: found under ProgramData / Program Files

    # Where the nightly backup writes last_backup.json (System page). None: read from the install record.
    backup_dir: Path | None = None

    # Model monitoring (Phase 9): rows of prediction input kept per model when a workspace allows it
    prediction_sample_rows: int = 5_000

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
