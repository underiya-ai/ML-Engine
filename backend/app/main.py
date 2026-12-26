import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi.errors import RateLimitExceeded
from fastapi.responses import JSONResponse

from app.api.v1 import approvals, auth, connections, datasets, notifications, organizations, platform, runners, workflows, workspaces, models, api_keys
from app.core.config import get_settings
from app.core.errors import register_error_handlers
from app.core.logging import org_id_var, request_id_var, setup_logging, user_id_var
from app.core.rate_limit import limiter
from app.services.storage import check_path_budget
from app.workflows import runtime


API_PREFIX = "/api/v1"
logger = logging.getLogger("app.request")


@asynccontextmanager
async def lifespan(_: FastAPI):
    setup_logging()
    check_path_budget(get_settings().storage_root)
    yield
    runtime.shutdown()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version="0.2.0", lifespan=lifespan)

    app.state.limiter = limiter
    register_error_handlers(app)

    @app.exception_handler(RateLimitExceeded)
    async def rate_limited(_: Request, exc: RateLimitExceeded):
        return JSONResponse(
            {"error": {"code": "rate_limited", "message": f"Too many requests: {exc.detail}",
                       "request_id": request_id_var.get()}},
            status_code=429,
        )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        """Give every request a correlation id, in the logs and in a response header."""
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        request_id_var.set(request_id[:64])
        user_id_var.set(None)
        org_id_var.set(None)
        started = time.perf_counter()

        response = await call_next(request)

        response.headers["X-Request-ID"] = request_id_var.get()
        logger.info(
            "%s %s -> %s (%.0f ms)", request.method, request.url.path, response.status_code,
            (time.perf_counter() - started) * 1000,
        )
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "Retry-After"],
    )

    @app.get("/health", tags=["Health"])
    def health():
        from sqlalchemy import text
        from app.db.session import get_engine

        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return {"status": "ok"}

    for module in (auth, organizations, workspaces, datasets, workflows, approvals, notifications, models, api_keys,
                   connections, platform, runners):
        app.include_router(module.router, prefix=API_PREFIX)
    app.include_router(models.tracking_router, prefix=API_PREFIX)

    return app


app = create_app()
