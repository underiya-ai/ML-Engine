"""One error format everywhere: {"error": {"code", "message", "request_id"}}"""

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.logging import request_id_var


logger = logging.getLogger(__name__)


class AppError(Exception):

    def __init__(self, status_code: int, code: str, message: str, details=None):
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details


class NotFound(AppError):
    def __init__(self, resource: str = "Resource"):
        super().__init__(404, "not_found", f"{resource} not found")


class Forbidden(AppError):
    def __init__(self, message: str = "You do not have permission to do this", code: str = "forbidden"):
        super().__init__(403, code, message)


class Unauthorized(AppError):
    def __init__(self, message: str = "Not authenticated"):
        super().__init__(401, "unauthorized", message)


class Conflict(AppError):
    def __init__(self, message: str, code: str = "conflict"):
        super().__init__(409, code, message)


class BadRequest(AppError):
    def __init__(self, message: str, code: str = "bad_request", details=None):
        super().__init__(400, code, message, details)


class TooManyRequests(AppError):
    """429 with Retry-After: a usage limit (runs per day, API key calls per minute)."""

    def __init__(self, message: str, code: str = "rate_limited", retry_after: int = 60, details=None):
        super().__init__(429, code, message, details)
        self.retry_after = max(1, int(retry_after))


class QuotaExceeded(AppError):
    def __init__(self, message: str, code: str = "storage_quota", details=None):
        super().__init__(413, code, message, details)


def _body(code: str, message: str, details=None) -> dict:
    error = {"code": code, "message": message, "request_id": request_id_var.get()}
    if details is not None:
        error["details"] = details
    return {"error": error}


def register_error_handlers(app: FastAPI) -> None:

    @app.exception_handler(AppError)
    async def app_error(_: Request, exc: AppError):
        headers = {"WWW-Authenticate": "Bearer"} if exc.status_code == 401 else None
        if getattr(exc, "retry_after", None):
            headers = {"Retry-After": str(exc.retry_after)}
        return JSONResponse(_body(exc.code, exc.message, exc.details), status_code=exc.status_code, headers=headers)

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException):
        return JSONResponse(_body("http_error", str(exc.detail)), status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        details = [
            {"field": ".".join(str(p) for p in e["loc"][1:]), "message": e["msg"]} for e in exc.errors()
        ]
        return JSONResponse(_body("validation_error", "Invalid request", details), status_code=422)

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception):
        logger.exception("Unhandled error")
        return JSONResponse(_body("internal_error", "Something went wrong"), status_code=500)
