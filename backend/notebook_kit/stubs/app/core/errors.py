"""Stand-in for the server errors in a downloaded model: the same classes, without the web server."""


class AppError(Exception):
    def __init__(self, status_code: int, code: str, message: str, details=None):
        super().__init__(message)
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
    def __init__(self, message: str, code: str = "rate_limited", retry_after: int = 60, details=None):
        super().__init__(429, code, message, details)
        self.retry_after = max(1, int(retry_after))


class QuotaExceeded(AppError):
    def __init__(self, message: str, code: str = "storage_quota", details=None):
        super().__init__(413, code, message, details)
