"""Uniform error envelope matching the `Error` schema in docs/openapi.yaml."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from tiler.request_id import RequestId
from tiler.responses import OrjsonResponse

log = logging.getLogger("tiler.errors")


class ApiError(Exception):
    """Domain error carrying the wire status + machine-readable code."""

    # Wire status -> the default machine-readable `code` (used for framework errors).
    STATUS_CODES = {
        400: "BAD_REQUEST",
        401: "UNAUTHORIZED",
        403: "FORBIDDEN",
        404: "NOT_FOUND",
        405: "METHOD_NOT_ALLOWED",
        409: "CONFLICT",
        410: "GONE",
        413: "PAYLOAD_TOO_LARGE",
        415: "UNSUPPORTED_MEDIA",
        416: "RANGE_NOT_SATISFIABLE",
        422: "UNPROCESSABLE",
        500: "INTERNAL_ERROR",
        502: "UPSTREAM_FAILURE",
        503: "NOT_READY",
        504: "RENDER_TIMEOUT",
    }


    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:

        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details
        self.headers = headers


    def body(self) -> dict[str, Any]:
        """Render this error as the JSON body sent to the client."""
        error: dict[str, Any] = {"code": self.code, "message": self.message}

        if self.details:
            error["details"] = self.details

        return {"error": error}


def bad_request(msg: str, code: str = "BAD_REQUEST", **details: Any) -> ApiError:
    """Build a 400 error."""
    return ApiError(400, code, msg, details or None)


def unauthorized(msg: str, code: str = "UNAUTHORIZED", **details: Any) -> ApiError:
    """Build a 401 error with the Bearer challenge."""
    return ApiError(401, code, msg, details or None, headers={"WWW-Authenticate": "Bearer"})


def forbidden(msg: str, code: str = "FORBIDDEN", **details: Any) -> ApiError:
    """Build a 403 error."""
    return ApiError(403, code, msg, details or None)


def not_found(msg: str, code: str = "NOT_FOUND", **details: Any) -> ApiError:
    """Build a 404 error."""
    return ApiError(404, code, msg, details or None)


def conflict(msg: str, code: str = "CONFLICT", **details: Any) -> ApiError:
    """Build a 409 error."""
    return ApiError(409, code, msg, details or None)


def gone(msg: str, code: str = "GONE", **details: Any) -> ApiError:
    """Build a 410 error."""
    return ApiError(410, code, msg, details or None)


def too_large(msg: str, code: str = "PAYLOAD_TOO_LARGE", **details: Any) -> ApiError:
    """Build a 413 error."""
    return ApiError(413, code, msg, details or None)


def unsupported_media(msg: str, code: str = "UNSUPPORTED_MEDIA", **details: Any) -> ApiError:
    """Build a 415 error."""
    return ApiError(415, code, msg, details or None)


def unprocessable(msg: str, code: str = "UNPROCESSABLE", **details: Any) -> ApiError:
    """Build a 422 error."""
    return ApiError(422, code, msg, details or None)


def bad_gateway(msg: str, code: str = "UPSTREAM_FAILURE", **details: Any) -> ApiError:
    """Build a 502 error."""
    return ApiError(502, code, msg, details or None)


def not_ready(msg: str, code: str = "NOT_READY", retry_after: int = 30, **details: Any) -> ApiError:
    """Build a 503 error with a Retry-After hint."""
    return ApiError(503, code, msg, details or None, headers={"Retry-After": str(retry_after)})


def gateway_timeout(msg: str, code: str = "GATEWAY_TIMEOUT", **details: Any) -> ApiError:
    """Build a 504 error."""
    return ApiError(504, code, msg, details or None)



def install_error_handlers(app: Any) -> None:
    """Register exception handlers that shape all errors into the envelope."""

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> OrjsonResponse:
        """Serialise a domain ApiError."""
        return OrjsonResponse(status_code=exc.status_code, content=exc.body(), headers=exc.headers)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException) -> OrjsonResponse:
        """Wrap a raw Starlette HTTP exception in the error envelope."""
        code = ApiError.STATUS_CODES.get(exc.status_code, "ERROR")

        return OrjsonResponse(
            status_code=exc.status_code,
            content={"error": {"code": code, "message": str(exc.detail)}},
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> OrjsonResponse:
        """Reshape FastAPI's 422 validation error into the Error envelope."""
        return OrjsonResponse(
            status_code=422,
            content={
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Request validation failed.",
                    "details": {"errors": _jsonable(exc.errors())},
                }
            },
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> OrjsonResponse:
        """Turn any uncaught exception into a 500 instead of crashing the worker."""
        # Catch-all so no render failure can take down the worker. The traceback goes
        # to the log only: exception text can carry paths, URLs or document content.
        log.exception("unhandled error on %s %s", request.method, request.url.path, exc_info=exc)

        # Answered outside the middleware, so the id is put on by hand.
        request_id = RequestId.current()

        return OrjsonResponse(
            status_code=500,
            content={"error": {"code": "INTERNAL_ERROR", "message": "Internal error; see the tiler log."}},
            headers={RequestId.HEADER: request_id} if request_id else None,
        )


def _jsonable(value: Any) -> Any:
    """Recursively coerce a value into JSON-serialisable primitives."""
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return str(value)
