"""Error envelope + global exception mapping (CONTRACTS §4 E).

Body: {"error": {"type": <type>, "request_id": <id>}} — NEVER an exception message (messages may name documents,
collections, filters or echo user input). Every 404 (missing doc, other tenant's doc, unknown route, disabled
demo login) produces the SAME body, so status codes and bodies are no existence oracle.
"""

from __future__ import annotations

import logging
import math
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from warden.core.errors import (
    AllModelsFailed,
    AuditError,
    AuthError,
    CacheError,
    EmptyCompletion,
    Forbidden,
    InvalidRequest,
    NotFound,
    ProviderBadRequest,
    ProviderUnavailable,
    QuotaExhausted,
    RateLimited,
    RegistryError,
    RequestTooLarge,
    RetrievalError,
    SecurityInvariantViolation,
    WardenError,
)
from warden.observability.context import current_request_id

log = logging.getLogger("warden.api")

MAX_RETRY_AFTER_S = 3600
_MAX_FIELD_ERRORS = 10
_MAX_LOC_PART = 64

_HTTP_TYPES = {
    400: "bad_request",
    404: "not_found",
    405: "method_not_allowed",
    413: "payload_too_large",
    415: "unsupported_media_type",
}

_UNAVAILABLE = (
    AuditError,
    RetrievalError,
    CacheError,
    AllModelsFailed,
    RateLimited,
    QuotaExhausted,
    ProviderUnavailable,
    RequestTooLarge,
    EmptyCompletion,
)


def request_id_of(request: Request | None) -> str | None:
    if request is not None:
        rid = request.scope.get("state", {}).get("request_id")
        if isinstance(rid, str):
            return rid
    return current_request_id()


def error_response(
    status: int,
    type_: str,
    request_id: str | None,
    *,
    headers: dict[str, str] | None = None,
    fields: list[dict[str, Any]] | None = None,
) -> JSONResponse:
    err: dict[str, Any] = {"type": type_, "request_id": request_id}
    if fields:
        err["fields"] = fields
    return JSONResponse({"error": err}, status_code=status, headers=headers)


def _retry_after_seconds(exc: BaseException) -> int | None:
    secs: float | None = None
    if isinstance(exc, AllModelsFailed | RateLimited):
        secs = exc.retry_after_s
    elif isinstance(exc, QuotaExhausted) and exc.resets_at is not None:
        at = exc.resets_at if exc.resets_at.tzinfo else exc.resets_at.replace(tzinfo=UTC)
        secs = (at - datetime.now(UTC)).total_seconds()
    if secs is None or not math.isfinite(secs) or secs <= 0:
        return None
    return min(MAX_RETRY_AFTER_S, max(1, math.ceil(secs)))


def classify(exc: BaseException) -> tuple[int, str, dict[str, str]]:
    """(status, error type, extra headers) for a service exception. Unknown → 500 internal."""
    if isinstance(exc, AuthError):
        return 401, "unauthorized", {"WWW-Authenticate": "Bearer"}
    if isinstance(exc, Forbidden):
        return 403, "forbidden", {}
    if isinstance(exc, NotFound):
        return 404, "not_found", {}
    if isinstance(exc, InvalidRequest):
        return 422, "invalid_request", {}
    if isinstance(exc, RegistryError):
        if "version_conflict" in str(exc):
            return 409, "conflict", {}
        return 503, "unavailable", {}
    if isinstance(exc, ProviderBadRequest) and exc.status_code in (401, 403):
        # The LLM provider rejected Warden's API key (missing, wrong or revoked): a server-side setup problem.
        return 503, "unavailable", {}
    if isinstance(exc, _UNAVAILABLE):
        ra = _retry_after_seconds(exc)
        return 503, "unavailable", ({"Retry-After": str(ra)} if ra is not None else {})
    return 500, "internal", {}


def _log_server_error(status: int, exc: BaseException, rid: str | None) -> None:
    if status < 500:
        return
    extra: dict[str, Any] = {"status": status, "error_class": type(exc).__name__}
    if isinstance(exc, SecurityInvariantViolation):
        extra["kind"] = exc.kind
    if status == 500:
        # exc_info → the formatter emits type + frames only (never the message).
        log.error("request failed", extra=extra, exc_info=(type(exc), exc, exc.__traceback__))
    else:
        log.warning("dependency unavailable", extra=extra)


async def _warden_error_handler(request: Request, exc: Exception) -> JSONResponse:
    status, type_, headers = classify(exc)
    rid = request_id_of(request)
    _log_server_error(status, exc, rid)
    return error_response(status, type_, rid, headers=headers or None)


def _field_errors(exc: RequestValidationError) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for e in exc.errors()[:_MAX_FIELD_ERRORS]:
        loc = [p if isinstance(p, int) else str(p)[:_MAX_LOC_PART] for p in e.get("loc", ())]
        out.append({"loc": loc, "type": str(e.get("type", "invalid"))[:_MAX_LOC_PART]})
    return out


async def _validation_handler(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    return error_response(422, "validation_error", request_id_of(request), fields=_field_errors(exc))


async def _http_handler(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    code = exc.status_code
    type_ = _HTTP_TYPES.get(code, "internal" if code >= 500 else f"http_{code}")
    headers = dict(exc.headers) if exc.headers and code != 404 else None  # 404s stay byte-identical
    return error_response(code, type_, request_id_of(request), headers=headers)


def install_error_handlers(app: FastAPI) -> None:
    # Handler lookup walks the MRO, so WardenError covers every project exception; `classify` picks the status.
    app.add_exception_handler(WardenError, _warden_error_handler)
    app.add_exception_handler(RequestValidationError, _validation_handler)
    app.add_exception_handler(StarletteHTTPException, _http_handler)
