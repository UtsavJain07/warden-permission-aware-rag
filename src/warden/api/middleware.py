"""Pure-ASGI edge middleware (streaming-safe, outermost user middleware).

Per request:
- request id: server-generated uuid4 hex; an incoming `X-Request-ID` is accepted only if it matches
  `^[A-Za-z0-9-]{8,64}$`. Echoed in `X-Request-ID`, stored in scope state + the logging context.
- security headers on EVERY response (also 404/422/500 and static files): CSP, nosniff, no-referrer, frame
  denial, COOP/CORP, permissions policy; `Cache-Control: no-store` on /v1/*, /auth/*, /healthz, /metrics.
- Host allowlist (local profile on loopback): blocks DNS-rebinding pages from reaching demo login.
- request body cap (Content-Length) → 413.
- unhandled exceptions → the 500 `internal` envelope (with all headers); only the exception TYPE is logged.
- `record_http(route_template, status)` + one access-log line (route template, never the raw path / body).
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterable
from typing import Any

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from warden.api.errors import error_response
from warden.observability.context import new_request_id, request_context

log = logging.getLogger("warden.api")
access_log = logging.getLogger("warden.access")

REQUEST_ID_HEADER = "X-Request-ID"
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9-]{8,64}$")

CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; "
    "frame-ancestors 'none'; base-uri 'none'"
)
SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("Content-Security-Policy", CSP),
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
    ("X-Frame-Options", "DENY"),
    ("Cross-Origin-Opener-Policy", "same-origin"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
    ("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=(), usb=()"),
)
NO_STORE_PREFIXES = ("/v1/", "/auth/")
NO_STORE_PATHS = frozenset({"/healthz", "/metrics"})
DEFAULT_MAX_BODY_BYTES = 64 * 1024
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def valid_request_id(v: str | None) -> bool:
    return bool(v) and REQUEST_ID_RE.match(v or "") is not None


def _header(scope: Scope, name: bytes) -> str | None:
    for k, v in scope.get("headers", []):
        if k == name:
            return v.decode("latin-1")
    return None


def _host_only(host_header: str) -> str:
    h = host_header.strip().lower()
    if h.startswith("["):  # [::1]:8100
        end = h.find("]")
        return h[1:end] if end > 0 else h
    if h.count(":") == 1:
        return h.split(":", 1)[0]
    return h


def route_template(scope: Scope) -> str:
    route = scope.get("route")
    path = getattr(route, "path", None)
    if isinstance(path, str) and path:
        return path
    return "unmatched"


class EdgeMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        *,
        metrics: Any = None,
        allowed_hosts: Iterable[str] | None = None,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    ) -> None:
        self.app = app
        self.metrics = metrics
        self.allowed_hosts = frozenset(h.lower() for h in allowed_hosts) if allowed_hosts else None
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        t0 = time.perf_counter()
        incoming = _header(scope, b"x-request-id")
        rid = incoming.strip() if incoming and valid_request_id(incoming.strip()) else new_request_id()
        scope.setdefault("state", {})["request_id"] = rid
        path: str = scope.get("path", "")
        no_store = path.startswith(NO_STORE_PREFIXES) or path in NO_STORE_PATHS
        state = {"started": False, "status": 500}

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                state["started"] = True
                state["status"] = int(message.get("status", 500))
                headers = MutableHeaders(scope=message)
                headers[REQUEST_ID_HEADER] = rid
                for k, v in SECURITY_HEADERS:
                    headers[k] = v
                if no_store:
                    headers["Cache-Control"] = "no-store"
                    headers["Pragma"] = "no-cache"
            await send(message)

        with request_context(rid):
            try:
                rejected = await self._reject_early(scope, receive, send_wrapper, rid)
                if not rejected:
                    await self.app(scope, receive, send_wrapper)
            except Exception as exc:  # noqa: BLE001  (last line of defence: always the generic envelope)
                log.error(
                    "unhandled error",
                    extra={"error_class": type(exc).__name__, "route": route_template(scope)},
                    exc_info=(type(exc), exc, exc.__traceback__),
                )
                if not state["started"]:
                    resp = error_response(500, "internal", rid)
                    await resp(scope, receive, send_wrapper)
            finally:
                self._observe(scope, int(state["status"]), t0)

    async def _reject_early(self, scope: Scope, receive: Receive, send: Send, rid: str) -> bool:
        if self.allowed_hosts is not None:
            host = _host_only(_header(scope, b"host") or "")
            if host not in self.allowed_hosts:
                await error_response(400, "bad_request", rid)(scope, receive, send)
                return True
        cl = _header(scope, b"content-length")
        if cl is not None:
            try:
                too_big = int(cl) > self.max_body_bytes
            except ValueError:
                too_big = True
            if too_big:
                await error_response(413, "payload_too_large", rid)(scope, receive, send)
                return True
        return False

    def _observe(self, scope: Scope, status: int, t0: float) -> None:
        route = route_template(scope)
        if self.metrics is not None:
            try:
                self.metrics.record_http(route, status)
            except Exception:  # noqa: BLE001  (metrics must never break a response)
                log.debug("metrics.record_http failed", exc_info=True)
        access_log.info(
            "http request",
            extra={
                "method": scope.get("method", ""),
                "route": route,
                "status": status,
                "duration_ms": int((time.perf_counter() - t0) * 1000),
            },
        )


def loopback_host_allowlist(settings: Any) -> frozenset[str] | None:
    """Host allowlist for the local profile bound to loopback (DNS-rebinding defence); None = no check."""
    if getattr(settings, "profile", None) != "local":
        return None
    if settings.api.host not in LOOPBACK_HOSTS:
        return None
    return LOOPBACK_HOSTS
