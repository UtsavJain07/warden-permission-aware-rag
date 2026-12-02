"""FastAPI app (CONTRACTS §4 E). Every component comes from the injected container; nothing is built here.

Container fields used: settings, directory, tokens, authenticator, audit, metrics, query_service, admin_service
(CONTRACTS §5). Identity ALWAYS comes from `authenticator.authenticate(<Authorization header>)`; request bodies
are `extra="forbid"` models, so a smuggled tenant_id / roles / user_id is a visible 422.
"""

# NOTE: no `from __future__ import annotations` here: FastAPI must resolve the route-local `CurrentPrincipal`
# dependency alias at definition time.
import hmac
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, get_args

from fastapi import Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from warden.api.errors import error_response, install_error_handlers, request_id_of
from warden.api.middleware import EdgeMiddleware, loopback_host_allowlist
from warden.api.schemas import (
    Capabilities,
    DemoLoginRequest,
    DemoLoginResponse,
    DemoTenantView,
    DemoUsersResponse,
    DemoUserView,
    ErrorResponse,
    HealthResponse,
    LoginUser,
    MeResponse,
)
from warden.core.errors import AuditError, AuthError, ConfigError, NotFound, SecurityInvariantViolation
from warden.core.models import (
    PLATFORM_TENANT,
    AclUpdate,
    AdminDocumentView,
    AuditEvent,
    AuditEventType,
    ChainVerification,
    DocumentView,
    Principal,
    QueryRequest,
    QueryResult,
    StoredAuditEvent,
    check_id,
    now_us,
)
from warden.observability.context import mark_sensitive

log = logging.getLogger("warden.api")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
AUDIT_EVENT_TYPES = frozenset(get_args(AuditEventType))
MAX_AUDIT_PAGE = 500
# Not audited as auth_failed: a request without any credentials is not an authentication attempt.
_UNAUDITED_AUTH_REASONS = frozenset({"missing_token"})

_ERR = {
    401: {"model": ErrorResponse},
    403: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    503: {"model": ErrorResponse},
}


def resolve_web_dir(p: Path) -> Path:
    return p if p.is_absolute() else PROJECT_ROOT / p


def _ops_token_ok(settings: Any, authorization: str | None) -> bool:
    """Constant-time check of `Authorization: Bearer <WD_OPS_TOKEN>`. No configured token → always False."""
    try:
        expected = settings.require_ops_token()
    except ConfigError:
        return False
    if not authorization:
        return False
    scheme, _, presented = authorization.partition(" ")
    if scheme.lower() != "bearer" or not presented:
        return False
    return hmac.compare_digest(presented.strip().encode("utf-8"), expected.encode("utf-8"))


def _safe_checks(checks: Any) -> dict[str, Any]:
    if not isinstance(checks, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in list(checks.items())[:32]:
        out[str(k)[:64]] = v if isinstance(v, bool | int | str) or v is None else bool(v)
    return out


def create_app(container: Any, *, close_container_on_shutdown: bool = False) -> FastAPI:
    """Build the HTTP app around an already-built container (see `warden.container.build_container`)."""
    settings = container.settings
    metrics = container.metrics
    web_dir = resolve_web_dir(Path(settings.api.web_dir))
    max_query_chars = int(settings.api.max_query_chars)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if close_container_on_shutdown and hasattr(container, "aclose"):
                await container.aclose()

    app = FastAPI(
        title="Warden",
        description="Permission-aware multi-tenant RAG",
        version="0.1.0",
        docs_url=None,  # Swagger/ReDoc load CDN assets that our CSP ('self' only) blocks
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.container = container
    install_error_handlers(app)
    app.add_middleware(EdgeMiddleware, metrics=metrics, allowed_hosts=loopback_host_allowlist(settings))

    # ------------------------------------------------------------------ helpers
    async def audit_append(event: AuditEvent, *, fail_closed: bool) -> None:
        try:
            await container.audit.append(event)
        except AuditError:
            metrics.record_audit_failure()
            if fail_closed:
                raise
            log.warning("audit append failed (best effort)", extra={"event_type": event.event_type})

    async def current_principal(request: Request) -> Principal:
        t = time.perf_counter()
        try:
            return await container.authenticator.authenticate(request.headers.get("authorization"))
        except AuthError as e:
            if e.reason not in _UNAUDITED_AUTH_REASONS:
                # The token is unverified here, so its tenant claim can't be trusted → platform chain.
                await audit_append(
                    AuditEvent(
                        tenant_id=PLATFORM_TENANT,
                        event_type="auth_failed",
                        actor="anonymous",
                        request_id=request_id_of(request) or "",
                        ts_us=now_us(),
                        details={"reason": e.reason},
                    ),
                    fail_closed=False,
                )
            raise
        finally:
            metrics.observe_stage("auth", time.perf_counter() - t)

    CurrentPrincipal = Annotated[Principal, Depends(current_principal)]

    def path_doc_id(doc_id: str) -> str:
        # Malformed ids cannot exist → the same 404 as any other unknown document.
        try:
            return check_id(doc_id)
        except ValueError:
            raise NotFound("not found") from None

    def require_demo_login() -> None:
        if not settings.demo_login_allowed():
            raise NotFound("not found")

    # ------------------------------------------------------------------ demo auth (local/test only)
    # Routes exist ONLY when demo login is allowed (else every method → the standard 404, and no body is parsed).
    if settings.demo_login_allowed():

        @app.get("/auth/demo-users", response_model=DemoUsersResponse, responses=_ERR)
        async def demo_users() -> DemoUsersResponse:
            require_demo_login()
            tenants = []
            for t in await container.directory.list_tenants():
                users = await container.directory.list_users(t.tenant_id)
                tenants.append(
                    DemoTenantView(
                        tenant_id=t.tenant_id,
                        name=t.name,
                        tenancy=t.tenancy,
                        industry=t.industry,
                        users=[
                            DemoUserView(
                                user_id=u.user_id, display_name=u.display_name, title=u.title, active=u.active
                            )
                            for u in users
                            if u.tenant_id == t.tenant_id
                        ],
                    )
                )
            return DemoUsersResponse(tenants=tenants)

        @app.post("/auth/demo-login", response_model=DemoLoginResponse, responses=_ERR)
        async def demo_login(body: DemoLoginRequest, request: Request) -> DemoLoginResponse:
            require_demo_login()
            rid = request_id_of(request) or ""
            user = await container.directory.get_user(body.tenant_id, body.user_id)
            reason: str | None = None
            if user is None or user.tenant_id != body.tenant_id:
                reason = "unknown_user"
            elif not user.active:
                reason = "inactive_user"
            if reason is not None:
                metrics.record_auth_failure(reason)
                tenant = await container.directory.get_tenant(body.tenant_id)
                await audit_append(
                    AuditEvent(
                        tenant_id=tenant.tenant_id if tenant is not None else PLATFORM_TENANT,
                        event_type="login_failed",
                        actor=user.user_id if user is not None else "anonymous",
                        request_id=rid,
                        ts_us=now_us(),
                        details={"reason": reason, "method": "demo"},
                    ),
                    fail_closed=True,
                )
                raise AuthError("login failed", reason=reason)
            assert user is not None
            token = container.tokens.issue(user)
            # Fail closed: no audit record → no token.
            await audit_append(
                AuditEvent(
                    tenant_id=user.tenant_id,
                    event_type="login",
                    actor=user.user_id,
                    request_id=rid,
                    ts_us=now_us(),
                    details={"method": "demo"},
                ),
                fail_closed=True,
            )
            return DemoLoginResponse(
                token=token,
                expires_in=int(settings.auth.jwt.ttl_s),
                user=LoginUser(
                    user_id=user.user_id,
                    tenant_id=user.tenant_id,
                    display_name=user.display_name,
                    title=user.title,
                ),
            )

    # ------------------------------------------------------------------ user API
    @app.get("/v1/me", response_model=MeResponse, responses=_ERR)
    async def me(principal: CurrentPrincipal) -> MeResponse:
        tenant = await container.directory.get_tenant(principal.tenant_id)
        return MeResponse(
            user_id=principal.user_id,
            tenant_id=principal.tenant_id,
            display_name=principal.display_name,
            tenant_name=tenant.name if tenant is not None else principal.tenant_id,
            tenancy=tenant.tenancy if tenant is not None else "pooled",
            access=principal.access_summary(),
            capabilities=Capabilities(admin=principal.is_admin, audit=principal.can_read_audit),
        )

    @app.post("/v1/query", response_model=QueryResult, responses=_ERR)
    async def query(body: QueryRequest, principal: CurrentPrincipal, request: Request) -> QueryResult:
        mark_sensitive(body.query)  # scrubbed from every log line for the rest of this request
        q = body.query.strip()
        if not q:
            raise RequestValidationError([{"type": "string_too_short", "loc": ("body", "query")}])
        if len(q) > max_query_chars:
            raise RequestValidationError([{"type": "string_too_long", "loc": ("body", "query")}])
        rid = request_id_of(request) or ""
        result: QueryResult = await container.query_service.run(principal, q, rid)
        # Defense in depth: a result built for someone else must never be returned.
        if result.trace.tenant_id != principal.tenant_id or result.trace.user_id != principal.user_id:
            metrics.record_security_alert("tenant_mismatch")
            raise SecurityInvariantViolation("trace identity mismatch", kind="tenant_mismatch")
        return result

    @app.get("/v1/documents", response_model=list[DocumentView], responses=_ERR)
    async def my_documents(principal: CurrentPrincipal) -> list[DocumentView]:
        return await container.admin_service.readable_documents(principal)

    # ------------------------------------------------------------------ admin API (own tenant only)
    @app.get("/v1/admin/documents", response_model=list[AdminDocumentView], responses=_ERR)
    async def admin_documents(principal: CurrentPrincipal) -> list[AdminDocumentView]:
        return await container.admin_service.list_documents(principal)

    @app.put("/v1/admin/documents/{doc_id}/acl", response_model=AdminDocumentView, responses=_ERR)
    async def admin_set_acl(
        doc_id: str, body: AclUpdate, principal: CurrentPrincipal, request: Request
    ) -> AdminDocumentView:
        return await container.admin_service.set_acl(
            principal, path_doc_id(doc_id), body, request_id_of(request) or ""
        )

    @app.delete("/v1/admin/documents/{doc_id}", status_code=204, responses=_ERR)
    async def admin_delete(doc_id: str, principal: CurrentPrincipal, request: Request) -> Response:
        await container.admin_service.delete_document(
            principal, path_doc_id(doc_id), request_id_of(request) or ""
        )
        return Response(status_code=204)

    @app.get("/v1/audit/events", response_model=list[StoredAuditEvent], responses=_ERR)
    async def audit_events(
        principal: CurrentPrincipal,
        request: Request,
        event_type: Annotated[str | None, Query(max_length=32)] = None,
        after_tseq: Annotated[int, Query(ge=0, le=10**12)] = 0,
        limit: Annotated[int, Query(ge=1, le=MAX_AUDIT_PAGE)] = 100,
    ) -> list[StoredAuditEvent]:
        et = event_type or None
        if et is not None and et not in AUDIT_EVENT_TYPES:
            raise RequestValidationError([{"type": "enum", "loc": ("query", "event_type")}])
        return await container.admin_service.audit_events(
            principal,
            event_type=et,
            after_tseq=after_tseq,
            limit=limit,
            request_id=request_id_of(request) or "",
        )

    @app.get("/v1/audit/verify", response_model=ChainVerification, responses=_ERR)
    async def audit_verify(principal: CurrentPrincipal, request: Request) -> ChainVerification:
        return await container.admin_service.audit_verify(principal, request_id_of(request) or "")

    # ------------------------------------------------------------------ ops
    @app.get("/healthz", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
    async def healthz(request: Request) -> JSONResponse:
        try:
            h = await container.query_service.health()
        except Exception:  # noqa: BLE001
            log.warning("health check raised", exc_info=True)
            h = {"status": "degraded", "checks": {"query_service": False}}
        if not isinstance(h, dict):
            h = {"status": "degraded"}
        checks = (
            h.get("checks")
            if isinstance(h.get("checks"), dict)
            else {k: v for k, v in h.items() if k != "status"}
        )
        status = h.get("status")
        if status not in ("ok", "degraded"):
            status = "ok" if all(v is not False for v in checks.values()) else "degraded"
        body: dict[str, Any] = {"status": status}
        if _ops_token_ok(settings, request.headers.get("authorization")):
            body["checks"] = _safe_checks(checks)
        return JSONResponse(body, status_code=200 if status == "ok" else 503)

    @app.get("/metrics", include_in_schema=False)
    async def metrics_endpoint(request: Request) -> Response:
        if not settings.observability.metrics_enabled or not _ops_token_ok(
            settings, request.headers.get("authorization")
        ):
            return error_response(404, "not_found", request_id_of(request))
        payload, ctype = metrics.render()
        return Response(content=payload, headers={"Content-Type": ctype})

    # ------------------------------------------------------------------ web UI
    @app.get("/", include_in_schema=False)
    async def index() -> Response:
        page = web_dir / "index.html"
        if not page.is_file():
            raise NotFound("not found")
        return FileResponse(page, media_type="text/html; charset=utf-8")

    if web_dir.is_dir():
        app.mount("/static", StaticFiles(directory=web_dir), name="static")
    else:
        log.warning("web dir not found; UI disabled", extra={"web_dir": str(web_dir)})

    return app
