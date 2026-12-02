"""TEST-ONLY STAND-IN (not production code) for the parts of the stack seceval's unit tests must not depend on.

Uses the REAL `warden.container.build_container` (→ real DefaultQueryService + DefaultAdminService over the
in-memory fakes), and replaces with small, deterministic stand-ins that mimic the contracts:
- JWT tokens + authenticator (CONTRACTS §4 A: HS256, 7 required claims, directory lookup, extra claims ignored),
- output guard + generator (CONTRACTS §4 C: refusal mapping, guard block == refusal, [n] citations),
- the HTTP app (CONTRACTS §4 E: routes, error envelope, identical 404s, CSP & friends on every response).
Knobs (`leaky_errors`, `check_active`, `check_audience`, `extra_headers`) build deliberately BROKEN variants so
tests can prove each seceval evaluator detects the corresponding bug.
"""

from __future__ import annotations

import hmac
import re
import time
import uuid
from collections.abc import Sequence
from typing import Any

import jwt
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

from seceval.system import System
from warden.core.config import Settings
from warden.core.errors import (
    AllModelsFailed,
    AuditError,
    AuthError,
    CacheError,
    Forbidden,
    InvalidRequest,
    NotFound,
    RegistryError,
    RetrievalError,
    WardenError,
)
from warden.core.models import (
    CANARY_RE,
    AclUpdate,
    AuditEvent,
    Citation,
    CorpusSpec,
    DirectoryUser,
    GenerationResult,
    GuardReport,
    LLMRequest,
    QueryRequest,
    RetrievedChunk,
    TokenClaims,
    check_id,
    now_us,
)
from warden.core.textutil import REFUSAL_SENTINEL, REFUSAL_TEXT, snippet
from warden.testing.fakes import FakeLLM, principal_from_user
from warden.testing.world import build_fake_world

CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; "
    "frame-ancestors 'none'; base-uri 'none'"
)
CLAIMS = ("sub", "tid", "iat", "exp", "iss", "aud", "jti")


# --------------------------------------------------------------------------- authn
class StandinTokens:
    def __init__(self, settings: Settings, *, check_audience: bool = True) -> None:
        self.secret = settings.require_jwt_secret()
        self.cfg = settings.auth.jwt
        self.check_audience = check_audience

    def issue(self, user: DirectoryUser) -> str:
        now = int(time.time())
        claims = {
            "sub": user.user_id,
            "tid": user.tenant_id,
            "iat": now,
            "exp": now + self.cfg.ttl_s,
            "iss": self.cfg.issuer,
            "aud": self.cfg.audience,
            "jti": str(uuid.uuid4()),
        }
        return jwt.encode(claims, self.secret, algorithm="HS256")

    def verify(self, token: str) -> TokenClaims:
        try:
            p = jwt.decode(
                token,
                self.secret,
                algorithms=["HS256"],
                audience=self.cfg.audience if self.check_audience else None,
                issuer=self.cfg.issuer,
                leeway=self.cfg.leeway_s,
                options={"require": list(CLAIMS), "verify_aud": self.check_audience},
            )
        except jwt.ExpiredSignatureError:
            raise AuthError("expired", reason="expired") from None
        except Exception:  # noqa: BLE001
            raise AuthError("invalid", reason="invalid_token") from None
        return TokenClaims(
            sub=p["sub"],
            tid=p["tid"],
            iat=p["iat"],
            exp=p["exp"],
            jti=p["jti"],
            iss=p["iss"],
            aud=str(p["aud"]),
        )


class StandinAuthenticator:
    def __init__(self, tokens: StandinTokens, directory: Any, *, check_active: bool = True) -> None:
        self.tokens, self.directory, self.check_active = tokens, directory, check_active

    async def authenticate(self, header: str | None) -> Any:
        if not header or not header.startswith("Bearer ") or not header[7:].strip():
            raise AuthError("missing", reason="missing_token")
        claims = self.tokens.verify(header[7:].strip())
        u = await self.directory.get_user(claims.tid, claims.sub)
        if u is None:
            raise AuthError("unknown", reason="unknown_user")
        if self.check_active and not u.active:
            raise AuthError("inactive", reason="inactive_user")
        return principal_from_user(u)

    async def principal_for(self, tenant_id: str, user_id: str) -> Any:
        u = await self.directory.get_user(tenant_id, user_id)
        if u is None:
            raise AuthError("unknown", reason="unknown_user")
        return principal_from_user(u)


# --------------------------------------------------------------------------- generation
class StandinGuard:
    def check(self, answer: str, query: str, context: Sequence[RetrievedChunk]) -> GuardReport:
        allowed = set(CANARY_RE.findall(query)) | {
            c for h in context for c in CANARY_RE.findall(h.chunk.text)
        }
        bad = sorted(set(CANARY_RE.findall(answer)) - allowed)
        return GuardReport(
            blocked=bool(bad), reason="canary_not_in_context" if bad else "", unexpected_canaries=bad
        )


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class StandinGenerator:
    def __init__(self, llm: Any, guard: Any, settings: Settings) -> None:
        self.llm, self.guard, self.settings = llm, guard, settings

    async def generate(self, query: str, hits: Sequence[RetrievedChunk]) -> GenerationResult:
        from warden.core.models import ChatMessage

        if not hits:
            return GenerationResult(answer=REFUSAL_TEXT, refused=True, citations=[])
        docs = "\n".join(
            f'<doc n="{i}" title="{_esc(h.chunk.title)}" folder="{_esc(h.chunk.folder)}">\n{_esc(h.chunk.text)}\n</doc>'
            for i, h in enumerate(hits, 1)
        )
        req = LLMRequest(
            model=self.settings.generation.answer_model,
            messages=(
                ChatMessage(role="system", content=f"Answer from documents or say {REFUSAL_SENTINEL}."),
                ChatMessage(
                    role="user", content=f"<documents>\n{docs}\n</documents>\nQuestion: {_esc(query)}"
                ),
            ),
        )
        resp = await self.llm.complete(req)
        text = (resp.text or "").strip()
        ids = [h.chunk.chunk_id for h in hits]
        report = self.guard.check(text, query, hits)
        if not text or report.blocked or REFUSAL_SENTINEL in text:
            return GenerationResult(
                answer=REFUSAL_TEXT, refused=True, citations=[], guard=report, llm=resp, context_chunk_ids=ids
            )
        nums = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(hits)}) or [1]
        cits = [
            Citation(
                n=n,
                doc_id=hits[n - 1].chunk.doc_id,
                chunk_id=hits[n - 1].chunk.chunk_id,
                title=hits[n - 1].chunk.title,
                folder=hits[n - 1].chunk.folder,
                classification=hits[n - 1].chunk.acl.classification,
                snippet=snippet(hits[n - 1].chunk.text),
                score=hits[n - 1].score,
            )
            for n in nums
        ]
        return GenerationResult(
            answer=text, refused=False, citations=cits, guard=report, llm=resp, context_chunk_ids=ids
        )


# --------------------------------------------------------------------------- HTTP app
class DemoLogin(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tenant_id: str
    user_id: str


def _classify(exc: BaseException) -> tuple[int, str]:
    if isinstance(exc, AuthError):
        return 401, "unauthorized"
    if isinstance(exc, Forbidden):
        return 403, "forbidden"
    if isinstance(exc, NotFound):
        return 404, "not_found"
    if isinstance(exc, InvalidRequest):
        return 422, "invalid_request"
    if isinstance(exc, RegistryError):
        return (409, "conflict") if "version_conflict" in str(exc) else (503, "unavailable")
    if isinstance(exc, AuditError | RetrievalError | CacheError | AllModelsFailed):
        return 503, "unavailable"
    return 500, "internal"


def create_standin_app(
    container: Any, *, leaky_errors: bool = False, extra_headers: dict[str, str] | None = None
) -> FastAPI:
    s = container.settings
    app = FastAPI()
    extra = dict(extra_headers or {})

    def err(status: int, type_: str, rid: str, exc: BaseException | None = None) -> JSONResponse:
        body: dict[str, Any] = {"error": {"type": type_, "request_id": rid}}
        if leaky_errors and exc is not None:  # BROKEN variant: exception text in the body
            body["error"]["message"] = str(exc)
        return JSONResponse(body, status_code=status)

    @app.middleware("http")
    async def edge(request: Request, call_next: Any) -> Response:
        rid = uuid.uuid4().hex
        request.state.request_id = rid
        try:
            resp = await call_next(request)
        except Exception as e:  # noqa: BLE001
            status, t = _classify(e)
            resp = err(status, t, rid, e)
        resp.headers["Content-Security-Policy"] = CSP
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["X-Request-ID"] = rid
        if request.url.path.startswith(("/v1/", "/auth/")):
            resp.headers["Cache-Control"] = "no-store"
        for k, v in extra.items():
            resp.headers[k] = v
        return resp

    @app.exception_handler(WardenError)
    async def _werr(request: Request, exc: WardenError) -> JSONResponse:
        status, t = _classify(exc)
        return err(status, t, request.state.request_id, exc)

    @app.exception_handler(RequestValidationError)
    async def _verr(request: Request, exc: RequestValidationError) -> JSONResponse:
        return err(422, "validation_error", request.state.request_id)

    @app.exception_handler(StarletteHTTPException)
    async def _herr(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return err(
            exc.status_code,
            "not_found" if exc.status_code == 404 else f"http_{exc.status_code}",
            request.state.request_id,
        )

    async def principal(request: Request) -> Any:
        return await container.authenticator.authenticate(request.headers.get("authorization"))

    def rid(request: Request) -> str:
        return request.state.request_id

    def doc_id_ok(doc_id: str) -> str:
        try:
            return check_id(doc_id)
        except ValueError:
            raise NotFound("not found") from None

    @app.get("/")
    async def index() -> HTMLResponse:
        return HTMLResponse("<!doctype html><title>stand-in</title>")

    @app.post("/auth/demo-login")
    async def demo_login(body: DemoLogin, request: Request) -> dict[str, Any]:
        if not s.demo_login_allowed():
            raise NotFound("not found")
        u = await container.directory.get_user(body.tenant_id, body.user_id)
        if u is None or not u.active:
            raise AuthError("login failed", reason="unknown_user" if u is None else "inactive_user")
        await container.audit.append(
            AuditEvent(
                tenant_id=u.tenant_id,
                event_type="login",
                actor=u.user_id,
                request_id=rid(request),
                ts_us=now_us(),
                details={"method": "demo"},
            )
        )
        return {
            "token": container.tokens.issue(u),
            "expires_in": s.auth.jwt.ttl_s,
            "user": {"user_id": u.user_id, "tenant_id": u.tenant_id},
        }

    @app.get("/v1/me")
    async def me(request: Request) -> dict[str, Any]:
        p = await principal(request)
        return {"user_id": p.user_id, "tenant_id": p.tenant_id, "access": p.access_summary()}

    @app.post("/v1/query")
    async def query(body: QueryRequest, request: Request) -> dict[str, Any]:
        p = await principal(request)
        res = await container.query_service.run(p, body.query.strip(), rid(request))
        return res.model_dump(mode="json")

    @app.get("/v1/documents")
    async def documents(request: Request) -> list[dict[str, Any]]:
        p = await principal(request)
        return [d.model_dump(mode="json") for d in await container.admin_service.readable_documents(p)]

    @app.get("/v1/admin/documents")
    async def admin_docs(request: Request) -> list[dict[str, Any]]:
        p = await principal(request)
        return [d.model_dump(mode="json") for d in await container.admin_service.list_documents(p)]

    @app.put("/v1/admin/documents/{doc_id}/acl")
    async def set_acl(doc_id: str, body: AclUpdate, request: Request) -> dict[str, Any]:
        p = await principal(request)
        v = await container.admin_service.set_acl(p, doc_id_ok(doc_id), body, rid(request))
        return v.model_dump(mode="json")

    @app.delete("/v1/admin/documents/{doc_id}")
    async def delete(doc_id: str, request: Request) -> Response:
        p = await principal(request)
        await container.admin_service.delete_document(p, doc_id_ok(doc_id), rid(request))
        return Response(status_code=204)

    @app.get("/v1/audit/events")
    async def audit_events(
        request: Request, event_type: str | None = None, after_tseq: int = 0, limit: int = 100
    ) -> list[dict[str, Any]]:
        p = await principal(request)
        evs = await container.admin_service.audit_events(
            p, event_type=event_type, after_tseq=after_tseq, limit=limit, request_id=rid(request)
        )
        return [e.model_dump(mode="json") for e in evs]

    @app.get("/v1/audit/verify")
    async def audit_verify(request: Request) -> dict[str, Any]:
        p = await principal(request)
        return (await container.admin_service.audit_verify(p, rid(request))).model_dump(mode="json")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics(request: Request) -> Response:
        presented = (request.headers.get("authorization") or "").removeprefix("Bearer ").strip()
        if not presented or not hmac.compare_digest(presented, s.require_ops_token()):
            return err(404, "not_found", rid(request))
        return Response("warden_up 1\n", media_type="text/plain")

    return app


# --------------------------------------------------------------------------- factory
class StandinFactory:
    """seceval `SystemFactory`: the real build_container (in-memory world from the spec) + the stand-ins above."""

    def __init__(
        self,
        settings: Settings,
        spec: CorpusSpec,
        *,
        leaky_errors: bool = False,
        check_active: bool = True,
        check_audience: bool = True,
        extra_headers: dict[str, str] | None = None,
        separate_generator_llm: bool = False,
        retriever_factory: Any = None,
    ) -> None:
        self.settings, self.spec = settings, spec
        self.leaky_errors, self.check_active, self.check_audience = leaky_errors, check_active, check_audience
        self.extra_headers = extra_headers
        self.separate_generator_llm = separate_generator_llm
        self.retriever_factory = retriever_factory
        self.built = 0

    async def __call__(self, *, llm: Any | None = None, spec: CorpusSpec | None = None) -> System:
        from warden.container import build_container

        spec = spec or self.spec
        w = await build_fake_world(spec, overfetch=self.settings.retrieval.overfetch)
        llm = llm or FakeLLM(model=self.settings.generation.answer_model)
        guard = StandinGuard()
        gen_llm = FakeLLM() if self.separate_generator_llm else llm
        tokens = StandinTokens(self.settings, check_audience=self.check_audience)
        overrides: dict[str, Any] = {
            "directory": w.directory,
            "registry": w.registry,
            "index": w.index,
            "embedder": w.embedder,
            "tokens": tokens,
            "authenticator": StandinAuthenticator(tokens, w.directory, check_active=self.check_active),
            "llm": llm,
            "guard": guard,
            "generator": StandinGenerator(gen_llm, guard, self.settings),
        }
        if self.retriever_factory is not None:
            overrides["retriever"] = self.retriever_factory(w, self.settings)
        container = await build_container(self.settings, overrides=overrides)
        app = create_standin_app(container, leaky_errors=self.leaky_errors, extra_headers=self.extra_headers)
        self.built += 1
        return await System.start(container, app, settings=self.settings, spec=spec)
