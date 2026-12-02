"""API test fixtures: a lightweight stand-in container (CONTRACTS §5 field names) built from warden.testing fakes
plus small fake QueryService / AdminService implementations that follow the protocol docstrings."""

from __future__ import annotations

import types
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from warden.api.app import create_app
from warden.core import policy as core_policy
from warden.core.clock import SystemClock
from warden.core.config import Settings
from warden.core.errors import Forbidden, InvalidRequest, NotFound
from warden.core.models import (
    Acl,
    AclUpdate,
    AdminDocumentView,
    ChainVerification,
    ContextDoc,
    DocumentRecord,
    DocumentView,
    Principal,
    QueryResult,
    QueryTrace,
    StoredAuditEvent,
)
from warden.testing.fakes import FakeGenerator, FakeTokenService, InMemoryAuditLog, NoopMetrics
from warden.testing.world import FakeWorld

BASE_URL = "http://testserver"


class FakeQueryService:
    """Retrieval through the fake secure retriever + FakeGenerator; records calls; can be told to raise."""

    def __init__(self, world: FakeWorld) -> None:
        self.world = world
        self.generator = FakeGenerator()
        self.calls: list[tuple[str, str, str]] = []
        self.raise_exc: BaseException | None = None
        self.health_result: dict[str, Any] | BaseException = {
            "status": "ok",
            "checks": {"audit": True, "cache": True, "index": True},
        }
        self.hook: Callable[[Principal, str, str], None] | None = None
        self.override_trace_user: str | None = None

    async def run(self, principal: Principal, query: str, request_id: str) -> QueryResult:
        self.calls.append((principal.user_id, query, request_id))
        if self.hook is not None:
            self.hook(principal, query, request_id)
        if self.raise_exc is not None:
            raise self.raise_exc
        r = await self.world.retriever.retrieve(principal, query, 3)
        gen = await self.generator.generate(query, r.hits)
        docs = []
        seen: set[str] = set()
        for hit in r.hits:
            if hit.chunk.doc_id in seen:
                continue
            seen.add(hit.chunk.doc_id)
            docs.append(
                ContextDoc(
                    doc_id=hit.chunk.doc_id,
                    title=hit.chunk.title,
                    classification=hit.chunk.acl.classification,
                    score=round(hit.score, 4),
                    access_reason=core_policy.evaluate(principal, hit.chunk.acl).label(),
                )
            )
        trace = QueryTrace(
            request_id=request_id,
            tenant_id=principal.tenant_id,
            user_id=self.override_trace_user or principal.user_id,
            tenancy=r.tenancy,
            policy_version=r.policy_version,
            access=principal.access_summary(),
            context_docs=docs,
            model="fake-llm",
            tokens={"prompt": 10, "reasoning": 0, "output": 5},
            latency_ms={"retrieve": 1, "generate": 1, "total": 3},
        )
        return QueryResult(
            request_id=request_id,
            answer=gen.answer,
            refused=gen.refused,
            citations=gen.citations,
            trace=trace,
        )

    async def health(self) -> dict[str, Any]:
        if isinstance(self.health_result, BaseException):
            raise self.health_result
        return self.health_result


def _admin_view(rec: DocumentRecord) -> AdminDocumentView:
    return AdminDocumentView(
        doc_id=rec.doc_id,
        title=rec.title,
        folder=rec.folder,
        owner=rec.owner,
        kind=rec.kind,
        acl=rec.acl,
        acl_version=rec.acl_version,
        deleted=rec.deleted,
    )


class FakeAdminService:
    """Follows the AdminService protocol semantics (403 / 404 / 409 / 422) over the fake world's registry."""

    def __init__(self, world: FakeWorld, audit: InMemoryAuditLog) -> None:
        self.world = world
        self.audit = audit
        self.calls: list[tuple[str, Any]] = []
        self.raise_exc: BaseException | None = None

    def _maybe_raise(self) -> None:
        if self.raise_exc is not None:
            raise self.raise_exc

    async def _own(self, actor: Principal, doc_id: str) -> DocumentRecord:
        rec = await self.world.registry.get(actor.tenant_id, doc_id)
        if rec is None or rec.deleted or rec.tenant_id != actor.tenant_id:
            raise NotFound("not found")
        return rec

    async def readable_documents(self, principal: Principal) -> list[DocumentView]:
        self._maybe_raise()
        out = []
        for rec in await self.world.registry.list_docs(principal.tenant_id):
            dec = core_policy.evaluate(principal, rec.acl)
            if dec.allowed:
                out.append(
                    DocumentView(
                        doc_id=rec.doc_id,
                        title=rec.title,
                        folder=rec.folder,
                        classification=rec.acl.classification,
                        access_reason=dec.label(),
                    )
                )
        return out

    async def list_documents(self, actor: Principal) -> list[AdminDocumentView]:
        self._maybe_raise()
        if not actor.is_admin:
            raise Forbidden("admin role required")
        return [
            _admin_view(r) for r in await self.world.registry.list_docs(actor.tenant_id, include_deleted=True)
        ]

    async def set_acl(
        self, actor: Principal, doc_id: str, update: AclUpdate, request_id: str
    ) -> AdminDocumentView:
        self.calls.append(("set_acl", (actor.user_id, doc_id, request_id)))
        self._maybe_raise()
        if not actor.is_admin:
            raise Forbidden("admin role required")
        await self._own(actor, doc_id)
        for u in [*update.allow_users, *update.deny_users]:
            if await self.world.directory.get_user(actor.tenant_id, u) is None:
                raise InvalidRequest("unknown user in acl")
        acl = Acl(
            tenant_id=actor.tenant_id,
            classification=update.classification,
            allow_groups=frozenset(update.allow_groups),
            allow_roles=frozenset(update.allow_roles),
            allow_users=frozenset(update.allow_users),
            deny_users=frozenset(update.deny_users),
        )
        rec = await self.world.registry.update_acl(
            actor.tenant_id, doc_id, acl, update.expected_version, actor.user_id
        )
        return _admin_view(rec)

    async def delete_document(self, actor: Principal, doc_id: str, request_id: str) -> None:
        self.calls.append(("delete", (actor.user_id, doc_id, request_id)))
        self._maybe_raise()
        if not actor.is_admin:
            raise Forbidden("admin role required")
        await self._own(actor, doc_id)
        await self.world.registry.mark_deleted(actor.tenant_id, doc_id, actor.user_id)

    async def audit_events(
        self, actor: Principal, *, event_type: str | None, after_tseq: int, limit: int, request_id: str
    ) -> list[StoredAuditEvent]:
        self.calls.append(("audit_events", (actor.user_id, event_type, after_tseq, limit, request_id)))
        self._maybe_raise()
        if not actor.can_read_audit:
            raise Forbidden("auditor or admin role required")
        return await self.audit.query(
            actor.tenant_id, event_type=event_type, after_tseq=after_tseq, limit=limit
        )

    async def audit_verify(self, actor: Principal, request_id: str) -> ChainVerification:
        self._maybe_raise()
        if not actor.can_read_audit:
            raise Forbidden("auditor or admin role required")
        return await self.audit.verify(actor.tenant_id)


def make_container(settings: Settings, world: FakeWorld, *, metrics: Any = None) -> types.SimpleNamespace:
    audit = world.audit
    return types.SimpleNamespace(
        settings=settings,
        clock=SystemClock(),
        directory=world.directory,
        tokens=FakeTokenService(),
        authenticator=world.authenticator,
        policy=world.policy,
        visibility=world.visibility,
        registry=world.registry,
        index=world.index,
        embedder=world.embedder,
        retriever=world.retriever,
        outbox=world.outbox,
        llm=None,
        guard=None,
        generator=None,
        audit=audit,
        cache=world.cache,
        metrics=metrics if metrics is not None else NoopMetrics(),
        query_service=FakeQueryService(world),
        admin_service=FakeAdminService(world, audit),
    )


def bearer(tenant_id: str, user_id: str) -> dict[str, str]:
    return {"Authorization": f"Bearer fake:{tenant_id}:{user_id}"}


ALICE = bearer("acme", "acme.alice")  # engineer, clearance 1
HANA = bearer("acme", "acme.hana")  # HR, clearance 2
ADAM = bearer("acme", "acme.adam")  # tenant admin
IRENE = bearer("initech", "initech.irene")  # auditor
GAIL = bearer("globex", "globex.gail")


@pytest.fixture
def container(settings: Settings, world: FakeWorld) -> types.SimpleNamespace:
    return make_container(settings, world)


@pytest.fixture
async def client(container: types.SimpleNamespace) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(container)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE_URL) as c:
        yield c


async def make_client(container: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(container)), base_url=BASE_URL)
