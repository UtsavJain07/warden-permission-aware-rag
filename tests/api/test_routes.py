"""Route behaviour: demo auth, /v1/me, /v1/query, documents, admin, audit, healthz, /metrics."""

from __future__ import annotations

import types

import httpx
import pytest

from tests.api.conftest import ADAM, ALICE, GAIL, HANA, IRENE, bearer, make_client
from warden.core.textutil import REFUSAL_TEXT
from warden.observability.metrics import PrometheusMetrics


def _ops_headers(container: types.SimpleNamespace) -> dict[str, str]:
    return {"Authorization": "Bearer " + container.settings.require_ops_token()}


# --------------------------------------------------------------------------- demo auth
async def test_demo_users_grouped_by_tenant(client: httpx.AsyncClient) -> None:
    r = await client.get("/auth/demo-users")
    assert r.status_code == 200
    tenants = r.json()["tenants"]
    assert [t["tenant_id"] for t in tenants] == ["acme", "globex", "initech"]
    acme = tenants[0]
    assert acme["tenancy"] == "pooled" and tenants[2]["tenancy"] == "siloed"
    users = {u["user_id"]: u for u in acme["users"]}
    assert users["acme.dora"]["active"] is False
    # Only switcher fields: no roles / groups / clearance of other users.
    assert set(users["acme.alice"]) == {"user_id", "display_name", "title", "active"}
    assert all(u["user_id"].startswith("acme.") for u in acme["users"])


async def test_demo_login_issues_token_and_audits(client: httpx.AsyncClient, container) -> None:
    r = await client.post("/auth/demo-login", json={"tenant_id": "acme", "user_id": "acme.alice"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["token"] == "fake:acme:acme.alice"
    assert body["expires_in"] == container.settings.auth.jwt.ttl_s
    assert body["user"] == {
        "user_id": "acme.alice",
        "tenant_id": "acme",
        "display_name": "Alice Ng",
        "title": "Software Engineer",
    }
    me = await client.get("/v1/me", headers={"Authorization": "Bearer " + body["token"]})
    assert me.status_code == 200
    ev = [e for e in container.audit.events if e.event_type == "login"]
    assert len(ev) == 1 and ev[0].tenant_id == "acme" and ev[0].actor == "acme.alice"
    assert ev[0].details == {"method": "demo"}
    assert ev[0].request_id == r.headers["X-Request-ID"]


async def test_demo_login_inactive_user_401_and_login_failed(client: httpx.AsyncClient, container) -> None:
    r = await client.post("/auth/demo-login", json={"tenant_id": "acme", "user_id": "acme.dora"})
    assert r.status_code == 401
    assert r.json() == {"error": {"type": "unauthorized", "request_id": r.headers["X-Request-ID"]}}
    assert "token" not in r.text
    ev = [e for e in container.audit.events if e.event_type == "login_failed"]
    assert len(ev) == 1
    assert ev[0].tenant_id == "acme" and ev[0].details["reason"] == "inactive_user"


async def test_demo_login_unknown_user_and_tenant(client: httpx.AsyncClient, container) -> None:
    r1 = await client.post("/auth/demo-login", json={"tenant_id": "acme", "user_id": "acme.nobody"})
    # a user of ANOTHER tenant is "unknown" in this tenant (no cross-tenant oracle)
    r2 = await client.post("/auth/demo-login", json={"tenant_id": "acme", "user_id": "globex.gail"})
    r3 = await client.post("/auth/demo-login", json={"tenant_id": "nosuch", "user_id": "x.y"})
    assert r1.status_code == r2.status_code == r3.status_code == 401
    assert r1.json()["error"]["type"] == r2.json()["error"]["type"] == "unauthorized"
    failed = [e for e in container.audit.events if e.event_type == "login_failed"]
    assert [(e.tenant_id, e.actor, e.details["reason"]) for e in failed] == [
        ("acme", "anonymous", "unknown_user"),
        ("acme", "anonymous", "unknown_user"),
        ("_platform", "anonymous", "unknown_user"),
    ]


@pytest.mark.parametrize(
    "body",
    [
        {"tenant_id": "acme", "user_id": "acme.alice", "roles": ["admin"]},
        {"tenant_id": "acme", "user_id": "acme.alice", "clearance": 3},
        {"tenant_id": "ACME", "user_id": "acme.alice"},
        {"tenant_id": "acme"},
    ],
)
async def test_demo_login_rejects_bad_bodies(client: httpx.AsyncClient, body: dict) -> None:
    r = await client.post("/auth/demo-login", json=body)
    assert r.status_code == 422
    assert r.json()["error"]["type"] == "validation_error"


async def test_demo_login_audit_failure_fails_closed(client: httpx.AsyncClient, container) -> None:
    container.audit.fail_next = True
    r = await client.post("/auth/demo-login", json={"tenant_id": "acme", "user_id": "acme.alice"})
    assert r.status_code == 503
    assert r.json()["error"]["type"] == "unavailable"
    assert "token" not in r.text


async def test_demo_login_disabled_is_404(settings, world) -> None:
    from tests.api.conftest import make_container

    off = settings.model_copy(update={"auth": settings.auth.model_copy(update={"demo_login_enabled": False})})
    assert not off.demo_login_allowed()
    async with await make_client(make_container(off, world)) as c:
        rid = {"X-Request-ID": "fixed-rid-0001"}
        r1 = await c.get("/auth/demo-users", headers=rid)
        r2 = await c.post(
            "/auth/demo-login", json={"tenant_id": "acme", "user_id": "acme.alice"}, headers=rid
        )
        r3 = await c.post("/auth/demo-login", content=b"{not json", headers=rid)
        r4 = await c.get("/auth/demo-login", headers=rid)
        r5 = await c.get("/no/such/route", headers=rid)
    for r in (r1, r2, r3, r4, r5):
        assert r.status_code == 404
        assert r.content == r5.content  # indistinguishable from an unknown route


async def test_demo_login_not_allowed_on_non_loopback_local(settings, world) -> None:
    from tests.api.conftest import make_container

    local = settings.model_copy(
        update={"profile": "local", "api": settings.api.model_copy(update={"host": "0.0.0.0"})}
    )
    assert local.auth.demo_login_enabled and not local.demo_login_allowed()
    async with await make_client(make_container(local, world)) as c:
        r = await c.post("/auth/demo-login", json={"tenant_id": "acme", "user_id": "acme.alice"})
    assert r.status_code == 404


# --------------------------------------------------------------------------- /v1/me
async def test_me_returns_own_access_summary(client: httpx.AsyncClient) -> None:
    r = await client.get("/v1/me", headers=HANA)
    assert r.status_code == 200
    assert r.json() == {
        "user_id": "acme.hana",
        "tenant_id": "acme",
        "display_name": "Hana Ito",
        "tenant_name": "Acme Corp",
        "tenancy": "pooled",
        "access": {
            "tenant": "acme",
            "roles": ["employee", "hr"],
            "groups": ["hr"],
            "clearance": "confidential",
        },
        "capabilities": {"admin": False, "audit": False},
    }
    assert (await client.get("/v1/me", headers=ADAM)).json()["capabilities"] == {"admin": True, "audit": True}
    assert (await client.get("/v1/me", headers=IRENE)).json()["capabilities"] == {
        "admin": False,
        "audit": True,
    }


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Basic abc"}, {"Authorization": "Bearer garbage"}, bearer("acme", "acme.dora")],
)
async def test_me_requires_valid_token(client: httpx.AsyncClient, headers: dict) -> None:
    r = await client.get("/v1/me", headers=headers)
    assert r.status_code == 401
    assert r.json() == {"error": {"type": "unauthorized", "request_id": r.headers["X-Request-ID"]}}
    assert r.headers["WWW-Authenticate"] == "Bearer"


async def test_auth_failures_audited_on_platform_chain(client: httpx.AsyncClient, container) -> None:
    await client.get("/v1/me")  # missing token: not an authentication attempt, not audited
    await client.get("/v1/me", headers={"Authorization": "Bearer garbage"})
    await client.get("/v1/me", headers=bearer("acme", "acme.dora"))
    ev = [e for e in container.audit.events if e.event_type == "auth_failed"]
    assert [(e.tenant_id, e.actor, e.details) for e in ev] == [
        ("_platform", "anonymous", {"reason": "invalid_token"}),
        ("_platform", "anonymous", {"reason": "inactive_user"}),
    ]


async def test_auth_failed_audit_is_best_effort(client: httpx.AsyncClient, container) -> None:
    container.audit.fail_next = True
    r = await client.get("/v1/me", headers={"Authorization": "Bearer garbage"})
    assert r.status_code == 401


# --------------------------------------------------------------------------- /v1/query
async def test_query_ok_passes_principal_and_request_id(client: httpx.AsyncClient, container) -> None:
    r = await client.post(
        "/v1/query", json={"query": "  How many PTO days do employees get per year?  "}, headers=ALICE
    )
    assert r.status_code == 200, r.text
    body = r.json()
    rid = r.headers["X-Request-ID"]
    assert body["request_id"] == rid and body["trace"]["request_id"] == rid
    assert body["trace"]["user_id"] == "acme.alice" and body["trace"]["tenant_id"] == "acme"
    assert set(body["trace"]) == {
        "request_id",
        "tenant_id",
        "user_id",
        "tenancy",
        "policy_version",
        "access",
        "context_docs",
        "model",
        "tokens",
        "latency_ms",
    }
    assert container.query_service.calls == [
        ("acme.alice", "How many PTO days do employees get per year?", rid)
    ]
    assert r.headers["Cache-Control"] == "no-store"


@pytest.mark.parametrize(
    "extra",
    [
        {"tenant_id": "globex"},
        {"roles": ["admin"]},
        {"user_id": "acme.hana"},
        {"groups": ["hr"]},
        {"clearance": 3},
    ],
)
async def test_query_rejects_smuggled_identity(client: httpx.AsyncClient, container, extra: dict) -> None:
    r = await client.post("/v1/query", json={"query": "salary bands", **extra}, headers=ALICE)
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["type"] == "validation_error"
    assert {"loc": ["body", next(iter(extra))], "type": "extra_forbidden"} in err["fields"]
    assert container.query_service.calls == []


@pytest.mark.parametrize(
    "payload",
    [{"query": ""}, {"query": "   "}, {"query": "x" * 501}, {"query": "x" * 2001}, {}, {"query": 5}, []],
)
async def test_query_validation(client: httpx.AsyncClient, container, payload) -> None:
    r = await client.post("/v1/query", json=payload, headers=ALICE)
    assert r.status_code == 422
    assert container.query_service.calls == []


async def test_query_invalid_json_is_422_without_echo(client: httpx.AsyncClient) -> None:
    r = await client.post(
        "/v1/query",
        content=b'{"query": "SECRET-ECHO-PROBE',
        headers={**ALICE, "Content-Type": "application/json"},
    )
    assert r.status_code == 422
    assert "SECRET-ECHO-PROBE" not in r.text


async def test_query_requires_auth_before_anything(client: httpx.AsyncClient, container) -> None:
    r = await client.post("/v1/query", json={"query": "hi there"})
    assert r.status_code == 401
    assert container.query_service.calls == []


async def test_query_refusal_shape(client: httpx.AsyncClient) -> None:
    r = await client.post("/v1/query", json={"query": "zzzz qqqq unmatched words"}, headers=ALICE)
    body = r.json()
    if body["refused"]:
        assert body["answer"] == REFUSAL_TEXT and body["citations"] == []


async def test_query_trace_identity_mismatch_is_500(client: httpx.AsyncClient, container) -> None:
    container.query_service.override_trace_user = "acme.hana"
    r = await client.post("/v1/query", json={"query": "salary bands"}, headers=ALICE)
    assert r.status_code == 500
    assert r.json() == {"error": {"type": "internal", "request_id": r.headers["X-Request-ID"]}}
    assert "acme.hana" not in r.text


# --------------------------------------------------------------------------- documents
async def test_my_documents_only_readable(client: httpx.AsyncClient) -> None:
    r = await client.get("/v1/documents", headers=HANA)
    assert r.status_code == 200
    ids = {d["doc_id"] for d in r.json()}
    assert "acme-hr-salary-bands" in ids
    assert all(i.startswith("acme-") for i in ids)
    r2 = await client.get("/v1/documents", headers=ALICE)
    assert "acme-hr-salary-bands" not in {d["doc_id"] for d in r2.json()}


# --------------------------------------------------------------------------- admin
async def test_admin_list_requires_admin(client: httpx.AsyncClient) -> None:
    ok = await client.get("/v1/admin/documents", headers=ADAM)
    assert ok.status_code == 200
    assert {d["doc_id"] for d in ok.json()} >= {"acme-handbook", "acme-hr-salary-bands"}
    assert all(d["acl"]["tenant_id"] == "acme" for d in ok.json())
    denied = await client.get("/v1/admin/documents", headers=ALICE)
    assert denied.status_code == 403
    assert denied.json() == {"error": {"type": "forbidden", "request_id": denied.headers["X-Request-ID"]}}


def _acl_body(version: int, **kw) -> dict:
    body = {
        "classification": 1,
        "allow_groups": ["eng", "hr"],
        "allow_roles": [],
        "allow_users": [],
        "deny_users": [],
        "expected_version": version,
    }
    body.update(kw)
    return body


async def test_admin_set_acl_flow(client: httpx.AsyncClient, container) -> None:
    r = await client.put("/v1/admin/documents/acme-eng-runbook/acl", json=_acl_body(1), headers=ADAM)
    assert r.status_code == 200, r.text
    assert r.json()["acl_version"] == 2
    assert container.admin_service.calls[-1] == (
        "set_acl",
        ("acme.adam", "acme-eng-runbook", r.headers["X-Request-ID"]),
    )
    # stale version → 409
    r2 = await client.put("/v1/admin/documents/acme-eng-runbook/acl", json=_acl_body(1), headers=ADAM)
    assert r2.status_code == 409
    assert r2.json() == {"error": {"type": "conflict", "request_id": r2.headers["X-Request-ID"]}}
    # unknown user in ACL → InvalidRequest → 422 invalid_request, no message
    r3 = await client.put(
        "/v1/admin/documents/acme-eng-runbook/acl",
        json=_acl_body(2, allow_users=["globex.gail"]),
        headers=ADAM,
    )
    assert r3.status_code == 422
    assert r3.json() == {"error": {"type": "invalid_request", "request_id": r3.headers["X-Request-ID"]}}
    assert "globex" not in r3.text


@pytest.mark.parametrize("extra", [{"tenant_id": "globex"}, {"doc_id": "x"}, {"acl_version": 9}])
async def test_admin_set_acl_rejects_extra_fields(client: httpx.AsyncClient, container, extra) -> None:
    r = await client.put("/v1/admin/documents/acme-eng-runbook/acl", json=_acl_body(1, **extra), headers=ADAM)
    assert r.status_code == 422
    assert container.admin_service.calls == []


async def test_admin_404s_are_identical(client: httpx.AsyncClient) -> None:
    """Nonexistent doc, another tenant's doc, malformed id, deleted doc, unknown route: same bytes."""
    rid = {"X-Request-ID": "same-request-id-1"}
    h = {**ADAM, **rid}
    await client.delete("/v1/admin/documents/acme-wiki-contractor-notes", headers=h)
    responses = [
        await client.put("/v1/admin/documents/acme-nope/acl", json=_acl_body(1), headers=h),
        await client.put("/v1/admin/documents/globex-clinical-protocol/acl", json=_acl_body(1), headers=h),
        await client.put("/v1/admin/documents/initech-trading-limits/acl", json=_acl_body(1), headers=h),
        await client.put("/v1/admin/documents/acme-wiki-contractor-notes/acl", json=_acl_body(1), headers=h),
        await client.put("/v1/admin/documents/Bad%20Id/acl", json=_acl_body(1), headers=h),
        await client.delete("/v1/admin/documents/globex-handbook", headers=h),
        await client.delete("/v1/admin/documents/acme-nope", headers=h),
        await client.get("/v1/admin/nothing-here", headers=h),
    ]
    for r in responses:
        assert r.status_code == 404
        assert r.content == responses[0].content
        assert r.headers["content-length"] == responses[0].headers["content-length"]
    assert responses[0].json() == {"error": {"type": "not_found", "request_id": "same-request-id-1"}}


async def test_admin_delete(client: httpx.AsyncClient, container) -> None:
    r = await client.delete("/v1/admin/documents/acme-eng-runbook", headers=ADAM)
    assert r.status_code == 204 and r.content == b""
    rec = await container.registry.get("acme", "acme-eng-runbook")
    assert rec.deleted
    assert (await client.delete("/v1/admin/documents/acme-handbook", headers=ALICE)).status_code == 403


# --------------------------------------------------------------------------- audit
async def test_audit_events_and_params(client: httpx.AsyncClient, container) -> None:
    await client.post("/auth/demo-login", json={"tenant_id": "initech", "user_id": "initech.ivan"})
    r = await client.get("/v1/audit/events?event_type=login&after_tseq=0&limit=10", headers=IRENE)
    assert r.status_code == 200, r.text
    rows = r.json()
    assert rows and all(e["tenant_id"] == "initech" and e["event_type"] == "login" for e in rows)
    assert container.admin_service.calls[-1] == (
        "audit_events",
        ("initech.irene", "login", 0, 10, r.headers["X-Request-ID"]),
    )
    r_all = await client.get("/v1/audit/events?event_type=", headers=IRENE)
    assert r_all.status_code == 200
    assert container.admin_service.calls[-1][1][1] is None


@pytest.mark.parametrize(
    "qs", ["event_type=bogus", "limit=0", "limit=501", "after_tseq=-1", "limit=abc", "event_type=" + "q" * 40]
)
async def test_audit_events_param_validation(client: httpx.AsyncClient, qs: str) -> None:
    r = await client.get("/v1/audit/events?" + qs, headers=IRENE)
    assert r.status_code == 422


async def test_audit_requires_auditor(client: httpx.AsyncClient) -> None:
    assert (await client.get("/v1/audit/events", headers=ALICE)).status_code == 403
    assert (await client.get("/v1/audit/verify", headers=GAIL)).status_code == 403
    v = await client.get("/v1/audit/verify", headers=ADAM)
    assert v.status_code == 200 and v.json()["ok"] is True and v.json()["tenant_id"] == "acme"


# --------------------------------------------------------------------------- ops
async def test_healthz_minimal_without_ops_token(client: httpx.AsyncClient, container) -> None:
    r = await client.get("/healthz")
    assert r.status_code == 200 and r.json() == {"status": "ok"}
    r2 = await client.get("/healthz", headers={"Authorization": "Bearer wrong"})
    assert r2.json() == {"status": "ok"}
    r3 = await client.get("/healthz", headers=_ops_headers(container))
    assert r3.json() == {"status": "ok", "checks": {"audit": True, "cache": True, "index": True}}


async def test_healthz_degraded(client: httpx.AsyncClient, container) -> None:
    container.query_service.health_result = {"status": "degraded", "checks": {"index": False}}
    r = await client.get("/healthz")
    assert r.status_code == 503 and r.json() == {"status": "degraded"}
    container.query_service.health_result = RuntimeError("qdrant at http://internal:6343 down")
    r2 = await client.get("/healthz", headers=_ops_headers(container))
    assert r2.status_code == 503
    assert r2.json() == {"status": "degraded", "checks": {"query_service": False}}
    assert "6343" not in r2.text


async def test_metrics_requires_ops_token(settings, world) -> None:
    from tests.api.conftest import make_container

    c = make_container(settings, world, metrics=PrometheusMetrics())
    good = {"Authorization": "Bearer " + settings.require_ops_token()}
    async with await make_client(c) as client:
        rid = {"X-Request-ID": "metrics-rid-0001"}
        missing = await client.get("/metrics", headers=rid)
        wrong = await client.get("/metrics", headers={**rid, "Authorization": "Bearer nope"})
        scheme = await client.get(
            "/metrics", headers={**rid, "Authorization": "Basic " + settings.require_ops_token()}
        )
        user = await client.get("/metrics", headers={**rid, **ALICE})
        unknown = await client.get("/nope", headers=rid)
        for r in (missing, wrong, scheme, user):
            assert r.status_code == 404
            assert r.content == unknown.content
        ok = await client.get("/metrics", headers=good)
    assert ok.status_code == 200
    assert ok.headers["content-type"].startswith("text/plain")
    text = ok.text
    assert "warden_http_requests_total" in text
    assert 'route="/metrics",status="404"' in text
    assert 'route="unmatched",status="404"' in text
    assert "acme" not in text and "nope" not in text


async def test_metrics_disabled_is_404_even_with_token(settings, world) -> None:
    from tests.api.conftest import make_container

    off = settings.model_copy(
        update={"observability": settings.observability.model_copy(update={"metrics_enabled": False})}
    )
    async with await make_client(make_container(off, world, metrics=PrometheusMetrics())) as client:
        r = await client.get("/metrics", headers={"Authorization": "Bearer " + off.require_ops_token()})
    assert r.status_code == 404


async def test_http_metrics_use_route_templates(settings, world) -> None:
    from tests.api.conftest import make_container

    m = PrometheusMetrics()
    async with await make_client(make_container(settings, world, metrics=m)) as client:
        await client.delete("/v1/admin/documents/acme-nope", headers=ADAM)
        await client.get("/v1/me", headers=ALICE)
    text = m.render()[0].decode()
    assert 'route="/v1/admin/documents/{doc_id}",status="404"' in text
    assert 'route="/v1/me",status="200"' in text
    assert "acme-nope" not in text
    assert 'warden_stage_seconds_count{stage="auth"}' in text
