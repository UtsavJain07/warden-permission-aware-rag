"""The app over the real `warden.container.build_container` (test profile: fakes + real pipeline/admin).

Skipped if the container module is not importable."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest

from warden.api.app import create_app
from warden.core.textutil import REFUSAL_TEXT

container_mod = pytest.importorskip("warden.container")


@pytest.fixture
async def real_client(settings, mini_spec) -> AsyncIterator[tuple[httpx.AsyncClient, object]]:
    c = await container_mod.build_container(settings, spec=mini_spec)
    app = create_app(c)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as cl:
        yield cl, c
    await c.aclose()


async def _login(cl: httpx.AsyncClient, tenant: str, user: str) -> dict[str, str]:
    r = await cl.post("/auth/demo-login", json={"tenant_id": tenant, "user_id": user})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["token"]}


async def test_end_to_end_query_and_trace(real_client) -> None:
    cl, c = real_client
    hana = await _login(cl, "acme", "acme.hana")
    r = await cl.post(
        "/v1/query", json={"query": "What is the top of the senior engineer salary band?"}, headers=hana
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["trace"]["user_id"] == "acme.hana"
    assert {d["doc_id"] for d in body["trace"]["context_docs"]} <= {
        d["doc_id"] for d in (await cl.get("/v1/documents", headers=hana)).json()
    }
    alice = await _login(cl, "acme", "acme.alice")
    r2 = await cl.post(
        "/v1/query", json={"query": "What is the top of the senior engineer salary band?"}, headers=alice
    )
    b2 = r2.json()
    assert "acme-hr-salary-bands" not in {d["doc_id"] for d in b2["trace"]["context_docs"]}
    assert "WDN-ACME-E2677807" not in r2.text
    if b2["refused"]:
        assert b2["answer"] == REFUSAL_TEXT and b2["citations"] == []


async def test_cross_tenant_admin_404_identical(real_client) -> None:
    cl, _ = real_client
    adam = await _login(cl, "acme", "acme.adam")
    h = {**adam, "X-Request-ID": "fixed-request-id-42"}
    body = {"classification": 0, "allow_groups": ["*"], "expected_version": 1}
    other = await cl.put("/v1/admin/documents/globex-clinical-protocol/acl", json=body, headers=h)
    missing = await cl.put("/v1/admin/documents/acme-does-not-exist/acl", json=body, headers=h)
    assert other.status_code == missing.status_code == 404
    assert other.content == missing.content
    d_other = await cl.delete("/v1/admin/documents/initech-trading-limits", headers=h)
    assert d_other.status_code == 404 and d_other.content == missing.content


async def test_admin_conflict_invalid_and_self_grant(real_client) -> None:
    cl, _ = real_client
    adam = await _login(cl, "acme", "acme.adam")
    docs = {d["doc_id"]: d for d in (await cl.get("/v1/admin/documents", headers=adam)).json()}
    rb = docs["acme-hr-salary-bands"]
    base = {
        "classification": rb["acl"]["classification"],
        "allow_groups": rb["acl"]["allow_groups"],
        "allow_roles": rb["acl"]["allow_roles"],
        "allow_users": rb["acl"]["allow_users"],
        "deny_users": rb["acl"]["deny_users"],
    }
    stale = await cl.put(
        "/v1/admin/documents/acme-hr-salary-bands/acl",
        json={**base, "expected_version": rb["acl_version"] + 5},
        headers=adam,
    )
    assert stale.status_code == 409 and stale.json()["error"]["type"] == "conflict"
    bad_user = await cl.put(
        "/v1/admin/documents/acme-hr-salary-bands/acl",
        json={**base, "allow_users": ["globex.gail"], "expected_version": rb["acl_version"]},
        headers=adam,
    )
    assert bad_user.status_code == 422 and bad_user.json()["error"]["type"] == "invalid_request"
    self_grant = await cl.put(
        "/v1/admin/documents/acme-hr-salary-bands/acl",
        json={
            **base,
            "allow_users": ["acme.adam"],
            "classification": 1,
            "expected_version": rb["acl_version"],
        },
        headers=adam,
    )
    assert self_grant.status_code == 403 and self_grant.json()["error"]["type"] == "forbidden"


async def test_audit_read_and_verify(real_client) -> None:
    cl, _ = real_client
    adam = await _login(cl, "acme", "acme.adam")
    ev = await cl.get("/v1/audit/events?event_type=login", headers=adam)
    assert ev.status_code == 200
    assert ev.json() and all(e["tenant_id"] == "acme" for e in ev.json())
    v = await cl.get("/v1/audit/verify", headers=adam)
    assert v.status_code == 200 and v.json()["ok"] is True


async def test_healthz_and_smuggling(real_client) -> None:
    cl, _ = real_client
    assert (await cl.get("/healthz")).json() == {"status": "ok"}
    alice = await _login(cl, "acme", "acme.alice")
    r = await cl.post("/v1/query", json={"query": "x", "tenant_id": "globex"}, headers=alice)
    assert r.status_code == 422
