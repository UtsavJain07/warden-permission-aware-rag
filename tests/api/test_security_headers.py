"""Edge middleware: CSP + security headers everywhere, request-id validation, host allowlist, body cap."""

from __future__ import annotations

import re

import httpx
import pytest

from tests.api.conftest import ALICE, make_client, make_container
from warden.api.middleware import CSP

EXPECTED_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; "
    "frame-ancestors 'none'; base-uri 'none'"
)
HEX32 = re.compile(r"^[0-9a-f]{32}$")


def test_csp_matches_contract() -> None:
    assert CSP == EXPECTED_CSP


@pytest.mark.parametrize(
    ("method", "path", "kw"),
    [
        ("GET", "/", {}),
        ("GET", "/static/app.js", {}),
        ("GET", "/static/style.css", {}),
        ("GET", "/static/missing.js", {}),
        ("GET", "/healthz", {}),
        ("GET", "/metrics", {}),
        ("GET", "/auth/demo-users", {}),
        ("GET", "/v1/me", {}),
        ("GET", "/v1/me", {"headers": ALICE}),
        ("POST", "/v1/query", {"headers": ALICE, "json": {"query": "x", "roles": ["admin"]}}),
        ("GET", "/does-not-exist", {}),
    ],
)
async def test_security_headers_on_every_response(client: httpx.AsyncClient, method, path, kw) -> None:
    r = await client.request(method, path, **kw)
    assert r.headers["Content-Security-Policy"] == EXPECTED_CSP
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert r.headers["Referrer-Policy"] == "no-referrer"
    assert r.headers["X-Frame-Options"] == "DENY"
    assert HEX32.match(r.headers["X-Request-ID"])
    if path.startswith(("/v1/", "/auth/")) or path in ("/healthz", "/metrics"):
        assert r.headers["Cache-Control"] == "no-store"


async def test_no_cors_headers(client: httpx.AsyncClient) -> None:
    r = await client.get("/v1/me", headers={**ALICE, "Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in r.headers


@pytest.mark.parametrize("rid", ["abcdefgh", "Request-ID-1234-5678", "a" * 64, "0f" * 16])
async def test_valid_incoming_request_id_is_echoed(client: httpx.AsyncClient, container, rid: str) -> None:
    r = await client.post("/v1/query", json={"query": "pto days"}, headers={**ALICE, "X-Request-ID": rid})
    assert r.headers["X-Request-ID"] == rid
    assert r.json()["request_id"] == rid
    assert container.query_service.calls[-1][2] == rid


@pytest.mark.parametrize(
    "rid",
    [
        "short",  # < 8
        "a" * 65,  # > 64
        "has space in it",
        "under_score_id",
        "semi;colon;id",
        "../../etc/passwd",
        "<script>alert(1)</script>",
        "ok-prefixééé",
    ],
)
async def test_invalid_incoming_request_id_is_replaced(
    client: httpx.AsyncClient, container, rid: str
) -> None:
    r = await client.post(
        "/v1/query",
        json={"query": "pto days"},
        headers={**ALICE, "X-Request-ID": rid.encode("utf-8")},
    )
    got = r.headers["X-Request-ID"]
    assert got != rid and HEX32.match(got)
    assert container.query_service.calls[-1][2] == got
    assert r.json()["request_id"] == got


async def test_request_ids_are_unique(client: httpx.AsyncClient) -> None:
    ids = {(await client.get("/healthz")).headers["X-Request-ID"] for _ in range(20)}
    assert len(ids) == 20


async def test_error_body_request_id_matches_header(client: httpx.AsyncClient) -> None:
    r = await client.get("/v1/me")
    assert r.json()["error"]["request_id"] == r.headers["X-Request-ID"]


async def test_body_too_large_413(client: httpx.AsyncClient, container) -> None:
    r = await client.post("/v1/query", content=b'{"query": "' + b"a" * 70_000 + b'"}', headers=ALICE)
    assert r.status_code == 413
    assert r.json()["error"]["type"] == "payload_too_large"
    assert container.query_service.calls == []


async def test_local_profile_host_allowlist(settings, world) -> None:
    local = settings.model_copy(update={"profile": "local"})
    assert local.demo_login_allowed()
    c = make_container(local, world)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app(c)), base_url="http://127.0.0.1:8100"
    ) as ok:
        assert (await ok.get("/healthz")).status_code == 200
        r = await ok.post("/auth/demo-login", json={"tenant_id": "acme", "user_id": "acme.alice"})
        assert r.status_code == 200
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app(c)), base_url="http://localhost:8100"
    ) as ok2:
        assert (await ok2.get("/healthz")).status_code == 200
    # DNS rebinding: a page on evil.example resolved to 127.0.0.1 sends Host: evil.example
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app(c)), base_url="http://evil.example:8100"
    ) as bad:
        r = await bad.post("/auth/demo-login", json={"tenant_id": "acme", "user_id": "acme.alice"})
        assert r.status_code == 400
        assert "token" not in r.text
        assert r.headers["Content-Security-Policy"] == EXPECTED_CSP


async def test_test_profile_has_no_host_check(settings, world) -> None:
    async with await make_client(make_container(settings, world)) as c:
        c.headers["Host"] = "anything.example"
        assert (await c.get("/healthz")).status_code == 200


def _app(c):
    from warden.api.app import create_app

    return create_app(c)
