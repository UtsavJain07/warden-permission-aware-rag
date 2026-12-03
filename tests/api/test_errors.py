"""Global error mapping: status, type, Retry-After — and bodies NEVER contain exception messages."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import pytest

from tests.api.conftest import ADAM, ALICE
from warden.core.errors import (
    AllModelsFailed,
    AuditError,
    AuthError,
    CacheError,
    ConfigError,
    Forbidden,
    InvalidRequest,
    NotFound,
    ProviderBadRequest,
    ProviderUnavailable,
    QuotaExhausted,
    RateLimited,
    RegistryError,
    RetrievalError,
    SecurityInvariantViolation,
)

LEAK = "LEAKY-acme-hr-salary-bands-collection-warden_pooled"

CASES = [
    (AuthError(LEAK, reason="expired"), 401, "unauthorized"),
    (Forbidden(LEAK), 403, "forbidden"),
    (NotFound(LEAK), 404, "not_found"),
    (InvalidRequest(LEAK), 422, "invalid_request"),
    (RegistryError("version_conflict"), 409, "conflict"),
    (RegistryError(LEAK), 503, "unavailable"),
    (AuditError(LEAK), 503, "unavailable"),
    (RetrievalError(LEAK), 503, "unavailable"),
    (CacheError(LEAK), 503, "unavailable"),
    (AllModelsFailed(LEAK, model="gpt-oss-20b"), 503, "unavailable"),
    (ProviderUnavailable(LEAK, model="gpt-oss-20b"), 503, "unavailable"),
    (ProviderBadRequest(LEAK, model="gpt-oss-20b"), 500, "internal"),
    (ProviderBadRequest(LEAK, model="gpt-oss-20b", status_code=400), 500, "internal"),
    # The provider rejected the API key (missing or wrong): server-side setup, so 503 rather than 500.
    (ProviderBadRequest(LEAK, model="gpt-oss-20b", status_code=401), 503, "unavailable"),
    (ProviderBadRequest(LEAK, model="gpt-oss-20b", status_code=403), 503, "unavailable"),
    (SecurityInvariantViolation(LEAK, kind="canary_leak"), 500, "internal"),
    (ConfigError(LEAK), 500, "internal"),
    (RuntimeError(LEAK), 500, "internal"),
    (ValueError(LEAK), 500, "internal"),
    (KeyError(LEAK), 500, "internal"),
]


@pytest.mark.parametrize(
    ("exc", "status", "type_"), CASES, ids=[f"{type(c[0]).__name__}-{c[1]}" for c in CASES]
)
async def test_query_error_mapping(client: httpx.AsyncClient, container, exc, status, type_) -> None:
    container.query_service.raise_exc = exc
    r = await client.post("/v1/query", json={"query": "anything at all"}, headers=ALICE)
    assert r.status_code == status
    rid = r.headers["X-Request-ID"]
    assert r.json() == {"error": {"type": type_, "request_id": rid}}
    assert LEAK not in r.text
    assert not any(LEAK in v for v in r.headers.values())
    # security headers are present on error responses too (incl. 500s produced by the edge middleware)
    assert r.headers["Content-Security-Policy"].startswith("default-src 'self'")
    assert r.headers["Cache-Control"] == "no-store"


@pytest.mark.parametrize(("exc", "status", "type_"), CASES[:6], ids=[type(c[0]).__name__ for c in CASES[:6]])
async def test_admin_error_mapping(client: httpx.AsyncClient, container, exc, status, type_) -> None:
    container.admin_service.raise_exc = exc
    r = await client.get("/v1/admin/documents", headers=ADAM)
    assert r.status_code == status
    assert r.json() == {"error": {"type": type_, "request_id": r.headers["X-Request-ID"]}}
    assert LEAK not in r.text


async def test_retry_after_from_all_models_failed(client: httpx.AsyncClient, container) -> None:
    container.query_service.raise_exc = AllModelsFailed("x", model="m", retry_after_s=12.2)
    r = await client.post("/v1/query", json={"query": "anything"}, headers=ALICE)
    assert r.status_code == 503 and r.headers["Retry-After"] == "13"


async def test_retry_after_from_rate_limited_and_quota(client: httpx.AsyncClient, container) -> None:
    container.query_service.raise_exc = RateLimited("x", model="m", retry_after_s=0.2)
    r = await client.post("/v1/query", json={"query": "anything"}, headers=ALICE)
    assert r.headers["Retry-After"] == "1"
    container.query_service.raise_exc = QuotaExhausted(
        "x", model="m", resets_at=datetime.now(UTC) + timedelta(seconds=90)
    )
    r2 = await client.post("/v1/query", json={"query": "anything"}, headers=ALICE)
    assert 85 <= int(r2.headers["Retry-After"]) <= 91
    container.query_service.raise_exc = QuotaExhausted(
        "x", model="m", resets_at=datetime.now(UTC) + timedelta(days=3)
    )
    r3 = await client.post("/v1/query", json={"query": "anything"}, headers=ALICE)
    assert r3.headers["Retry-After"] == "3600"  # capped


async def test_no_retry_after_when_unknown(client: httpx.AsyncClient, container) -> None:
    for exc in (
        AuditError("x"),
        AllModelsFailed("x", model="m"),
        RateLimited("x", model="m", retry_after_s=-5),
    ):
        container.query_service.raise_exc = exc
        r = await client.post("/v1/query", json={"query": "anything"}, headers=ALICE)
        assert r.status_code == 503 and "retry-after" not in r.headers


async def test_validation_body_never_echoes_input(client: httpx.AsyncClient) -> None:
    r = await client.post(
        "/v1/query", json={"query": "ok query", "tenant_id": "ECHO-ME-PLEASE-1234"}, headers=ALICE
    )
    assert r.status_code == 422
    assert "ECHO-ME-PLEASE-1234" not in r.text
    assert set(r.json()["error"]) == {"type", "request_id", "fields"}


async def test_method_not_allowed_envelope(client: httpx.AsyncClient) -> None:
    r = await client.delete("/v1/me", headers=ALICE)
    assert r.status_code == 405
    assert r.json() == {"error": {"type": "method_not_allowed", "request_id": r.headers["X-Request-ID"]}}
