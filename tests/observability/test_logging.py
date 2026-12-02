"""JSON logging: request id on every line; never query text, answers, tokens or secrets."""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Iterator

import httpx
import pytest

from tests.api.conftest import ALICE, make_container
from warden.api.app import create_app
from warden.observability.context import mark_sensitive, request_context
from warden.observability.logging import (
    REDACTED,
    JsonFormatter,
    PlainFormatter,
    Redactor,
    configure_logging,
    configure_logging_from_settings,
)

QUERY = "What is Hana's secret salary band ZQX-7781 for 2026?"
SECRET = "s3cr3t-value-that-must-never-be-logged-0000"


@pytest.fixture
def log_stream() -> Iterator[io.StringIO]:
    buf = io.StringIO()
    root = logging.getLogger()
    old_level = root.level
    handler = configure_logging(json=True, level="DEBUG", secrets=[SECRET], stream=buf)
    try:
        yield buf
    finally:
        root.removeHandler(handler)
        root.setLevel(old_level)


def _lines(buf: io.StringIO) -> list[dict]:
    return [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]


def _record(msg: str, *args, exc_info=None, **extra) -> logging.LogRecord:
    rec = logging.LogRecord("warden.test", logging.INFO, __file__, 1, msg, args, exc_info)
    for k, v in extra.items():
        setattr(rec, k, v)
    return rec


def test_json_line_shape_and_request_id() -> None:
    f = JsonFormatter()
    with request_context("rid-abcdef12"):
        out = json.loads(f.format(_record("hello %s", "world", route="/v1/me", status=200)))
    assert out["msg"] == "hello world"
    assert out["request_id"] == "rid-abcdef12"
    assert out["route"] == "/v1/me" and out["status"] == 200
    assert out["level"] == "INFO" and out["logger"] == "warden.test"


def test_sensitive_extra_keys_are_redacted() -> None:
    f = JsonFormatter()
    out = json.loads(
        f.format(
            _record(
                "event",
                query="pto days",
                answer="25 days",
                token="abc",
                authorization="Bearer abc",
                audit_key="k",
                snippet="s",
                nested={"query_text": "x", "ok": 1, "deep": {"api_key": "y"}},
                query_len=8,
            )
        )
    )
    for k in ("query", "answer", "token", "authorization", "audit_key", "snippet"):
        assert out[k] == REDACTED, k
    assert out["nested"] == {"query_text": REDACTED, "ok": 1, "deep": {"api_key": REDACTED}}
    assert out["query_len"] == 8


def test_values_are_scrubbed_of_credentials_and_secrets() -> None:
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJhY21lLmFsaWNlIn0.c2lnbmF0dXJlLXNpZ25hdHVyZQ"
    f = JsonFormatter(Redactor([SECRET]))
    line = f.format(
        _record(
            "auth header=%s token=%s key=%s groq=%s fake=%s",
            "Bearer abc.def.ghi",
            jwt,
            SECRET,
            "gsk_" + "A1b2C3d4E5f6G7h8I9j0K1l2",
            "fake:acme:acme.alice",
            detail=f"wrapped {SECRET} inside",
        )
    )
    assert jwt not in line and SECRET not in line and "gsk_" not in line and "abc.def.ghi" not in line
    assert "fake:acme:acme.alice" not in line
    assert line.count(REDACTED) >= 5


def test_request_sensitive_strings_are_scrubbed_everywhere() -> None:
    f = JsonFormatter()
    with request_context("rid-12345678"):
        mark_sensitive(QUERY)
        line = f.format(_record("pipeline got %r", QUERY, info={"q_copy": QUERY}, other=[QUERY]))
    assert QUERY not in line
    assert "ZQX-7781" not in line
    # outside the request the string is not special any more
    assert QUERY in f.format(_record("%s", QUERY))


def test_exceptions_logged_by_type_and_frames_only() -> None:
    f = JsonFormatter()
    try:
        raise ValueError(f"bad input {QUERY}")
    except ValueError:
        import sys

        rec = _record("failed", exc_info=sys.exc_info())
    out = json.loads(f.format(rec))
    assert out["exc_type"] == "ValueError"
    assert out["exc_where"] and "test_logging.py" in out["exc_where"][-1]
    assert QUERY not in json.dumps(out) and "bad input" not in json.dumps(out)


def test_plain_formatter_also_redacts() -> None:
    f = PlainFormatter(Redactor([SECRET]))
    with request_context("rid-plain-0001"):
        mark_sensitive(QUERY)
        line = f.format(_record("q=%s secret=%s", QUERY, SECRET, token="t"))
    assert QUERY not in line and SECRET not in line and "token=[redacted]" in line
    assert "[rid-plain-0001]" in line


def test_configure_logging_is_idempotent(log_stream: io.StringIO) -> None:
    configure_logging(json=True, stream=log_stream)
    root = logging.getLogger()
    marked = [h for h in root.handlers if getattr(h, "_warden_log_handler", False)]
    assert len(marked) == 1
    root.removeHandler(marked[0])


def test_configure_from_settings_collects_secrets(settings) -> None:
    buf = io.StringIO()
    root = logging.getLogger()
    old = root.level
    h = configure_logging_from_settings(settings, stream=buf)
    try:
        logging.getLogger("warden.test").warning("leak %s", settings.require_jwt_secret())
    finally:
        root.removeHandler(h)
        root.setLevel(old)
    assert settings.require_jwt_secret() not in buf.getvalue()
    assert REDACTED in buf.getvalue()


async def test_end_to_end_logs_never_contain_query_or_token(settings, world, log_stream: io.StringIO) -> None:
    c = make_container(settings, world)
    leaky = logging.getLogger("warden.pipeline")

    def careless_hook(principal, query, request_id) -> None:  # simulates a careless module
        leaky.info("running query %s for %s", query, principal.user_id)
        leaky.info("debug", extra={"query": query, "prompt": f"Question: {query}"})

    c.query_service.hook = careless_hook
    app = create_app(c)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as cl:
        r1 = await cl.post("/v1/query", json={"query": QUERY}, headers=ALICE)
        assert r1.status_code == 200
        c.query_service.raise_exc = RuntimeError(f"exploded on {QUERY}")
        r2 = await cl.post("/v1/query", json={"query": QUERY}, headers=ALICE)
        assert r2.status_code == 500
        r3 = await cl.post("/auth/demo-login", json={"tenant_id": "acme", "user_id": "acme.alice"})
        token = r3.json()["token"]
        await cl.get("/v1/me", headers={"Authorization": "Bearer " + token})
        await cl.get("/metrics", headers={"Authorization": "Bearer " + settings.require_ops_token()})
    raw = log_stream.getvalue()
    assert raw, "expected log output"
    assert QUERY not in raw
    assert "ZQX-7781" not in raw
    assert r1.json()["answer"] not in raw
    assert token not in raw and "fake:acme" not in raw
    assert settings.require_ops_token() not in raw
    lines = _lines(log_stream)
    access = [ln for ln in lines if ln["logger"] == "warden.access"]
    assert {ln["route"] for ln in access} >= {"/v1/query", "/auth/demo-login", "/v1/me", "/metrics"}
    assert all(ln["request_id"] for ln in access)
    assert {ln["request_id"] for ln in access} >= {r1.headers["X-Request-ID"], r2.headers["X-Request-ID"]}
    errors = [ln for ln in lines if ln["level"] == "ERROR"]
    assert errors and errors[0]["exc_type"] == "RuntimeError"
    assert errors[0]["request_id"] == r2.headers["X-Request-ID"]
