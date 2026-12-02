from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import pytest

from tests.llm.helpers import (
    GEMINI_404_LIST,
    GROQ_404,
    GROQ_413,
    GROQ_429_RPD,
    GROQ_429_TPD,
    GROQ_429_TPM,
    GROQ_HEADERS,
    gemini_429,
)
from warden.core.errors import (
    ProviderBadRequest,
    ProviderUnavailable,
    QuotaExhausted,
    RateLimited,
    RequestTooLarge,
)
from warden.llm.headers import classify_error, parse_duration, parse_groq_headers

WALL = datetime(2026, 10, 23, 12, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("s", "expected"),
    [
        ("1m26.4s", 86.4),
        ("2.55s", 2.55),
        ("457ms", 0.457),
        ("7m12s", 432.0),
        ("5m45.6s", 345.6),
        ("14.842s", 14.842),
        ("1h2m3s", 3723.0),
        ("0s", 0.0),
        ("250us", 0.00025),
        ("3", 3.0),
        ("36.5", 36.5),
    ],
)
def test_parse_duration(s: str, expected: float) -> None:
    assert parse_duration(s) == pytest.approx(expected)


@pytest.mark.parametrize("bad", ["", "abc", "1x", "s5", "1m 2s"])
def test_parse_duration_rejects_garbage(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_duration(bad)


def test_parse_groq_headers_captured_sample() -> None:
    snap = parse_groq_headers("gpt-oss-20b", httpx.Headers(GROQ_HEADERS), now=12.5)
    assert snap.source == "headers" and snap.at == 12.5 and snap.model == "gpt-oss-20b"
    assert snap.rpd_remaining == 999  # *-requests is the per-DAY budget
    assert snap.tpm_remaining == 7660  # *-tokens is the per-MINUTE budget
    assert snap.reset_requests_s == pytest.approx(86.4)
    assert snap.reset_tokens_s == pytest.approx(2.55)
    assert snap.rpm_remaining is None and snap.tpd_remaining is None


def test_parse_groq_headers_plain_dict_any_case_and_missing() -> None:
    snap = parse_groq_headers("m", {"X-RateLimit-Remaining-Tokens": "6021"}, now=0)
    assert snap.tpm_remaining == 6021 and snap.rpd_remaining is None
    snap = parse_groq_headers("m", {"x-ratelimit-reset-tokens": "garbage"}, now=0)
    assert snap.reset_tokens_s is None


def test_groq_429_tpm_is_rate_limited_with_retry_after_from_header() -> None:
    e = classify_error(429, GROQ_429_TPM["error"], httpx.Headers({"retry-after": "8"}), "gpt-oss-20b")
    assert isinstance(e, RateLimited) and not isinstance(e, QuotaExhausted)
    assert e.scope == "tpm" and e.retry_after_s == 8.0 and e.status_code == 429 and e.model == "gpt-oss-20b"


def test_groq_429_tpm_retry_after_from_message_when_no_header() -> None:
    e = classify_error(429, GROQ_429_TPM["error"], {}, "gpt-oss-20b")
    assert isinstance(e, RateLimited) and e.retry_after_s == pytest.approx(7.83)


def test_groq_429_tpd_is_quota_exhausted_with_resets_at() -> None:
    e = classify_error(429, GROQ_429_TPD["error"], {}, "gpt-oss-20b", wall=WALL)
    assert isinstance(e, QuotaExhausted) and e.scope == "tpd"
    assert e.resets_at == WALL + timedelta(seconds=588.2)


def test_groq_429_rpd_scope() -> None:
    e = classify_error(429, GROQ_429_RPD, {}, "gpt-oss-120b", wall=WALL)  # unwrapped or wrapped both work
    assert isinstance(e, QuotaExhausted) and e.scope == "rpd"


def test_413_is_request_too_large() -> None:
    assert isinstance(classify_error(413, GROQ_413["error"], {}, "gpt-oss-20b"), RequestTooLarge)


@pytest.mark.parametrize("status", [500, 502, 503, 504, 498, 408])
def test_5xx_unavailable(status: int) -> None:
    assert isinstance(classify_error(status, {"message": "over capacity"}, {}, "m"), ProviderUnavailable)


def test_status_none_unavailable() -> None:
    assert isinstance(classify_error(None, "connection reset", {}, "m"), ProviderUnavailable)


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_other_4xx_bad_request(status: int) -> None:
    e = classify_error(status, GROQ_404["error"], {}, "m")
    assert isinstance(e, ProviderBadRequest) and e.status_code == status


def test_gemini_list_shaped_404() -> None:
    e = classify_error(404, GEMINI_404_LIST, {}, "gemini-3.5-flash-lite")
    assert isinstance(e, ProviderBadRequest)
    assert "not found" in str(e)


def test_gemini_list_shaped_429_per_day_quota() -> None:
    e = classify_error(429, [gemini_429("Day", "36s")], {}, "gemini-3.5-flash-lite", wall=WALL)
    assert isinstance(e, QuotaExhausted) and e.scope == "rpd"
    assert e.resets_at == WALL + timedelta(seconds=36)


def test_gemini_429_per_minute_is_rate_limited() -> None:
    e = classify_error(429, [gemini_429("Minute", "12.5s")], {}, "gemini-3.5-flash-lite")
    assert isinstance(e, RateLimited) and e.scope == "rpm" and e.retry_after_s == pytest.approx(12.5)


def test_gemini_dict_shaped_429() -> None:
    e = classify_error(429, gemini_429("Day"), {}, "gemini-3.5-flash-lite")
    assert isinstance(e, QuotaExhausted)
