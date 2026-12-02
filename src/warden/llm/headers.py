"""Provider response headers + error bodies → typed snapshots / exceptions.

Groq: ``x-ratelimit-*-requests`` is the per-DAY request budget, ``x-ratelimit-*-tokens`` the per-MINUTE token
budget; ``reset-*`` values are Go durations ("1m26.4s", "2.55s", "457ms").
Error bodies: Groq → dict ``{message, type, code}`` (the SDK already unwraps ``error``);
Gemini → a LIST ``[{"error": {code, message, status, details}}]`` (native API: a dict ``{"error": {...}}``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from warden.core.errors import (
    LLMError,
    ProviderBadRequest,
    ProviderUnavailable,
    QuotaExhausted,
    RateLimited,
    RequestTooLarge,
)
from warden.core.models import RateLimitSnapshot

_DUR_PART = re.compile(r"(\d+(?:\.\d+)?)(ns|us|µs|μs|ms|h|m|s)")
_UNIT_S = {"ns": 1e-9, "us": 1e-6, "µs": 1e-6, "μs": 1e-6, "ms": 1e-3, "s": 1.0, "m": 60.0, "h": 3600.0}
_TRY_AGAIN = re.compile(r"try again in\s+([0-9][0-9hmsuµμn.]*)", re.IGNORECASE)
_DAILY = re.compile(r"per[\s_-]?day|\bTPD\b|\bRPD\b", re.IGNORECASE)
_REQ_DAILY = re.compile(r"requests[\s_-]?per[\s_-]?day|\bRPD\b", re.IGNORECASE)
_TPM = re.compile(r"tokens[\s_-]?per[\s_-]?minute|\bTPM\b", re.IGNORECASE)
_RPM = re.compile(r"requests[\s_-]?per[\s_-]?minute|\bRPM\b", re.IGNORECASE)


def parse_duration(s: str) -> float:
    """Go duration string (or a bare number of seconds) → seconds. Raises ValueError."""
    s = s.strip()
    if not s:
        raise ValueError("empty duration")
    try:
        return float(s)
    except ValueError:
        pass
    pos, total = 0, 0.0
    for m in _DUR_PART.finditer(s):
        if m.start() != pos:
            raise ValueError(f"bad duration {s!r}")
        total += float(m.group(1)) * _UNIT_S[m.group(2)]
        pos = m.end()
    if pos != len(s) or pos == 0:
        raise ValueError(f"bad duration {s!r}")
    return total


def _maybe_duration(v: str | None) -> float | None:
    if v is None:
        return None
    try:
        return parse_duration(v)
    except ValueError:
        return None


def _maybe_float(v: str | None) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except ValueError:
        return None


def _get(headers: Mapping[str, str] | Any, key: str) -> str | None:
    if headers is None:
        return None
    try:
        v = headers.get(key)
    except AttributeError:
        return None
    if v is None and isinstance(headers, dict):  # plain dicts are case-sensitive
        lower = {str(k).lower(): val for k, val in headers.items()}
        v = lower.get(key)
    return v


def parse_groq_headers(model: str, headers: Mapping[str, str] | Any, now: float) -> RateLimitSnapshot:
    """Groq x-ratelimit-* headers → snapshot (rpd from *-requests, tpm from *-tokens)."""
    return RateLimitSnapshot(
        model=model,
        at=now,
        source="headers",
        rpd_remaining=_maybe_float(_get(headers, "x-ratelimit-remaining-requests")),
        tpm_remaining=_maybe_float(_get(headers, "x-ratelimit-remaining-tokens")),
        reset_requests_s=_maybe_duration(_get(headers, "x-ratelimit-reset-requests")),
        reset_tokens_s=_maybe_duration(_get(headers, "x-ratelimit-reset-tokens")),
    )


def has_ratelimit_headers(headers: Mapping[str, str] | Any) -> bool:
    return _get(headers, "x-ratelimit-remaining-tokens") is not None or (
        _get(headers, "x-ratelimit-remaining-requests") is not None
    )


# --------------------------------------------------------------------------- errors
def _error_obj(body: Any) -> dict[str, Any]:
    """Normalise the three body shapes to the inner error dict."""
    if isinstance(body, list):
        body = body[0] if body else {}
    if isinstance(body, dict):
        inner = body.get("error")
        if isinstance(inner, dict):
            return inner
        return body
    return {}


def _message(body: Any) -> str:
    if isinstance(body, str | bytes):
        return body.decode("utf-8", "replace") if isinstance(body, bytes) else body
    msg = _error_obj(body).get("message")
    return str(msg) if msg is not None else ""


def _full_text(body: Any) -> str:
    if isinstance(body, str):
        return body
    if isinstance(body, bytes):
        return body.decode("utf-8", "replace")
    try:
        return json.dumps(body, default=str)
    except (TypeError, ValueError):
        return str(body)


def _retry_after(body: Any, headers: Mapping[str, str] | Any, text: str) -> float | None:
    ra = _maybe_float(_get(headers, "retry-after"))
    if ra is not None:
        return ra
    m = _TRY_AGAIN.search(text)
    if m:
        d = _maybe_duration(m.group(1).rstrip("."))
        if d is not None:
            return d
    # Gemini: details[] contains {"@type": ".../google.rpc.RetryInfo", "retryDelay": "36s"}
    for det in _error_obj(body).get("details") or []:
        if isinstance(det, dict) and "retryDelay" in det:
            d = _maybe_duration(str(det["retryDelay"]))
            if d is not None:
                return d
    return None


def classify_error(
    status: int | None,
    body: Any,
    headers: Mapping[str, str] | Any,
    model: str,
    *,
    wall: datetime | None = None,
) -> LLMError:
    """HTTP status + provider error body → typed LLMError."""
    msg = _message(body)
    text = _full_text(body)
    short = (msg or text)[:300]
    label = f"{model}: HTTP {status}: {short}" if status is not None else f"{model}: {short}"
    if status is None:
        return ProviderUnavailable(label, model=model, status_code=None)
    if status == 429:
        retry_after = _retry_after(body, headers, text)
        if _DAILY.search(text):
            scope: Literal["rpd", "tpd"] = "rpd" if _REQ_DAILY.search(text) else "tpd"
            resets_at = None
            if retry_after is not None:
                resets_at = (wall or datetime.now(UTC)) + timedelta(seconds=retry_after)
            return QuotaExhausted(label, model=model, status_code=429, scope=scope, resets_at=resets_at)
        rscope: Literal["rpm", "tpm", "unknown"] = (
            "tpm" if _TPM.search(text) else "rpm" if _RPM.search(text) else "unknown"
        )
        return RateLimited(label, model=model, status_code=429, retry_after_s=retry_after, scope=rscope)
    if status == 413:
        return RequestTooLarge(label, model=model, status_code=413)
    if status >= 500 or status in (408, 498):  # 498 = Groq flex capacity exceeded
        return ProviderUnavailable(label, model=model, status_code=status)
    return ProviderBadRequest(label, model=model, status_code=status)
