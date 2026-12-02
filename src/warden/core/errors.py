"""Typed exceptions shared by all modules.

Security errors carry a *public* message that is safe to show to the caller. Never put document
titles, doc ids of other tenants, ACL contents or counts of hidden documents into a public message.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from warden.core.models import AttemptRecord


class WardenError(Exception):
    """Base class for all project errors."""


class ConfigError(WardenError):
    pass


# --------------------------------------------------------------------------- security
class AuthError(WardenError):
    """Authentication failed (missing/invalid/expired token, unknown or inactive user). → HTTP 401."""

    def __init__(self, msg: str, *, reason: str = "invalid_token"):
        super().__init__(msg)
        self.reason = reason  # metric label: missing_token|invalid_token|expired|unknown_user|inactive_user|tenant_mismatch


class Forbidden(WardenError):
    """Authenticated but not allowed to perform an *administrative action* in their own tenant. → HTTP 403.

    Never raise this for a resource of ANOTHER tenant or for a document the caller can't read: use NotFound,
    so existence is not revealed.
    """


class NotFound(WardenError):
    """Resource does not exist OR the caller may not know it exists. → HTTP 404 (identical body either way)."""


class InvalidRequest(WardenError):
    """Semantically invalid input to a service (e.g. an ACL naming a user outside the tenant). → HTTP 422.
    The public message must not reveal other tenants' data."""


class SecurityInvariantViolation(WardenError):
    """A defense-in-depth layer caught something an earlier layer should have prevented.

    Examples: a retrieved chunk that the authoritative recheck denies; a canary of an unreadable doc in an
    answer. The request is answered safely (drop / block) and a `security_alert` audit event is written.
    """

    def __init__(self, msg: str, *, kind: str):
        super().__init__(msg)
        self.kind = kind  # recheck_denied|canary_leak|tenant_mismatch|filter_missing


class AuditError(WardenError):
    """Audit write/verify failure. Queries FAIL CLOSED if the audit event cannot be written."""


class RegistryError(WardenError):
    pass


class RetrievalError(WardenError):
    pass


class CacheError(WardenError):
    """Always caught by the pipeline and treated as a cache miss (fail open for availability, never for authz)."""


class ParseError(WardenError):
    def __init__(self, msg: str, raw: str = ""):
        super().__init__(msg)
        self.raw = raw


# --------------------------------------------------------------------------- LLM (ported from TokenWise)
class LLMError(WardenError):
    def __init__(self, msg: str, *, model: str, status_code: int | None = None):
        super().__init__(msg)
        self.model = model
        self.status_code = status_code


class RateLimited(LLMError):
    """Per-minute limit hit (or local limiter would wait too long). Retryable / fail-over-able."""

    def __init__(
        self,
        msg: str,
        *,
        model: str,
        status_code: int | None = 429,
        retry_after_s: float | None = None,
        scope: Literal["rpm", "tpm", "unknown"] = "unknown",
    ):
        super().__init__(msg, model=model, status_code=status_code)
        self.retry_after_s = retry_after_s
        self.scope = scope


class QuotaExhausted(LLMError):
    """Daily quota gone. Not retryable on this model until `resets_at`."""

    def __init__(
        self,
        msg: str,
        *,
        model: str,
        status_code: int | None = 429,
        scope: Literal["rpd", "tpd"] = "tpd",
        resets_at: datetime | None = None,
    ):
        super().__init__(msg, model=model, status_code=status_code)
        self.scope = scope
        self.resets_at = resets_at


class RequestTooLarge(LLMError):
    """Prompt + reserved output can never fit the model's per-minute token budget (or HTTP 413)."""


class ProviderUnavailable(LLMError):
    """5xx, timeout, connection error. Retryable."""


class ProviderBadRequest(LLMError):
    """400/401/403/404/422. Never retried, never failed over."""


class EmptyCompletion(LLMError):
    """finish_reason == 'length' with empty text (reasoning ate the budget)."""


class AllModelsFailed(LLMError):
    def __init__(
        self,
        msg: str,
        *,
        model: str,
        attempts: list[AttemptRecord] | None = None,
        retry_after_s: float | None = None,
    ):
        super().__init__(msg, model=model, status_code=503)
        self.attempts = attempts or []
        self.retry_after_s = retry_after_s
