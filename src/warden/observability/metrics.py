"""Prometheus implementation of `core.protocols.AppMetrics` (metric names: CONTRACTS §6).

Security / hygiene rules:
- Own `CollectorRegistry` per instance (many instances coexist in tests; nothing leaks into the global registry).
- Label NAMES are a fixed allowlist (route, status, outcome, result, stage, kind, reason, model, from_model,
  to_model). Label VALUES are validated too: closed vocabularies map unknown values to "other"; open ones
  (route template, model alias, alert kind) must match a strict pattern and are cardinality-capped, so a buggy
  caller passing a tenant id, user id, doc id or query text can never mint a new series from it.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from prometheus_client.exposition import CONTENT_TYPE_LATEST, generate_latest

from warden.core.models import RateLimitSnapshot

OTHER = "other"

STAGE_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)
AUDIT_BUCKETS = (0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)
WAIT_BUCKETS = (0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 60.0)
ESTIMATE_BUCKETS = (0.5, 0.75, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25, 1.5, 2.0, 3.0)

QUERY_OUTCOMES = frozenset({"answered", "refused", "error"})
CACHE_RESULTS = frozenset({"hit", "miss", "disabled", "error", "revalidation_failed"})
STAGES = frozenset(
    {"auth", "visibility", "cache", "retrieve", "generate", "audit", "total", "embed", "search", "recheck"}
)
AUTH_REASONS = frozenset(
    {"missing_token", "invalid_token", "expired", "unknown_user", "inactive_user", "tenant_mismatch"}
)
ATTEMPT_OUTCOMES = frozenset(
    {"ok", "rate_limited", "quota_exhausted", "unavailable", "too_large", "bad_request", "empty"}
)
QUOTA_KINDS = ("rpm", "tpm", "rpd", "tpd")
TOKEN_KINDS = ("prompt", "reasoning", "output")

_ROUTE_RE = re.compile(r"^/[A-Za-z0-9_/{}.:-]{0,100}$")
_MODEL_RE = re.compile(r"^[a-z0-9][a-z0-9._/-]{0,63}$")
_KIND_RE = re.compile(r"^[a-z][a-z_]{0,39}$")  # no dots/digits: user ids ("acme.alice") never qualify


class _Bounded:
    """Open label vocabulary: pattern-checked and capped at `max_values` distinct values (then "other")."""

    def __init__(self, pattern: re.Pattern[str], max_values: int, allowed: Iterable[str] | None = None):
        self.pattern = pattern
        self.max_values = max_values
        self.allowed = frozenset(allowed) if allowed is not None else None
        self.seen: set[str] = set()
        self._lock = threading.Lock()

    def __call__(self, v: object) -> str:
        if not isinstance(v, str) or not v:
            return "none" if v in (None, "") else OTHER
        if self.allowed is not None and v not in self.allowed:
            return OTHER
        if not self.pattern.match(v):
            return OTHER
        with self._lock:
            if v in self.seen:
                return v
            if len(self.seen) >= self.max_values:
                return OTHER
            self.seen.add(v)
            return v


def _closed(v: object, vocab: frozenset[str]) -> str:
    return v if isinstance(v, str) and v in vocab else OTHER


class PrometheusMetrics:
    """AppMetrics backed by a private CollectorRegistry."""

    def __init__(
        self,
        registry: CollectorRegistry | None = None,
        *,
        model_aliases: Iterable[str] | None = None,
        max_routes: int = 64,
        max_models: int = 32,
        max_alert_kinds: int = 32,
    ) -> None:
        self.registry = registry if registry is not None else CollectorRegistry(auto_describe=True)
        r = self.registry
        aliases = list(model_aliases) if model_aliases is not None else None
        self._route = _Bounded(_ROUTE_RE, max_routes)
        self._model = _Bounded(_MODEL_RE, max_models, [*aliases, "none"] if aliases is not None else None)
        self._kind = _Bounded(_KIND_RE, max_alert_kinds)

        self.http_requests = Counter(
            "warden_http_requests_total", "HTTP responses by route template", ["route", "status"], registry=r
        )
        self.queries = Counter("warden_query_total", "Queries by outcome", ["outcome"], registry=r)
        self.cache = Counter("warden_cache_total", "Answer-cache lookups by result", ["result"], registry=r)
        self.stage_seconds = Histogram(
            "warden_stage_seconds", "Per-stage latency", ["stage"], buckets=STAGE_BUCKETS, registry=r
        )
        self.recheck_dropped = Counter(
            "warden_recheck_dropped_total",
            "Index hits dropped by the authoritative registry recheck",
            registry=r,
        )
        self.guard_blocked = Counter(
            "warden_guard_blocked_total", "Answers blocked by the output guard", registry=r
        )
        self.security_alerts = Counter(
            "warden_security_alerts_total", "Defense-in-depth alerts", ["kind"], registry=r
        )
        self.auth_failures = Counter(
            "warden_auth_failures_total", "Authentication failures", ["reason"], registry=r
        )
        self.audit_append_seconds = Histogram(
            "warden_audit_append_seconds", "Audit append latency", buckets=AUDIT_BUCKETS, registry=r
        )
        self.audit_failures = Counter("warden_audit_failures_total", "Audit append failures", registry=r)
        self.llm_attempts = Counter(
            "warden_llm_attempts_total", "LLM attempts", ["model", "outcome"], registry=r
        )
        self.llm_wait_seconds = Histogram(
            "warden_llm_wait_seconds", "Limiter + backoff wait", ["model"], buckets=WAIT_BUCKETS, registry=r
        )
        self.failovers = Counter(
            "warden_failovers_total", "Model failovers", ["from_model", "to_model"], registry=r
        )
        self.quota_remaining = Gauge(
            "warden_quota_remaining", "Remaining provider quota", ["model", "kind"], registry=r
        )
        self.llm_tokens = Counter("warden_llm_tokens_total", "LLM tokens", ["model", "kind"], registry=r)
        self.token_estimate = Histogram(
            "warden_llm_token_estimate_ratio",
            "Estimated / actual prompt tokens",
            ["model"],
            buckets=ESTIMATE_BUCKETS,
            registry=r,
        )
        self.outbox_pending = Gauge("warden_outbox_pending", "Pending index-sync outbox items", registry=r)
        self.acl_drift = Gauge("warden_acl_drift_docs", "Docs whose index ACL payload drifted", registry=r)

        # Pre-create closed-vocabulary series so dashboards see zeros instead of gaps.
        for o in sorted(QUERY_OUTCOMES):
            self.queries.labels(outcome=o)
        for c in sorted(CACHE_RESULTS):
            self.cache.labels(result=c)
        for a in sorted(AUTH_REASONS):
            self.auth_failures.labels(reason=a)

    # ------------------------------------------------------------------ helpers
    def route_label(self, route: str) -> str:
        if route == "unmatched":
            return route
        return self._route(route)

    @staticmethod
    def status_label(status: int) -> str:
        try:
            s = int(status)
        except (TypeError, ValueError):
            return OTHER
        return str(s) if 100 <= s <= 599 else OTHER

    # ------------------------------------------------------------------ AppMetrics
    def record_http(self, route: str, status: int) -> None:
        self.http_requests.labels(route=self.route_label(route), status=self.status_label(status)).inc()

    def record_query(self, outcome: str) -> None:
        self.queries.labels(outcome=_closed(outcome, QUERY_OUTCOMES)).inc()

    def record_cache(self, result: str) -> None:
        self.cache.labels(result=_closed(result, CACHE_RESULTS)).inc()

    def observe_stage(self, stage: str, seconds: float) -> None:
        self.stage_seconds.labels(stage=_closed(stage, STAGES)).observe(max(0.0, float(seconds)))

    def record_recheck_dropped(self, n: int) -> None:
        if n > 0:
            self.recheck_dropped.inc(n)

    def record_guard_block(self) -> None:
        self.guard_blocked.inc()

    def record_security_alert(self, kind: str) -> None:
        self.security_alerts.labels(kind=self._kind(kind)).inc()

    def record_auth_failure(self, reason: str) -> None:
        self.auth_failures.labels(reason=_closed(reason, AUTH_REASONS)).inc()

    def observe_audit_append(self, seconds: float) -> None:
        self.audit_append_seconds.observe(max(0.0, float(seconds)))

    def record_audit_failure(self) -> None:
        self.audit_failures.inc()

    def record_tokens(self, model: str, prompt: int, reasoning: int, output: int) -> None:
        m = self._model(model)
        for kind, n in zip(TOKEN_KINDS, (prompt, reasoning, output), strict=True):
            if n and n > 0:
                self.llm_tokens.labels(model=m, kind=kind).inc(int(n))

    def set_outbox_pending(self, n: int) -> None:
        self.outbox_pending.set(max(0, int(n)))

    def set_acl_drift(self, n: int) -> None:
        self.acl_drift.set(max(0, int(n)))

    # ------------------------------------------------------------------ LLMMetricsSink
    def record_attempt(self, model: str, outcome: str) -> None:
        self.llm_attempts.labels(model=self._model(model), outcome=_closed(outcome, ATTEMPT_OUTCOMES)).inc()

    def record_wait(self, model: str, seconds: float) -> None:
        self.llm_wait_seconds.labels(model=self._model(model)).observe(max(0.0, float(seconds)))

    def record_failover(self, from_model: str, to_model: str) -> None:
        self.failovers.labels(from_model=self._model(from_model), to_model=self._model(to_model)).inc()

    def set_quota(self, snap: RateLimitSnapshot) -> None:
        m = self._model(snap.model)
        for kind, v in zip(
            QUOTA_KINDS,
            (snap.rpm_remaining, snap.tpm_remaining, snap.rpd_remaining, snap.tpd_remaining),
            strict=True,
        ):
            if v is not None:
                self.quota_remaining.labels(model=m, kind=kind).set(float(v))

    def record_token_estimate(self, model: str, estimated: int, actual: int) -> None:
        if actual and actual > 0:
            self.token_estimate.labels(model=self._model(model)).observe(estimated / actual)

    # ------------------------------------------------------------------ exposition
    def render(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
