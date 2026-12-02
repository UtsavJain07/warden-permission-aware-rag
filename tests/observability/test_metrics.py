"""PrometheusMetrics: implements AppMetrics, exports every CONTRACTS §6 name, label hygiene."""

from __future__ import annotations

import re

from prometheus_client.parser import text_string_to_metric_families

from warden.core.models import RateLimitSnapshot
from warden.core.protocols import AppMetrics, LLMMetricsSink
from warden.observability.metrics import PrometheusMetrics

CONTRACT_NAMES = {
    "warden_http_requests_total": {"route", "status"},
    "warden_query_total": {"outcome"},
    "warden_cache_total": {"result"},
    "warden_stage_seconds": {"stage"},
    "warden_recheck_dropped_total": set(),
    "warden_guard_blocked_total": set(),
    "warden_security_alerts_total": {"kind"},
    "warden_auth_failures_total": {"reason"},
    "warden_audit_append_seconds": set(),
    "warden_audit_failures_total": set(),
    "warden_llm_attempts_total": {"model", "outcome"},
    "warden_llm_wait_seconds": {"model"},
    "warden_failovers_total": {"from_model", "to_model"},
    "warden_quota_remaining": {"model", "kind"},
    "warden_llm_tokens_total": {"model", "kind"},
    "warden_outbox_pending": set(),
    "warden_acl_drift_docs": set(),
}
LABEL_ALLOWLIST = {
    "route",
    "status",
    "outcome",
    "result",
    "stage",
    "kind",
    "reason",
    "model",
    "from_model",
    "to_model",
}


def _exercise(m: PrometheusMetrics) -> None:
    m.record_http("/v1/query", 200)
    m.record_query("answered")
    m.record_cache("hit")
    m.observe_stage("retrieve", 0.012)
    m.record_recheck_dropped(2)
    m.record_guard_block()
    m.record_security_alert("canary_leak")
    m.record_auth_failure("expired")
    m.observe_audit_append(0.002)
    m.record_audit_failure()
    m.record_tokens("gpt-oss-20b", 100, 20, 30)
    m.set_outbox_pending(3)
    m.set_acl_drift(1)
    m.record_attempt("gpt-oss-20b", "ok")
    m.record_wait("gpt-oss-20b", 0.5)
    m.record_failover("gpt-oss-20b", "qwen3.8-27b")
    m.set_quota(
        RateLimitSnapshot(
            model="gpt-oss-20b", at=0.0, source="headers", tpm_remaining=7000, rpd_remaining=900
        )
    )
    m.record_token_estimate("gpt-oss-20b", 110, 100)


def _samples(m: PrometheusMetrics) -> list:
    body, _ = m.render()
    out = []
    for fam in text_string_to_metric_families(body.decode()):
        out.extend(fam.samples)
    return out


def test_implements_protocols() -> None:
    m = PrometheusMetrics()
    assert isinstance(m, AppMetrics)
    assert isinstance(m, LLMMetricsSink)


def test_every_contract_metric_is_exported_with_allowlisted_labels() -> None:
    m = PrometheusMetrics()
    _exercise(m)
    body, ctype = m.render()
    assert ctype.startswith("text/plain")
    text = body.decode()
    for name in CONTRACT_NAMES:
        assert re.search(rf"^{name}(_bucket|_count|_sum)?[{{ ]", text, re.M), name
    for s in _samples(m):
        base = re.sub(r"_(bucket|count|sum|created)$", "", s.name)
        base = base if base in CONTRACT_NAMES else base + "_total"
        if base in CONTRACT_NAMES:
            assert set(s.labels) - {"le"} == CONTRACT_NAMES[base], (s.name, s.labels)
    for s in _samples(m):
        assert s.name.startswith("warden_"), s.name
        assert set(s.labels) - {"le"} <= LABEL_ALLOWLIST, (s.name, s.labels)
    by_name = {s.name: s for s in _samples(m)}
    assert by_name["warden_recheck_dropped_total"].value == 2
    assert by_name["warden_outbox_pending"].value == 3
    assert 'warden_llm_tokens_total{kind="reasoning",model="gpt-oss-20b"} 20.0' in text
    assert 'warden_quota_remaining{kind="tpm",model="gpt-oss-20b"} 7000.0' in text


def test_instances_are_isolated() -> None:
    a, b = PrometheusMetrics(), PrometheusMetrics()
    a.record_query("answered")
    sa = {(s.name, tuple(sorted(s.labels.items()))): s.value for s in _samples(a)}
    sb = {(s.name, tuple(sorted(s.labels.items()))): s.value for s in _samples(b)}
    key = ("warden_query_total", (("outcome", "answered"),))
    assert sa[key] == 1 and sb[key] == 0


def test_closed_vocabularies_map_unknown_values_to_other() -> None:
    m = PrometheusMetrics()
    m.record_query("acme.alice")
    m.record_cache("wd:live:ans:acme:3:abcdef")
    m.observe_stage("How many PTO days?", 0.1)
    m.record_auth_failure("user acme.alice not found")
    m.record_attempt("gpt-oss-20b", "weird")
    text = m.render()[0].decode()
    for leak in ("acme", "PTO", "wd:live"):
        assert leak not in text
    assert 'warden_query_total{outcome="other"} 1.0' in text
    assert 'warden_stage_seconds_count{stage="other"} 1.0' in text


def test_open_vocabularies_are_pattern_checked_and_capped() -> None:
    m = PrometheusMetrics(max_routes=3, max_alert_kinds=2, max_models=2)
    m.record_http("/v1/admin/documents/acme-secret-doc/acl?x=1", 404)  # raw path with query → other
    m.record_http("not a route", 200)
    for i in range(5):
        m.record_http(f"/r{i}", 200)
    m.record_security_alert("acme.alice")  # dots: a user id never qualifies as an alert kind
    m.record_security_alert("Canary Leak!")
    for k in ("recheck_denied", "canary_leak", "third_kind"):
        m.record_security_alert(k)
    for model in ("m-one", "m-two", "m-three"):
        m.record_attempt(model, "ok")
    m.record_http("/v1/me", 999)
    text = m.render()[0].decode()
    assert "acme" not in text and "Canary Leak" not in text and "?x=1" not in text
    routes = set(re.findall(r'warden_http_requests_total\{route="([^"]+)"', text))
    assert routes == {"/r0", "/r1", "/r2", "other"}
    kinds = set(re.findall(r'warden_security_alerts_total\{kind="([^"]+)"', text))
    assert kinds == {"recheck_denied", "canary_leak", "other"}
    models = set(re.findall(r'warden_llm_attempts_total\{model="([^"]+)"', text))
    assert models == {"m-one", "m-two", "other"}
    assert 'status="other"' in text


def test_model_allowlist_from_settings_aliases(settings) -> None:
    m = PrometheusMetrics(model_aliases=settings.models.keys())
    m.record_attempt("gpt-oss-20b", "ok")
    m.record_attempt("acme", "ok")
    m.record_tokens("", 1, 0, 1)
    text = m.render()[0].decode()
    assert 'model="gpt-oss-20b"' in text
    assert 'model="acme"' not in text and 'model="other"' in text
    assert 'model="none"' in text


def test_negative_and_zero_values_are_safe() -> None:
    m = PrometheusMetrics()
    m.record_recheck_dropped(0)
    m.record_recheck_dropped(-3)
    m.observe_stage("total", -1.0)
    m.set_outbox_pending(-5)
    m.record_tokens("gpt-oss-20b", 0, 0, 0)
    m.record_token_estimate("gpt-oss-20b", 10, 0)
    by_name = {s.name: s.value for s in _samples(m) if not s.labels}
    assert by_name["warden_recheck_dropped_total"] == 0
    assert by_name["warden_outbox_pending"] == 0
