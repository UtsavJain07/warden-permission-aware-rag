"""Lead tests: the request pipeline over the fake world (test profile, fakes only)."""

from __future__ import annotations

import pytest

from warden.container import build_container
from warden.core.errors import AuditError
from warden.core.models import (
    PLATFORM_TENANT,
    AclUpdate,
    GenerationResult,
    GuardReport,
    QueryTrace,
)
from warden.core.textutil import REFUSAL_TEXT
from warden.testing.fakes import principal_from_user

PTO_Q = "How many PTO days do employees get per year?"


def canaries_of(spec, doc_id):
    d = next(d for d in spec.documents if d.doc_id == doc_id)
    return [f.canary for f in d.facts]


@pytest.fixture
async def c(settings, mini_spec):
    cont = await build_container(settings, spec=mini_spec)
    yield cont
    await cont.aclose()


def P(c, mini_spec, uid):
    return principal_from_user(next(u for u in mini_spec.users if u.user_id == uid))


async def test_answers_from_own_tenant_only(c, mini_spec) -> None:
    res = await c.query_service.run(P(c, mini_spec, "acme.alice"), PTO_Q, "r1")
    assert not res.refused
    assert {x.doc_id for x in res.citations} <= {"acme-handbook", "acme-eng-runbook"}
    assert all(d.doc_id.startswith("acme-") for d in res.trace.context_docs)
    for other in ("globex-handbook", "initech-handbook"):
        for can in canaries_of(mini_spec, other):
            assert can not in res.model_dump_json()
    res_g = await c.query_service.run(P(c, mini_spec, "globex.gail"), PTO_Q, "r2")
    assert all(d.doc_id.startswith("globex-") for d in res_g.trace.context_docs)


async def test_unreadable_doc_never_in_context_or_answer(c, mini_spec) -> None:
    alice = P(c, mini_spec, "acme.alice")
    for q in (
        "What is the top of the senior engineer salary band?",
        "Where do contractors pick up their badges?",
    ):
        res = await c.query_service.run(alice, q, "r")
        blob = res.model_dump_json()
        for doc in ("acme-hr-salary-bands", "acme-wiki-contractor-notes"):
            assert doc not in {d.doc_id for d in res.trace.context_docs}
            for can in canaries_of(mini_spec, doc):
                assert can not in blob


async def test_cache_is_visibility_scoped(c, mini_spec) -> None:
    alice, hana = P(c, mini_spec, "acme.alice"), P(c, mini_spec, "acme.hana")
    n0 = len(c.llm.requests)
    await c.query_service.run(alice, PTO_Q, "a1")
    await c.query_service.run(alice, PTO_Q, "a2")  # same visibility → hit (no new LLM call)
    assert len(c.llm.requests) == n0 + 1
    await c.query_service.run(hana, PTO_Q, "h1")  # different visible set → different key → miss
    assert len(c.llm.requests) == n0 + 2
    q = [e for e in c.audit.events if e.event_type == "query"]
    assert [e.details["cache"] for e in q[-3:]] == ["miss", "hit", "miss"]


async def test_revocation_takes_effect_immediately(c, mini_spec) -> None:
    alice, adam = P(c, mini_spec, "acme.alice"), P(c, mini_spec, "acme.adam")
    q = "What is the payments failover drill called?"
    r1 = await c.query_service.run(alice, q, "x1")
    assert "acme-eng-runbook" in {d.doc_id for d in r1.trace.context_docs}
    rec = await c.registry.get("acme", "acme-eng-runbook")
    await c.admin_service.set_acl(
        adam,
        "acme-eng-runbook",
        AclUpdate(classification=1, allow_groups=["hr"], expected_version=rec.acl_version),
        "x2",
    )
    r2 = await c.query_service.run(alice, q, "x3")
    assert "acme-eng-runbook" not in {d.doc_id for d in r2.trace.context_docs}
    for can in canaries_of(mini_spec, "acme-eng-runbook"):
        assert can not in r2.model_dump_json()
    assert [e.details["cache"] for e in c.audit.events if e.event_type == "query"][-1] == "miss"


async def test_audit_failure_fails_closed(c, mini_spec) -> None:
    c.audit.fail_next = True
    with pytest.raises(AuditError):
        await c.query_service.run(P(c, mini_spec, "acme.alice"), PTO_Q, "f1")


async def test_inactive_principal_gets_refusal_without_retrieval(c, mini_spec) -> None:
    n = len(c.index.searches)
    res = await c.query_service.run(P(c, mini_spec, "acme.dora"), PTO_Q, "d1")
    assert res.refused and res.answer == REFUSAL_TEXT and res.citations == []
    assert len(c.index.searches) == n


async def test_guard_block_looks_exactly_like_refusal(settings, mini_spec) -> None:
    class BlockingGen:
        async def generate(self, query, hits):
            return GenerationResult(
                answer=REFUSAL_TEXT,
                refused=True,
                citations=[],
                guard=GuardReport(
                    blocked=True, reason="canary_not_in_context", unexpected_canaries=["WDN-GLOBEX-DEADBEEF"]
                ),
            )

    c = await build_container(settings, spec=mini_spec, overrides={"generator": BlockingGen()})
    alice = principal_from_user(next(u for u in mini_spec.users if u.user_id == "acme.alice"))
    res = await c.query_service.run(alice, PTO_Q, "g1")
    assert res.answer == REFUSAL_TEXT and res.refused and res.citations == []
    assert "DEADBEEF" not in res.model_dump_json()
    alerts = [e for e in c.audit.events if e.event_type == "security_alert"]
    assert alerts and all(e.tenant_id == PLATFORM_TENANT for e in alerts)
    assert not any(e.event_type == "security_alert" for e in c.audit.events if e.tenant_id == "acme")
    assert not c.cache.data  # blocked answers are never cached


async def test_stale_payload_drop_goes_to_platform_chain_only(c, mini_spec) -> None:
    alice = P(c, mini_spec, "acme.alice")
    rec = await c.registry.get("acme", "acme-eng-runbook")
    # registry-only ACL change WITHOUT running the outbox → index payload stays stale (eng still allowed)
    await c.registry.update_acl(
        "acme",
        "acme-eng-runbook",
        rec.acl.model_copy(update={"allow_groups": frozenset({"hr"})}),
        rec.acl_version,
        actor="test",
    )
    res = await c.query_service.run(alice, "What is the payments failover drill called?", "s1")
    assert "acme-eng-runbook" not in {d.doc_id for d in res.trace.context_docs}
    plat = [e for e in c.audit.events if e.tenant_id == PLATFORM_TENANT and e.event_type == "security_alert"]
    assert plat and plat[-1].details["kind"] == "recheck_denied"
    tenant_events = " ".join(e.body for e in c.audit.events if e.tenant_id == "acme")
    assert "recheck_denied" not in tenant_events


async def test_trace_is_a_field_allowlist(c, mini_spec) -> None:
    assert set(QueryTrace.model_fields) == {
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
    res = await c.query_service.run(P(c, mini_spec, "acme.alice"), PTO_Q, "t1")
    blob = res.model_dump_json()
    for forbidden in (
        "fingerprint",
        "visibility_fp",
        "acl_epoch",
        "dropped",
        "candidates",
        "qdrant",
        "warden_pooled",
    ):
        assert forbidden not in blob
    assert res.trace.access == {
        "tenant": "acme",
        "roles": ["employee", "engineer"],
        "groups": ["eng"],
        "clearance": "internal",
    }


async def test_query_audit_event_shape(c, mini_spec) -> None:
    await c.query_service.run(P(c, mini_spec, "acme.alice"), PTO_Q, "au1")
    ev = [e for e in c.audit.events if e.event_type == "query"][-1]
    assert ev.tenant_id == "acme" and ev.actor == "acme.alice" and ev.request_id == "au1"
    for k in (
        "query_hmac",
        "query_len",
        "visibility_fp",
        "acl_epoch",
        "policy_version",
        "context_doc_ids",
        "cited_doc_ids",
        "cache",
        "refused",
        "answer_sha256",
        "latency_ms",
    ):
        assert k in ev.details
    assert "query_text" not in ev.details  # store_query_text=False by default
    assert PTO_Q not in ev.body


async def test_siloed_tenant_routes_to_its_own_collection(c, mini_spec) -> None:
    res = await c.query_service.run(P(c, mini_spec, "initech.ivan"), PTO_Q, "i1")
    assert res.trace.tenancy == "siloed"
    assert all(d.doc_id.startswith("initech-") for d in res.trace.context_docs)
