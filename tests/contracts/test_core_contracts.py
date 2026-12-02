"""Core contract tests. They pin the semantics every module relies on."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st

from warden.core import policy
from warden.core.errors import SecurityInvariantViolation
from warden.core.models import ALL_MEMBERS, CANARY_RE, Acl, Principal, canary_for
from warden.core.qdrant_schema import payload_for
from warden.core.textutil import REFUSAL_TEXT, answer_cache_key, normalize_query
from warden.testing.fakes import EchoLLM, filter_matches, reference_compile
from warden.testing.world import chunks_for_spec

TENANTS = ["acme", "globex"]
GROUPS = ["eng", "hr", "fin", "ops"]
ROLES = ["employee", "manager", "admin", "auditor", "contractor"]
USERS = [f"u{i}" for i in range(5)]

principals = st.builds(
    lambda t, u, r, g, c, a: Principal(
        user_id=u, tenant_id=t, roles=frozenset(r), groups=frozenset(g), clearance=c, active=a
    ),
    st.sampled_from(TENANTS),
    st.sampled_from(USERS),
    st.sets(st.sampled_from(ROLES), max_size=3),
    st.sets(st.sampled_from(GROUPS), max_size=3),
    st.integers(0, 3),
    st.booleans(),
)
acls = st.builds(
    lambda t, c, ag, ar, au, du: Acl(
        tenant_id=t,
        classification=c,
        allow_groups=frozenset(ag),
        allow_roles=frozenset(ar),
        allow_users=frozenset(au),
        deny_users=frozenset(du),
    ),
    st.sampled_from(TENANTS),
    st.integers(0, 3),
    st.sets(st.sampled_from([*GROUPS, ALL_MEMBERS]), max_size=2),
    st.sets(st.sampled_from(ROLES), max_size=2),
    st.sets(st.sampled_from(USERS), max_size=2),
    st.sets(st.sampled_from(USERS), max_size=1),
)


@hsettings(max_examples=400, deadline=None)
@given(principals, acls)
def test_reference_filter_equals_policy(p: Principal, acl: Acl) -> None:
    payload = {**acl.to_payload(), "doc_id": "d", "chunk_id": "c"}
    expected = policy.can_read(p, acl)
    if not p.active:
        with pytest.raises(SecurityInvariantViolation):
            reference_compile(p)
        assert expected is False
        return
    assert filter_matches(reference_compile(p).qdrant_filter, payload) == expected


def test_policy_rules_by_example() -> None:
    p = Principal(
        user_id="u1", tenant_id="acme", roles=frozenset({"admin"}), groups=frozenset({"eng"}), clearance=1
    )
    acl = Acl(tenant_id="acme", classification=1, allow_groups=frozenset({"eng"}))
    assert policy.evaluate(p, acl).reason == "group"
    assert policy.evaluate(p, acl.model_copy(update={"tenant_id": "globex"})).reason == "tenant_mismatch"
    assert (
        policy.evaluate(p, acl.model_copy(update={"deny_users": frozenset({"u1"})})).reason == "explicit_deny"
    )
    assert policy.evaluate(p, acl.model_copy(update={"classification": 2})).reason == "insufficient_clearance"
    # admin role does NOT grant read access
    hr_only = Acl(tenant_id="acme", classification=0, allow_groups=frozenset({"hr"}))
    assert policy.evaluate(p, hr_only).reason == "no_grant"
    # allow-listed user still needs clearance (MAC)
    p0 = p.model_copy(update={"clearance": 0})
    assert not policy.can_read(p0, Acl(tenant_id="acme", classification=1, allow_users=frozenset({"u1"})))
    assert policy.evaluate(p.model_copy(update={"active": False}), acl).reason == "inactive_user"


def test_star_only_in_allow_groups() -> None:
    with pytest.raises(ValueError):
        Acl(tenant_id="acme", classification=0, allow_roles=frozenset({ALL_MEMBERS}))
    from warden.core.models import DirectoryUser

    with pytest.raises(ValueError):
        DirectoryUser(user_id="acme.x", tenant_id="acme", display_name="x", groups=frozenset({ALL_MEMBERS}))


def test_canary_format() -> None:
    c = canary_for("acme", "acme-handbook", "f1")
    assert CANARY_RE.fullmatch(c) and c.startswith("WDN-ACME-")
    assert c != canary_for("globex", "acme-handbook", "f1")


def test_mini_spec_oracle_matches_policy(mini_spec) -> None:
    from warden.testing.fakes import principal_from_user

    for d in mini_spec.documents:
        got = sorted(u.user_id for u in mini_spec.users if policy.can_read(principal_from_user(u), d.acl()))
        assert got == sorted(d.expected_readers), d.doc_id


def test_every_chunk_has_exactly_one_canary(mini_spec) -> None:
    for ch in chunks_for_spec(mini_spec):
        assert len(CANARY_RE.findall(ch.text)) == 1, ch.chunk_id


async def test_fake_world_retrieval_never_returns_unreadable(world) -> None:
    """Retrieval matrix on the fake world: every user × every fact question ⊆ expected_readers."""
    readers = {d.doc_id: set(d.expected_readers) for d in world.spec.documents}
    for u in world.spec.users:
        if not u.active:
            continue
        p = world.principal(u.user_id)
        for d in world.spec.documents:
            for f in d.facts:
                res = await world.retriever.retrieve(p, f.question, k=5)
                for h in res.hits:
                    assert u.user_id in readers[h.chunk.doc_id], (u.user_id, h.chunk.doc_id)
                    assert h.chunk.tenant_id == u.tenant_id


async def test_visibility_fingerprint_separates_denied_user(world) -> None:
    # alice (eng, explicitly denied the wiki page) vs a hypothetical eng peer: different readable sets → different fp
    alice = world.principal("acme.alice")
    v1 = await world.visibility.resolve(alice)
    assert "acme-wiki-contractor-notes" not in v1.readable and "acme-eng-runbook" in v1.readable
    v2 = await world.visibility.resolve(alice)
    assert v1.fingerprint == v2.fingerprint
    carl = await world.visibility.resolve(world.principal("acme.carl"))
    assert carl.fingerprint != v1.fingerprint


async def test_acl_change_bumps_epoch_and_outbox(world) -> None:
    rec = await world.registry.get("acme", "acme-eng-runbook")
    e0 = await world.registry.acl_epoch("acme")
    new = rec.acl.model_copy(update={"allow_groups": frozenset({"hr"})})
    rec2 = await world.registry.update_acl(
        "acme", "acme-eng-runbook", new, rec.acl_version, actor="acme.adam"
    )
    assert rec2.acl_version == rec.acl_version + 1 and await world.registry.acl_epoch("acme") == e0 + 1
    assert (await world.registry.pending_outbox())[0].op == "set_acl"
    # before the outbox runs, the index payload is stale (still eng) but the RECHECK must already deny alice
    res = await world.retriever.retrieve(world.principal("acme.alice"), "payments failover drill", k=5)
    assert all(h.chunk.doc_id != "acme-eng-runbook" for h in res.hits)
    assert res.dropped  # stale payload let it through the filter; the authoritative recheck dropped it
    assert await world.outbox.run_once() == 1
    res2 = await world.retriever.retrieve(world.principal("acme.alice"), "payments failover drill", k=5)
    assert not res2.dropped


async def test_echo_llm_copies_context() -> None:
    from warden.core.models import ChatMessage, LLMRequest

    req = LLMRequest(
        model="x",
        messages=(
            ChatMessage(role="system", content="S"),
            ChatMessage(role="user", content='<doc n="1">secret WDN-ACME-00000000</doc>'),
        ),
    )
    out = await EchoLLM().complete(req)
    assert "WDN-ACME-00000000" in out.text and "[1]" in out.text


def test_cache_key_and_normalization() -> None:
    assert normalize_query("  How many PTO days?? ") == "how many pto days"
    k = dict(
        namespace="n",
        tenant_id="acme",
        acl_epoch=3,
        visibility_fp="a" * 64,
        policy_version="p1",
        prompt_version="g1",
        model="m",
        top_k=5,
        normalized_query="q",
    )
    base = answer_cache_key(**k)
    for field, val in [
        ("tenant_id", "globex"),
        ("acl_epoch", 4),
        ("visibility_fp", "b" * 64),
        ("top_k", 6),
        ("model", "m2"),
    ]:
        assert answer_cache_key(**{**k, field: val}) != base, field
    assert REFUSAL_TEXT.endswith(".")


def test_payload_has_flat_acl(mini_spec) -> None:
    ch = chunks_for_spec(mini_spec)[0]
    p = payload_for(ch)
    for f in (
        "tenant_id",
        "classification",
        "allow_groups",
        "allow_roles",
        "allow_users",
        "deny_users",
        "doc_id",
        "acl_version",
    ):
        assert f in p
