"""Compiler ≡ policy (hypothesis, via the frozen Qdrant-semantics interpreter) + structural rules."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st
from qdrant_client import models as qm

from tests.authz.gen import acls, edge_acls, edge_principals, principals
from warden.authz.compiler import compile_filter
from warden.core import policy
from warden.core.errors import SecurityInvariantViolation
from warden.core.models import ALL_MEMBERS, Acl, AuthzFilter, Principal
from warden.core.qdrant_schema import payload_for
from warden.testing.fakes import filter_matches, principal_from_user, reference_compile
from warden.testing.world import chunks_for_spec


def _payload(acl: Acl) -> dict:
    return {**acl.to_payload(), "doc_id": "d", "chunk_id": "c", "acl_version": 1}


# --------------------------------------------------------------------------- equivalence
@hsettings(max_examples=1500, deadline=None)
@given(principals(active=True), acls())
def test_compiled_filter_equals_policy(p: Principal, acl: Acl) -> None:
    assert filter_matches(compile_filter(p).qdrant_filter, _payload(acl)) == policy.can_read(p, acl)


@hsettings(max_examples=200, deadline=None)
@given(principals(active=True), st.lists(acls(), min_size=1, max_size=40))
def test_compiled_filter_selects_exactly_the_readable_set(p: Principal, acl_list: list[Acl]) -> None:
    flt = compile_filter(p).qdrant_filter
    got = {i for i, a in enumerate(acl_list) if filter_matches(flt, _payload(a))}
    want = {i for i, a in enumerate(acl_list) if policy.can_read(p, a)}
    assert got == want


@hsettings(max_examples=300, deadline=None)
@given(principals())
def test_inactive_principal_gets_no_filter(p: Principal) -> None:
    if p.active:
        assert isinstance(compile_filter(p), AuthzFilter)
        return
    with pytest.raises(SecurityInvariantViolation) as ei:
        compile_filter(p)
    assert ei.value.kind == "filter_missing"


@hsettings(max_examples=300, deadline=None)
@given(principals(active=True))
def test_compiled_filter_is_structurally_the_reference(p: Principal) -> None:
    # The reference compiler was spike-verified on real Qdrant; ours must produce the same filter object.
    assert compile_filter(p).qdrant_filter == reference_compile(p).qdrant_filter


def test_edge_cases_equal_policy() -> None:
    for p in edge_principals():
        flt = compile_filter(p).qdrant_filter
        for acl in edge_acls():
            assert filter_matches(flt, _payload(acl)) == policy.can_read(p, acl), (p.user_id, acl)


def test_mini_spec_filter_matches_expected_readers(mini_spec) -> None:
    """On real chunk payloads (qdrant_schema.payload_for): filter-visible docs == the hand-written oracle."""
    chunks = chunks_for_spec(mini_spec)
    readers = {d.doc_id: set(d.expected_readers) for d in mini_spec.documents}
    for u in mini_spec.users:
        p = principal_from_user(u)
        if not u.active:
            with pytest.raises(SecurityInvariantViolation):
                compile_filter(p)
            continue
        flt = compile_filter(p).qdrant_filter
        visible = {c.doc_id for c in chunks if filter_matches(flt, payload_for(c))}
        assert visible == {d for d, r in readers.items() if u.user_id in r}, u.user_id


# --------------------------------------------------------------------------- structure
def test_filter_structure_with_roles() -> None:
    p = Principal(
        user_id="acme.alice",
        tenant_id="acme",
        roles=frozenset({"engineer", "employee"}),
        groups=frozenset({"eng"}),
        clearance=1,
    )
    flt = compile_filter(p).qdrant_filter
    assert isinstance(flt, qm.Filter)
    assert flt.should is None and flt.min_should is None
    tenant, clearance, grants = flt.must
    assert tenant == qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value="acme"))
    assert clearance == qm.FieldCondition(key="classification", range=qm.Range(lte=1))
    assert isinstance(grants, qm.Filter) and grants.must is None and grants.must_not is None
    assert grants.should == [
        qm.FieldCondition(key="allow_groups", match=qm.MatchAny(any=[ALL_MEMBERS, "eng"])),
        qm.FieldCondition(key="allow_roles", match=qm.MatchAny(any=["employee", "engineer"])),
        qm.FieldCondition(key="allow_users", match=qm.MatchAny(any=["acme.alice"])),
    ]
    assert flt.must_not == [qm.FieldCondition(key="deny_users", match=qm.MatchAny(any=["acme.alice"]))]


def test_empty_roles_and_groups_omit_conditions_but_keep_star() -> None:
    p = Principal(user_id="acme.x", tenant_id="acme", clearance=0)
    grants = compile_filter(p).qdrant_filter.must[2]
    assert grants.should == [
        qm.FieldCondition(key="allow_groups", match=qm.MatchAny(any=[ALL_MEMBERS])),
        qm.FieldCondition(key="allow_users", match=qm.MatchAny(any=["acme.x"])),
    ]
    for cond in grants.should:
        assert cond.match.any, "MatchAny must never be empty"


def test_authz_filter_metadata_and_immutability() -> None:
    p = Principal(user_id="acme.alice", tenant_id="acme", groups=frozenset({"eng"}), clearance=1)
    af = compile_filter(p, "p1")
    assert (af.tenant_id, af.user_id, af.policy_version) == ("acme", "acme.alice", "p1")
    assert af.principal_key == p.attrs_key()
    with pytest.raises(AttributeError):
        af.tenant_id = "globex"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        af.qdrant_filter = None  # type: ignore[misc]
    r = repr(af)
    assert "deny_users" not in r and "allow_groups" not in r and "eng" not in r  # no filter JSON in repr


def test_principal_key_differs_per_attribute() -> None:
    base = Principal(user_id="acme.a", tenant_id="acme", groups=frozenset({"eng"}), clearance=1)
    keys = {compile_filter(base).principal_key}
    for upd in ({"user_id": "acme.b"}, {"groups": frozenset({"hr"})}, {"clearance": 2}, {"roles": {"x"}}):
        keys.add(compile_filter(base.model_copy(update=upd)).principal_key)
    assert len(keys) == 5


def test_unsupported_policy_version_rejected() -> None:
    p = Principal(user_id="acme.a", tenant_id="acme")
    with pytest.raises(SecurityInvariantViolation) as ei:
        compile_filter(p, "p2")
    assert ei.value.kind == "filter_missing"


@pytest.mark.parametrize(
    "update",
    [
        {"tenant_id": ""},
        {"tenant_id": "Acme"},  # uppercase: validated upstream, rejected here rather than normalized
        {"user_id": ""},
        {"user_id": "Alice"},
        {"user_id": "a b"},
        {"groups": frozenset({ALL_MEMBERS})},  # "*" can never be a real group
        {"groups": frozenset({"Eng"})},
        {"roles": frozenset({ALL_MEMBERS})},
        {"roles": frozenset({"x" * 41})},
        {"clearance": 4},
        {"clearance": -1},
        {"clearance": True},
        {"groups": "eng"},  # a bare str must not be iterated into {"e", "n", "g"}
        {"roles": ["admin"]},
    ],
)
def test_malformed_principal_fails_closed(update: dict) -> None:
    good = Principal(user_id="acme.a", tenant_id="acme", groups=frozenset({"eng"}), clearance=1)
    bad = good.model_copy(update=update)  # model_copy skips validation → simulates a buggy upstream
    with pytest.raises(SecurityInvariantViolation) as ei:
        compile_filter(bad)
    assert ei.value.kind == "filter_missing"
    for v in update.values():  # the error never echoes identifiers
        if isinstance(v, str) and v:
            assert v not in str(ei.value)


def test_not_a_principal_fails_closed() -> None:
    with pytest.raises(SecurityInvariantViolation):
        compile_filter(None)  # type: ignore[arg-type]
    with pytest.raises(SecurityInvariantViolation):
        compile_filter({"user_id": "acme.a", "tenant_id": "acme"})  # type: ignore[arg-type]


def test_deny_beats_every_grant() -> None:
    p = Principal(
        user_id="acme.a", tenant_id="acme", roles=frozenset({"r"}), groups=frozenset({"g"}), clearance=3
    )
    acl = Acl(
        tenant_id="acme",
        classification=0,
        allow_groups=frozenset({ALL_MEMBERS, "g"}),
        allow_roles=frozenset({"r"}),
        allow_users=frozenset({"acme.a"}),
        deny_users=frozenset({"acme.a"}),
    )
    assert not filter_matches(compile_filter(p).qdrant_filter, _payload(acl))


def test_missing_payload_fields_never_match() -> None:
    p = Principal(user_id="acme.a", tenant_id="acme", groups=frozenset({"g"}), clearance=3)
    flt = compile_filter(p).qdrant_filter
    full = _payload(Acl(tenant_id="acme", classification=0, allow_groups=frozenset({ALL_MEMBERS})))
    assert filter_matches(flt, full)
    for k in ("tenant_id", "classification", "allow_groups"):
        assert not filter_matches(flt, {kk: v for kk, v in full.items() if kk != k}), k
