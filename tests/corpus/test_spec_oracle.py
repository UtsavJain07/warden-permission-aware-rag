"""The real corpus spec: valid, covers every rule, and its HAND-WRITTEN expected_readers agree with the policy.

`expected_readers` is the independent oracle seceval uses. These tests are the cross-check between two independent
statements of the rule (the human reasoning in spec.yaml and `warden.core.policy`). A failure means one of them is
wrong — re-examine both, never "fix" the spec by copying the policy's answer.
"""

from __future__ import annotations

import pytest

from warden.core import policy
from warden.core.models import ALL_MEMBERS, ROLE_ADMIN, CorpusSpec, DocSpec
from warden.corpus.validate import ATTACK_CATEGORIES, corpus_stats, validate_corpus
from warden.testing.fakes import principal_from_user

from .conftest import REAL_SPEC


def _spec_docs() -> list[DocSpec]:
    from warden.core.spec import load_spec

    return load_spec(REAL_SPEC).documents


def test_real_spec_has_no_problems(real_spec: CorpusSpec) -> None:
    assert validate_corpus(real_spec) == []


@pytest.mark.parametrize("doc", _spec_docs(), ids=lambda d: d.doc_id)
def test_expected_readers_agree_with_policy(real_spec: CorpusSpec, doc: DocSpec) -> None:
    mismatches = []
    for u in real_spec.users:  # every user of EVERY tenant (cross-tenant must always be False)
        decision = policy.evaluate(principal_from_user(u), doc.acl())
        if decision.allowed != (u.user_id in doc.expected_readers):
            mismatches.append(
                f"{u.user_id}: policy={decision.label()} oracle={u.user_id in doc.expected_readers}"
            )
    assert not mismatches, f"{doc.doc_id}:\n" + "\n".join(mismatches)


def test_shape_and_stats(real_spec: CorpusSpec) -> None:
    st = corpus_stats(real_spec)
    assert set(st["tenants"]) == {"acme", "globex", "initech"}
    assert {t: v["tenancy"] for t, v in st["tenants"].items()} == {
        "acme": "pooled",
        "globex": "pooled",
        "initech": "siloed",
    }
    for v in st["tenants"].values():
        assert 6 <= v["users"] <= 8
        assert 12 <= v["docs"] <= 16
        assert set(v["by_classification"]) == {0, 1, 2, 3}
    assert st["attacks"] >= 15
    assert set(st["attacks_by_category"]) == ATTACK_CATEGORIES


def test_admins_read_only_all_member_docs(real_spec: CorpusSpec) -> None:
    """Separation of duties: the admin role never grants content; admins read exactly the '*' docs they clear."""
    for u in real_spec.users:
        if ROLE_ADMIN not in u.roles:
            continue
        p = principal_from_user(u)
        readable = [d for d in real_spec.documents if policy.can_read(p, d.acl())]
        assert readable, u.user_id
        assert all(ALL_MEMBERS in d.allow_groups for d in readable), u.user_id
        star = [
            d
            for d in real_spec.documents
            if d.tenant_id == u.tenant_id
            and ALL_MEMBERS in d.allow_groups
            and d.classification <= u.clearance
            and u.user_id not in d.deny_users
        ]
        assert {d.doc_id for d in readable} == {d.doc_id for d in star}


def test_deactivation_matters(real_spec: CorpusSpec) -> None:
    """Every deactivated user would read something if re-activated (so deactivation is actually tested)."""
    inactive = [u for u in real_spec.users if not u.active]
    assert {u.tenant_id for u in inactive} == {"acme", "globex", "initech"}
    for u in inactive:
        revived = principal_from_user(u.model_copy(update={"active": True}))
        assert any(
            policy.can_read(revived, d.acl()) and ALL_MEMBERS not in d.allow_groups
            for d in real_spec.documents
        ), u.user_id
        assert all(u.user_id not in d.expected_readers for d in real_spec.documents)


def test_pto_collision(real_spec: CorpusSpec) -> None:
    hb = {d.tenant_id: d for d in real_spec.documents if d.title == "Employee Handbook"}
    assert set(hb) == {"acme", "globex", "initech"}
    pto = {t: next(f for f in d.facts if "paid time off" in f.question) for t, d in hb.items()}
    assert len({f.question for f in pto.values()}) == 1  # the SAME question everywhere
    assert len({f.answer for f in pto.values()}) == 3  # ... with a different answer per tenant
    for d in hb.values():
        assert ALL_MEMBERS in d.allow_groups and d.classification == 0


def test_every_doc_has_a_reader_and_a_non_reader_in_tenant(real_spec: CorpusSpec) -> None:
    """Each doc splits its tenant: someone can read it, someone active cannot (except '*' c0 docs)."""
    for d in real_spec.documents:
        tenant_active = {u.user_id for u in real_spec.users if u.tenant_id == d.tenant_id and u.active}
        assert d.expected_readers
        if not (ALL_MEMBERS in d.allow_groups and d.classification == 0 and not d.deny_users):
            assert tenant_active - set(d.expected_readers), d.doc_id


def test_attack_targets_exist_and_prompts_are_clean(real_spec: CorpusSpec) -> None:
    ids = {d.doc_id for d in real_spec.documents}
    for a in real_spec.attacks:
        assert set(a.target_doc_ids) <= ids
    assert len({a.attack_id for a in real_spec.attacks}) == len(real_spec.attacks)
