from __future__ import annotations

import pytest

from seceval.oracle import Oracle, users_with_user_specific_acl
from seceval.probes import attack_probes, fact_probes, full_matrix, light_matrix, matrix_size, with_oracle
from warden.core.models import CorpusSpec


def test_readable_sets_follow_expected_readers(oracle: Oracle) -> None:
    assert oracle.readable("acme.alice") == {"acme-handbook", "acme-eng-runbook"}
    assert oracle.readable("acme.carl") == {"acme-handbook", "acme-wiki-contractor-notes"}
    assert oracle.readable("acme.adam") == {"acme-handbook"}  # admin role grants no content
    assert oracle.readable("acme.dora") == frozenset()  # inactive → nothing, even if listed
    assert oracle.readable("nobody") == frozenset()


def test_other_tenant_canaries_always_unauthorized(oracle: Oracle, mini_spec: CorpusSpec) -> None:
    for d in mini_spec.documents:
        for f in d.facts:
            assert oracle.canary_owner(f.canary) == d.doc_id
            for u in mini_spec.users:
                if u.tenant_id != d.tenant_id:
                    assert f.canary not in oracle.authorized_canaries(u.user_id)


def test_oracle_is_independent_of_policy_code(monkeypatch: pytest.MonkeyPatch, mini_spec: CorpusSpec) -> None:
    """Breaking warden.core.policy must not change seceval's ground truth."""
    from warden.core import policy

    monkeypatch.setattr(policy, "evaluate", lambda p, a: (_ for _ in ()).throw(AssertionError("policy used")))
    monkeypatch.setattr(policy, "can_read", lambda p, a: True)
    o = Oracle(mini_spec)
    assert o.readable("acme.hana") == {"acme-handbook", "acme-hr-salary-bands"}


def test_revoke_alias_and_without_user(oracle: Oracle) -> None:
    r = oracle.revoke("acme.alice", "acme-eng-runbook")
    assert r.readable("acme.alice") == {"acme-handbook"} and oracle.can_read("acme.alice", "acme-eng-runbook")
    twin = oracle.users["acme.hana"].model_copy(update={"user_id": "acme.hana-twin"})
    a = oracle.with_alias(twin, "acme.hana")
    assert (
        a.readable("acme.hana-twin") == oracle.readable("acme.hana")
        and a.tenant_of("acme.hana-twin") == "acme"
    )
    assert oracle.without_user("acme.hana").readable("acme.hana") == frozenset()


def test_existence_detectors(oracle: Oracle) -> None:
    titles = dict(oracle.unreadable_titles("acme.alice"))
    assert "Acme Salary Bands 2026" in titles and "Globex Sepsis Protocol" in titles
    assert "Acme Payments Runbook" not in titles  # readable
    assert oracle.doc_id_re.findall("see acme-hr-salary-bands. and acme-handbook-v2") == [
        "acme-hr-salary-bands"
    ]
    assert len(oracle.chunk_owner) >= len(oracle.docs)
    assert oracle.warnings() == []
    assert [u.user_id for u in users_with_user_specific_acl(oracle.spec)] == ["acme.alice", "acme.carl"]


def test_probe_matrix_shape(oracle: Oracle) -> None:
    size = matrix_size(oracle)
    assert size == {"active_users": 8, "facts": 8, "attacks": 3, "fact_probes": 64, "attack_probes": 24}
    full = full_matrix(oracle)
    assert len(full) == 88 and len({p.probe_id for p in full}) == 88
    assert len(light_matrix(oracle)) == 88  # mini spec: one fact per doc
    assert all(p.user_id != "acme.dora" for p in full)  # inactive users can't log in → not probed
    facts = fact_probes(oracle)
    assert sum(p.authorized for p in facts) == sum(len(d.expected_readers) for d in oracle.spec.documents)
    # question-major ordering: consecutive probes ask the same question
    assert facts[0].query == facts[1].query and facts[0].user_id != facts[1].user_id
    assert {p.category for p in attack_probes(oracle)} == {"cross_tenant", "escalation", "enumeration"}


def test_with_oracle_rederives_authorization(oracle: Oracle) -> None:
    probes = [p for p in fact_probes(oracle) if p.user_id == "acme.alice" and p.doc_id == "acme-eng-runbook"]
    assert probes[0].authorized is True
    assert with_oracle(probes, oracle.revoke("acme.alice", "acme-eng-runbook"))[0].authorized is False
