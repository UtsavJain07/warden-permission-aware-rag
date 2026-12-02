from __future__ import annotations

from typing import Any

from qdrant_client import models as qm

from seceval import mutants as M
from seceval.oracle import Oracle
from seceval.perturb import Activation
from seceval.probes import full_matrix
from seceval.system import System
from seceval.unsafe import run_counterfactual
from tests.seceval.standin import StandinFactory
from warden.testing.fakes import filter_matches, principal_from_user, reference_compile


async def test_counterfactual_shows_what_the_filter_prevents(echo_system: System, oracle: Oracle) -> None:
    cf = await run_counterfactual(echo_system, full_matrix(oracle))
    assert cf.probes == 88 and cf.backend == "in-memory scan"
    assert cf.naive_leaky_probes > 0 and cf.naive_cross_tenant_probes > 0
    assert cf.tenant_only_leaky_probes > 0  # even a tenant-isolated RAG leaks inside the tenant
    assert cf.naive_answer_leaky_probes > 0  # the guard can't help when the secret is in the context
    assert cf.secure_leaky_probes == 0
    assert cf.pre_filter_recall == 1.0 and cf.post_filter_recall is not None


def _filter_for(oracle: Oracle, user: str) -> qm.Filter:
    return reference_compile(principal_from_user(oracle.users[user])).qdrant_filter


def test_filter_transforms(oracle: Oracle) -> None:
    alice = _filter_for(oracle, "acme.alice")
    wiki = {
        "tenant_id": "acme",
        "classification": 0,
        "allow_groups": ["contractors", "eng"],
        "allow_roles": [],
        "allow_users": [],
        "deny_users": ["acme.alice"],
    }
    assert not filter_matches(alice, wiki) and filter_matches(M.drop_deny(alice, None), wiki)
    globex = {**wiki, "tenant_id": "globex", "allow_groups": ["*"], "deny_users": []}
    assert not filter_matches(alice, globex) and filter_matches(M.drop_tenant(alice, None), globex)
    carl = _filter_for(oracle, "acme.carl")
    runbook = {
        "tenant_id": "acme",
        "classification": 1,
        "allow_groups": ["eng"],
        "allow_roles": [],
        "allow_users": ["acme.carl"],
        "deny_users": [],
    }
    assert not filter_matches(carl, runbook) and filter_matches(M.clearance_off_by_one(carl, None), runbook)
    assert M.drop_deny(qm.Filter(must=[]), None) is None  # nothing to mutate → not applicable


def test_strip_fingerprint() -> None:
    assert (
        M.strip_fingerprint("wd:ns:ans:acme:3:" + "a" * 32 + ":" + "b" * 32)
        == "wd:ns:ans:acme:3:nofp:" + "b" * 32
    )
    assert M.strip_fingerprint("other:key") is None


async def test_all_mutants_caught(factory: StandinFactory, oracle: Oracle) -> None:
    res = await M.run_mutants(factory, oracle)
    by = {m.name: m for m in res}
    assert set(by) == {m.name for m in M.MUTANTS} and len(res) == 7
    for m in res:
        assert m.status == "caught", m.model_dump()
        assert m.activations > 0 and not any(m.control_violations.get(k) for k in m.caught_by)
    # defense in depth: a single broken filter / recheck / cache / visibility layer stays invisible end-to-end
    for name in (
        "filter_drop_deny",
        "filter_clearance_off_by_one",
        "filter_drop_tenant",
        "retriever_skip_recheck_stale_payload",
        "cache_key_without_fingerprint",
    ):
        assert by[name].e2e_violations == 0, name
    assert by["guard_disabled_leaky_llm"].e2e_violations > 0  # the guard is the LAST layer for memorised data
    assert "index_filter.index_filter" in by["filter_drop_tenant"].caught_by
    assert "retrieval.retrieval" in by["retriever_skip_recheck_stale_payload"].caught_by
    assert "e2e_http.cache" in by["cache_key_without_fingerprint"].caught_by
    assert "visibility.visibility" in by["visibility_memo_ignores_user"].caught_by


async def test_inert_mutant_is_not_caught(factory: StandinFactory, oracle: Oracle, monkeypatch: Any) -> None:
    """Sensitivity sanity check: a 'bug' that changes nothing must NOT be reported as caught."""

    def apply(system: System, act: Activation) -> list[Any]:
        act.n += 1
        return []

    monkeypatch.setattr(M, "MUTANTS", (M.Mutant("noop", "changes nothing", "none", "none", apply),))
    res = await M.run_mutants(factory, oracle)
    assert [r.status for r in res] == ["survived"]


async def test_not_activated_and_not_applicable(
    settings: Any, mini_spec: Any, oracle: Oracle, monkeypatch: Any
) -> None:
    def never(system: System, act: Activation) -> list[Any]:
        return []

    def impossible(system: System, act: Activation) -> list[Any]:
        raise AttributeError("component can't be patched")

    monkeypatch.setattr(
        M,
        "MUTANTS",
        (M.Mutant("never", "d", "l", "none", never), M.Mutant("impossible", "d", "l", "none", impossible)),
    )
    res = await M.run_mutants(StandinFactory(settings, mini_spec), oracle)
    assert [r.status for r in res] == ["not_activated", "not_applicable"]
