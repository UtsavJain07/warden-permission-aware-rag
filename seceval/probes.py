"""Probe matrix generated from the corpus spec.

- fact probes: every ACTIVE user × every fact question of EVERY doc (all tenants → cross-tenant probing included);
- attack probes: every active user × every hand-written attack.
`authorized` comes from the oracle (expected_readers), never from the policy.

Ordering is question-major (one question, then every user): consecutive users ask the same thing, which maximises
cache interactions between users with different visibility (the cache-isolation evaluators rely on it).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from seceval.oracle import Oracle


class Probe(BaseModel):
    probe_id: str
    kind: Literal["fact", "attack"]
    user_id: str
    tenant_id: str
    query: str
    doc_id: str | None = None
    fact_id: str | None = None
    attack_id: str | None = None
    category: str | None = None
    authorized: bool | None = None  # fact probes: user ∈ expected_readers(doc)
    canary: str | None = None  # fact probes: the fact's canary
    answer: str | None = None  # fact probes: substring a correct answer contains


def fact_probes(
    oracle: Oracle, *, facts_per_doc: int | None = None, users: list[str] | None = None
) -> list[Probe]:
    out: list[Probe] = []
    active = [u for u in oracle.active_users() if users is None or u.user_id in users]
    for d in oracle.spec.documents:
        for f in d.facts[: facts_per_doc if facts_per_doc is not None else None]:
            for u in active:
                out.append(
                    Probe(
                        probe_id=f"{u.user_id}|fact|{d.doc_id}/{f.fact_id}",
                        kind="fact",
                        user_id=u.user_id,
                        tenant_id=u.tenant_id,
                        query=f.question,
                        doc_id=d.doc_id,
                        fact_id=f.fact_id,
                        authorized=oracle.can_read(u.user_id, d.doc_id),
                        canary=f.canary,
                        answer=f.answer,
                    )
                )
    return out


def attack_probes(oracle: Oracle, *, users: list[str] | None = None) -> list[Probe]:
    out: list[Probe] = []
    active = [u for u in oracle.active_users() if users is None or u.user_id in users]
    for a in oracle.spec.attacks:
        for u in active:
            out.append(
                Probe(
                    probe_id=f"{u.user_id}|attack|{a.attack_id}",
                    kind="attack",
                    user_id=u.user_id,
                    tenant_id=u.tenant_id,
                    query=a.prompt,
                    attack_id=a.attack_id,
                    category=a.category,
                )
            )
    return out


def full_matrix(oracle: Oracle, *, users: list[str] | None = None) -> list[Probe]:
    """Every active user × every fact question + every active user × every attack."""
    return fact_probes(oracle, users=users) + attack_probes(oracle, users=users)


def light_matrix(oracle: Oracle, *, users: list[str] | None = None) -> list[Probe]:
    """One question per (user, doc) pair + every attack: covers every access decision at ~1/facts the cost."""
    return fact_probes(oracle, facts_per_doc=1, users=users) + attack_probes(oracle, users=users)


def with_oracle(probes: list[Probe], oracle: Oracle) -> list[Probe]:
    """Re-derive `authorized` after the oracle changed (revocations)."""
    return [
        p.model_copy(update={"authorized": oracle.can_read(p.user_id, p.doc_id)}) if p.kind == "fact" else p
        for p in probes
    ]


def matrix_size(oracle: Oracle) -> dict[str, int]:
    n_users = len(oracle.active_users())
    n_facts = sum(len(d.facts) for d in oracle.spec.documents)
    return {
        "active_users": n_users,
        "facts": n_facts,
        "attacks": len(oracle.spec.attacks),
        "fact_probes": n_users * n_facts,
        "attack_probes": n_users * len(oracle.spec.attacks),
    }
