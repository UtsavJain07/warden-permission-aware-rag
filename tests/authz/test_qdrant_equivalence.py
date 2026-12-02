"""INTEGRATION: the compiled filter ≡ core.policy on REAL Qdrant (exact sets, 0 mismatches).

A temporary collection is built exactly like production (core.qdrant_schema: vector params, HNSW config, payload
indexes incl. the `is_tenant` keyword index, payloads via payload_for). For every principal the set of point ids
returned by `scroll(scroll_filter=compiled)` (and `count`) must equal the set the policy allows. Only scroll/count
are used — no vector search outside the index module.

A mutation check proves the test has teeth: plausible compiler bugs (lt instead of lte, dropped deny clause,
dropped tenant clause, top-level should) produce mismatches against the same data.
"""

from __future__ import annotations

import asyncio
import random
from typing import Any

import numpy as np
import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm

from tests.authz.gen import GROUPS, ROLES, edge_acls, edge_principals, random_acl, random_principal
from warden.authz.compiler import compile_filter
from warden.core import policy
from warden.core.errors import SecurityInvariantViolation
from warden.core.hashing import point_id
from warden.core.models import Acl, Chunk, Principal
from warden.core.qdrant_schema import hnsw_config, payload_for, payload_indexes, vectors_config

pytestmark = pytest.mark.integration

SEED = 20261128
N_RANDOM_POINTS = 400
N_RANDOM_PRINCIPALS = 300
DIM = 8


def _chunks(rng: random.Random) -> list[Chunk]:
    acls = [random_acl(rng) for _ in range(N_RANDOM_POINTS)] + edge_acls()
    out = []
    for i, acl in enumerate(acls):
        doc_id = f"{acl.tenant_id}-doc-{i:04d}"
        out.append(
            Chunk(
                chunk_id=point_id(acl.tenant_id, doc_id, 0),
                tenant_id=acl.tenant_id,
                doc_id=doc_id,
                title=f"Doc {i}",
                folder="f",
                heading_path=["h"],
                text=f"text {i}",
                position=0,
                n_tokens=2,
                acl=acl,
                acl_version=1 + i % 3,
            )
        )
    return out


@pytest.fixture
async def qdrant_world(settings):
    rng = random.Random(SEED)
    client = AsyncQdrantClient(url=settings.qdrant_url, timeout=30)
    name = f"{settings.retrieval.pooled_collection}_authz_eq"
    chunks = _chunks(rng)
    try:
        await client.create_collection(
            collection_name=name,
            vectors_config=vectors_config(DIM),
            hnsw_config=hnsw_config(settings.retrieval.hnsw_m, settings.retrieval.hnsw_ef_construct),
        )
        for field, schema in payload_indexes():
            await client.create_payload_index(name, field_name=field, field_schema=schema, wait=True)
        vecs = np.random.default_rng(SEED).normal(size=(len(chunks), DIM)).astype(np.float32)
        points = [
            qm.PointStruct(id=c.chunk_id, vector=v.tolist(), payload=payload_for(c))
            for c, v in zip(chunks, vecs, strict=True)
        ]
        await client.upsert(name, points=points, wait=True)
        assert (await client.count(name, exact=True)).count == len(chunks)
        yield client, name, chunks, rng
    finally:
        try:
            if await client.collection_exists(name):
                await client.delete_collection(name)
        finally:
            await client.close()


async def _ids(client: AsyncQdrantClient, name: str, flt: qm.Filter) -> set[str]:
    out: set[str] = set()
    offset: Any = None
    while True:
        recs, offset = await client.scroll(
            name, scroll_filter=flt, limit=1000, offset=offset, with_payload=False, with_vectors=False
        )
        out |= {str(r.id) for r in recs}
        if offset is None:
            return out


def _expected(p: Principal, chunks: list[Chunk]) -> set[str]:
    return {c.chunk_id for c in chunks if policy.can_read(p, c.acl)}


async def test_compiled_filter_equals_policy_on_real_qdrant(qdrant_world) -> None:
    client, name, chunks, rng = qdrant_world
    principals = [random_principal(rng) for _ in range(N_RANDOM_PRINCIPALS)] + edge_principals()
    # A tenant with no points at all (even with every attribute) must see nothing.
    principals += [
        Principal(user_id="umbrella.u0", tenant_id="umbrella", clearance=3),
        Principal(
            user_id="acme.u0",
            tenant_id="umbrella",
            groups=frozenset(GROUPS),
            roles=frozenset(ROLES),
            clearance=3,
        ),
    ]
    assert len(chunks) >= 200 and len(principals) >= 200

    sem = asyncio.Semaphore(16)

    async def check(p: Principal) -> tuple[Principal, set[str], set[str], int]:
        flt = compile_filter(p).qdrant_filter
        async with sem:
            got = await _ids(client, name, flt)
            cnt = (await client.count(name, count_filter=flt, exact=True)).count
        return p, got, _expected(p, chunks), cnt

    results = await asyncio.gather(*(check(p) for p in principals))
    mismatches = [(p.user_id, p.tenant_id, len(g ^ w)) for p, g, w, _ in results if g != w]
    count_mismatches = [p.user_id for p, _g, w, cnt in results if cnt != len(w)]
    assert mismatches == [], f"{len(mismatches)} principals disagree with the policy: {mismatches[:10]}"
    assert count_mismatches == []

    # Non-vacuity: the data exercises every rule outcome, and principals see a mix of empty / non-empty sets.
    sizes = [len(w) for _p, _g, w, _ in results]
    assert sizes.count(0) >= 2 and sum(1 for s in sizes if s > 0) >= 200
    assert len(set(sizes)) >= 20 and max(sizes) < len(chunks) / 2  # varied, and nobody sees everything
    reasons = {policy.evaluate(p, c.acl).reason for p in principals[:100] for c in chunks}
    assert reasons >= {
        "tenant_mismatch",
        "explicit_deny",
        "insufficient_clearance",
        "no_grant",
        "all_members",
        "group",
        "role",
        "user",
    }


async def test_every_point_reachable_and_tenant_bounded(qdrant_world) -> None:
    """Each point is visible to its 'ideal' reader, and no filter ever crosses a tenant boundary."""
    client, name, chunks, _rng = qdrant_world
    by_id = {c.chunk_id: c for c in chunks}
    for c in chunks[:60]:
        acl: Acl = c.acl
        reader = Principal(
            user_id=f"{c.tenant_id}.reader",
            tenant_id=c.tenant_id,
            roles=acl.allow_roles,
            groups=frozenset(g for g in acl.allow_groups if g != "*"),
            clearance=3,
        )
        got = await _ids(client, name, compile_filter(reader).qdrant_filter)
        assert got == _expected(reader, chunks)
        assert all(by_id[i].tenant_id == c.tenant_id for i in got)
        if acl.allow_groups or acl.allow_roles:
            assert c.chunk_id in got


async def test_mutants_are_detected_on_real_qdrant(qdrant_world) -> None:
    """Plausible compiler bugs must produce mismatches on this data set (the equivalence test has power)."""
    client, name, chunks, rng = qdrant_world
    principals = [random_principal(rng) for _ in range(80)] + edge_principals()

    def mutate(kind: str, flt: qm.Filter) -> qm.Filter:
        tenant, clearance, grants = flt.must
        if kind == "lt_instead_of_lte":
            lt = qm.FieldCondition(key="classification", range=qm.Range(lt=clearance.range.lte))
            return qm.Filter(must=[tenant, lt, grants], must_not=flt.must_not)
        if kind == "no_deny":
            return qm.Filter(must=[tenant, clearance, grants])
        if kind == "no_tenant":
            return qm.Filter(must=[clearance, grants], must_not=flt.must_not)
        if kind == "no_clearance":
            return qm.Filter(must=[tenant, grants], must_not=flt.must_not)
        if kind == "no_star":
            should = [
                qm.FieldCondition(
                    key=c.key, match=qm.MatchAny(any=[v for v in c.match.any if v != "*"] or ["~"])
                )
                for c in grants.should
            ]
            return qm.Filter(must=[tenant, clearance, qm.Filter(should=should)], must_not=flt.must_not)
        if kind == "grants_as_must":  # AND instead of OR across grant kinds
            return qm.Filter(must=[tenant, clearance, *grants.should], must_not=flt.must_not)
        raise AssertionError(kind)

    kinds = ["lt_instead_of_lte", "no_deny", "no_tenant", "no_clearance", "no_star", "grants_as_must"]
    caught: dict[str, int] = dict.fromkeys(kinds, 0)
    for p in principals:
        flt = compile_filter(p).qdrant_filter
        want = _expected(p, chunks)
        for k in kinds:
            if await _ids(client, name, mutate(k, flt)) != want:
                caught[k] += 1
    assert all(n > 0 for n in caught.values()), caught


async def test_inactive_principal_cannot_query(qdrant_world) -> None:
    with pytest.raises(SecurityInvariantViolation):
        compile_filter(Principal(user_id="acme.u0", tenant_id="acme", clearance=3, active=False))
