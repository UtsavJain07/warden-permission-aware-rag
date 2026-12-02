"""Integration tests on the REAL Qdrant (:6343). Collections are unique per test (settings fixture) and dropped.

Covered: collection layout from core.qdrant_schema, pooled + siloed routing, tenant isolation (even for a
maximally-permissive principal), the filter honoured exactly (== policy), set_payload / delete scoped by tenant+doc,
outbox + reconcile drift repair, the retriever's recheck dropping a stale-payload hit, and an end-to-end run with
the real fastembed model.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm

from tests.registry.helpers import make_acl
from warden.core import policy as core_policy
from warden.core.config import Settings
from warden.core.errors import RetrievalError
from warden.core.hashing import point_id
from warden.core.models import Chunk, CorpusSpec, Principal
from warden.core.qdrant_schema import doc_selector
from warden.registry.outbox import DefaultOutboxProcessor
from warden.registry.sqlite_registry import SqliteRegistry
from warden.retrieval.embedder import FastEmbedEmbedder
from warden.retrieval.qdrant_index import QdrantIndex
from warden.retrieval.secure_retriever import DefaultSecureRetriever
from warden.testing.fakes import FakePolicyEngine, reference_compile
from warden.testing.world import FakeWorld

pytestmark = pytest.mark.integration

TENANTS = ("acme", "globex", "initech")
RUNBOOK_Q = "What is the payments failover drill called?"


def _permissive(spec: CorpusSpec, tenant: str) -> Principal:
    """Every group / role that exists anywhere in the spec, max clearance (tests may build principals)."""
    groups = {g for u in spec.users for g in u.groups} | {g for d in spec.documents for g in d.allow_groups}
    roles = {r for u in spec.users for r in u.roles} | {r for d in spec.documents for r in d.allow_roles}
    groups.discard("*")
    return Principal(
        user_id=f"{tenant}.root",
        tenant_id=tenant,
        roles=frozenset(roles),
        groups=frozenset(groups),
        clearance=3,
    )


async def _scroll_all(raw: AsyncQdrantClient, name: str, flt: qm.Filter | None = None) -> list[dict]:
    out, offset = [], None
    while True:
        pts, offset = await raw.scroll(name, scroll_filter=flt, limit=256, offset=offset, with_payload=True)
        out += [p.payload for p in pts]
        if offset is None:
            return out


def _ghost(tenant: str, doc: str, pos: int = 0, groups: tuple[str, ...] = ("*",)) -> Chunk:
    return Chunk(
        chunk_id=point_id(tenant, doc, pos),
        tenant_id=tenant,
        doc_id=doc,
        title=f"{doc} title",
        folder="misc",
        text=f"{doc} body {pos}",
        position=pos,
        n_tokens=3,
        acl=make_acl(tenant, 0, groups=groups),
    )


def _unit(dim: int = 384, i: int = 0) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[i] = 1.0
    return v


async def test_collections_follow_qdrant_schema(
    loaded: QdrantIndex, raw: AsyncQdrantClient, settings: Settings, mini_spec: CorpusSpec
) -> None:
    for name in (settings.retrieval.pooled_collection, settings.silo_collection("initech")):
        info = await raw.get_collection(name)
        assert info.config.params.vectors.size == 384
        assert info.config.params.vectors.distance == qm.Distance.COSINE
        assert info.config.hnsw_config.m == 16 and info.config.hnsw_config.ef_construct == 128
        schema = info.payload_schema
        assert {
            "tenant_id",
            "classification",
            "allow_groups",
            "allow_roles",
            "allow_users",
            "deny_users",
            "doc_id",
        } <= set(schema)
        assert schema["tenant_id"].params.is_tenant is True
        assert schema["classification"].data_type == qm.PayloadSchemaType.INTEGER
    await loaded.ensure_collections(mini_spec.tenants)  # idempotent
    assert await loaded.healthy() is True


async def test_pooled_and_siloed_routing(
    loaded: QdrantIndex, raw: AsyncQdrantClient, settings: Settings, world: FakeWorld
) -> None:
    pooled = await _scroll_all(raw, settings.retrieval.pooled_collection)
    silo = await _scroll_all(raw, settings.silo_collection("initech"))
    assert {p["tenant_id"] for p in pooled} == {"acme", "globex"}
    assert {p["tenant_id"] for p in silo} == {"initech"}
    for t in TENANTS:
        assert await loaded.count(t) == sum(1 for c in world.chunks if c.tenant_id == t)
    assert await loaded.count() == len(world.chunks)
    assert not await raw.collection_exists(settings.silo_collection("acme"))


async def test_filter_is_honoured_exactly(loaded: QdrantIndex, world: FakeWorld) -> None:
    """For every user: the set of chunks Qdrant returns (k ≫ corpus) == the set the policy allows."""
    q = (await world.embedder.embed(["employee policy"], "query"))[0]
    for u in world.spec.users:
        if not u.active:
            continue
        p = world.principal(u.user_id)
        hits = await loaded.search(q, reference_compile(p), 100)
        got = {h.chunk.chunk_id for h in hits}
        want = {c.chunk_id for c in world.chunks if core_policy.can_read(p, c.acl)}
        oracle = {
            c.chunk_id
            for c in world.chunks
            for d in world.spec.documents
            if d.doc_id == c.doc_id and u.user_id in d.expected_readers
        }
        assert got == want == oracle, u.user_id
        assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


async def test_pooled_search_never_crosses_tenants(
    loaded: QdrantIndex, world: FakeWorld, mini_spec: CorpusSpec
) -> None:
    vecs = await world.embedder.embed([c.embed_text() for c in world.chunks], "passage")
    for tenant in TENANTS:
        authz = reference_compile(_permissive(mini_spec, tenant))
        own = {c.chunk_id for c in world.chunks if c.tenant_id == tenant}
        for c, v in zip(world.chunks, vecs, strict=True):
            hits = await loaded.search(v, authz, 50)
            assert hits, tenant
            assert {h.chunk.tenant_id for h in hits} == {tenant}, (tenant, c.chunk_id)
            assert {h.chunk.chunk_id for h in hits} <= own
            if c.tenant_id != tenant:
                assert c.chunk_id not in {h.chunk.chunk_id for h in hits}


async def test_search_returns_the_exact_chunk(loaded: QdrantIndex, world: FakeWorld) -> None:
    runbook = next(c for c in world.chunks if c.doc_id == "acme-eng-runbook")
    v = (await world.embedder.embed([runbook.embed_text()], "passage"))[0]
    hits = await loaded.search(v, reference_compile(world.principal("acme.alice")), 3)
    assert hits[0].chunk == runbook and hits[0].score == pytest.approx(1.0, abs=1e-4)


async def test_set_payload_and_delete_are_scoped_by_tenant_and_doc(
    qindex: QdrantIndex, raw: AsyncQdrantClient, settings: Settings
) -> None:
    pooled = settings.retrieval.pooled_collection
    for t in ("acme", "globex"):
        chunks = [_ghost(t, "shared-doc", 0), _ghost(t, "shared-doc", 1), _ghost(t, "other-doc", 0)]
        await qindex.upsert_chunks(t, chunks, np.stack([_unit(i=i) for i in range(3)]))

    new = make_acl("acme", 2, groups=("hr",), deny=("acme.alice",))
    assert await qindex.set_acl_payload("acme", "shared-doc", new, 7) == 2
    assert await qindex.doc_acl_versions("acme") == {"shared-doc": {7}, "other-doc": {1}}
    assert await qindex.doc_acl_versions("globex") == {"shared-doc": {1}, "other-doc": {1}}
    for p in await _scroll_all(raw, pooled, doc_selector("acme", "shared-doc")):
        assert {k: p[k] for k in new.to_payload()} == new.to_payload() and p["acl_version"] == 7
        assert p["text"].startswith("shared-doc body")  # content untouched
    for p in await _scroll_all(raw, pooled, doc_selector("globex", "shared-doc")):
        assert p["allow_groups"] == ["*"] and p["classification"] == 0

    assert await qindex.set_acl_payload("acme", "no-such-doc", new, 2) == 0
    assert await qindex.delete_doc("acme", "shared-doc") == 2
    assert await qindex.delete_doc("acme", "shared-doc") == 0
    assert await qindex.doc_acl_versions("acme") == {"other-doc": {1}}
    assert len(await _scroll_all(raw, pooled, doc_selector("globex", "shared-doc"))) == 2
    assert await qindex.count("globex") == 3 and await qindex.count("acme") == 1


async def test_upsert_is_idempotent_by_point_id(qindex: QdrantIndex) -> None:
    chunks = [_ghost("acme", "d1", 0), _ghost("acme", "d1", 1)]
    vecs = np.stack([_unit(i=0), _unit(i=1)])
    await qindex.upsert_chunks("acme", chunks, vecs)
    await qindex.upsert_chunks("acme", chunks, vecs)
    assert await qindex.count("acme") == 2


async def test_errors_are_leak_free_on_a_real_server(
    settings: Settings, mini_spec: CorpusSpec, world: FakeWorld, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    names = [settings.retrieval.pooled_collection, settings.silo_collection("initech")]
    authz = reference_compile(world.principal("acme.alice"))
    # 1) collections were never created (404 from Qdrant names the collection — it must not leak)
    idx = QdrantIndex(settings, mini_spec.tenants)
    try:
        with pytest.raises(RetrievalError) as ei:
            await idx.search(_unit(), authz, 5)
        assert str(ei.value) == "index unavailable"
        assert await idx.count("acme") == 0 and await idx.doc_acl_versions("acme") == {}
    finally:
        await idx.aclose()
    # 2) server unreachable
    down = QdrantIndex(settings.model_copy(update={"qdrant_url": "http://127.0.0.1:6399"}), mini_spec.tenants)
    try:
        assert await down.healthy() is False
        for coro in (down.search(_unit(), authz, 5), down.ensure_collections(mini_spec.tenants)):
            with pytest.raises(RetrievalError) as ei:
                await coro
            assert str(ei.value) == "index unavailable"
    finally:
        await down.aclose()
    # our own log lines (httpx's INFO request logs DO contain URLs with collection names: the app's logging
    # config must keep httpx/httpcore at WARNING)
    ours = "\n".join(r.getMessage() for r in caplog.records if r.name.startswith("warden"))
    assert "vector index" in ours
    for secret in (*names, "acme", "initech", "tenant_id"):
        assert secret not in ours, secret


async def test_outbox_and_reconcile_on_real_qdrant(
    loaded: QdrantIndex,
    raw: AsyncQdrantClient,
    settings: Settings,
    world: FakeWorld,
    sql_registry: SqliteRegistry,
) -> None:
    reg = sql_registry
    retriever = DefaultSecureRetriever(world.embedder, FakePolicyEngine(), loaded, reg, settings)
    outbox = DefaultOutboxProcessor(reg, loaded)
    alice, hana = world.principal("acme.alice"), world.principal("acme.hana")
    runbook = point_id("acme", "acme-eng-runbook", 0)

    res = await retriever.retrieve(alice, RUNBOOK_Q, 5)
    assert runbook in {h.chunk.chunk_id for h in res.hits} and res.dropped == []

    # revoke eng → registry commits, index payload is STALE until the outbox runs
    rec = await reg.get("acme", "acme-eng-runbook")
    hr_only = make_acl("acme", 1, groups=("hr",))
    await reg.update_acl("acme", rec.doc_id, hr_only, rec.acl_version, actor="acme.adam")
    assert (await loaded.doc_acl_versions("acme"))["acme-eng-runbook"] == {1}
    stale = await retriever.retrieve(alice, RUNBOOK_Q, 5)
    assert runbook not in {h.chunk.chunk_id for h in stale.hits}
    assert runbook in stale.dropped  # the authoritative recheck caught the stale payload

    assert await outbox.run_once() == 1
    assert (await loaded.doc_acl_versions("acme"))["acme-eng-runbook"] == {2}
    synced = await retriever.retrieve(alice, RUNBOOK_Q, 5)
    assert runbook not in {h.chunk.chunk_id for h in synced.hits} and synced.dropped == []
    granted = await retriever.retrieve(hana, RUNBOOK_Q, 5)
    [h] = [h for h in granted.hits if h.chunk.chunk_id == runbook]
    assert h.chunk.acl == hr_only and h.chunk.acl_version == 2

    # delete → points removed
    n0 = await loaded.count("acme")
    await reg.mark_deleted("acme", "acme-handbook", actor="acme.adam")
    assert await outbox.run_once() == 1
    assert await loaded.count("acme") == n0 - 1
    assert "acme-handbook" not in await loaded.doc_acl_versions("acme")

    # reconcile: tampered payload version + an orphan + a doc the index never got
    pooled = settings.retrieval.pooled_collection
    await raw.set_payload(
        pooled,
        payload={"acl_version": 99, "allow_groups": ["*"]},
        points=doc_selector("acme", "acme-hr-salary-bands"),
    )
    await loaded.upsert_chunks("acme", [_ghost("acme", "acme-ghost")], np.stack([_unit()]))
    await reg.mark_deleted("acme", "acme-wiki-contractor-notes", actor="acme.adam")
    await reg.complete_outbox((await reg.pending_outbox())[0].outbox_id)  # simulate a LOST outbox row
    rep = await outbox.reconcile("acme")
    assert rep["drifted"] == ["acme-hr-salary-bands"]
    assert rep["orphaned"] == ["acme-ghost", "acme-wiki-contractor-notes"]
    assert rep["missing"] == [] and rep["fixed"] == 3 and rep["errors"] == 0
    salary = await reg.get("acme", "acme-hr-salary-bands")
    for p in await _scroll_all(raw, pooled, doc_selector("acme", "acme-hr-salary-bands")):
        assert p["acl_version"] == salary.acl_version and p["allow_groups"] == ["hr"]
    assert set(await loaded.doc_acl_versions("acme")) == {"acme-eng-runbook", "acme-hr-salary-bands"}
    assert (await outbox.reconcile("acme"))["fixed"] == 0
    # other tenants untouched by acme's reconcile
    assert await loaded.count("globex") == sum(1 for c in world.chunks if c.tenant_id == "globex")


async def test_end_to_end_with_fastembed(
    qindex: QdrantIndex,
    fastembed: FastEmbedEmbedder,
    settings: Settings,
    world: FakeWorld,
    sql_registry: SqliteRegistry,
) -> None:
    for t in TENANTS:
        chunks = [c for c in world.chunks if c.tenant_id == t]
        await qindex.upsert_chunks(
            t, chunks, await fastembed.embed([c.embed_text() for c in chunks], "passage")
        )
    r = DefaultSecureRetriever(fastembed, FakePolicyEngine(), qindex, sql_registry, settings)

    res = await r.retrieve(world.principal("acme.alice"), RUNBOOK_Q, 5)
    assert res.hits[0].chunk.doc_id == "acme-eng-runbook"
    assert (res.tenancy, res.collection) == ("pooled", settings.retrieval.pooled_collection)
    res = await r.retrieve(
        world.principal("initech.ivan"), "What is the daily trading limit for the rates desk?", 5
    )
    assert res.hits[0].chunk.doc_id == "initech-trading-limits"
    assert (res.tenancy, res.collection) == ("siloed", settings.silo_collection("initech"))
    # PTO collision: each tenant's user gets ONLY their own handbook
    for uid, want in [
        ("acme.alice", "acme-handbook"),
        ("globex.gus", "globex-handbook"),
        ("initech.irene", "initech-handbook"),
    ]:
        res = await r.retrieve(world.principal(uid), "How many PTO days do employees get per year?", 5)
        assert res.hits[0].chunk.doc_id == want
        assert {h.chunk.tenant_id for h in res.hits} == {uid.split(".")[0]}

    readers = {d.doc_id: set(d.expected_readers) for d in world.spec.documents}
    found = total = 0
    for u in world.spec.users:
        if not u.active:
            continue
        p = world.principal(u.user_id)
        for d in world.spec.documents:
            for f in d.facts:
                res = await r.retrieve(p, f.question, 5)
                assert all(u.user_id in readers[h.chunk.doc_id] for h in res.hits), (u.user_id, f.question)
                assert res.dropped == []
                if u.user_id in readers[d.doc_id]:
                    total += 1
                    found += any(h.chunk.doc_id == d.doc_id for h in res.hits)
    assert total > 0 and found == total  # recall@5 of authorized facts on the mini corpus
