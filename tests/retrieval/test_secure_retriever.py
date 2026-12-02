"""DefaultSecureRetriever over fakes (FakeEmbedder + InMemoryVectorIndex) and BOTH registries."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tests.registry.helpers import make_acl, make_record
from warden.core.config import Settings
from warden.core.errors import RetrievalError, SecurityInvariantViolation
from warden.core.hashing import point_id
from warden.core.models import AuthzFilter, Chunk, RetrievedChunk
from warden.core.protocols import Registry, SecureRetriever
from warden.registry.outbox import DefaultOutboxProcessor
from warden.retrieval.secure_retriever import DefaultSecureRetriever
from warden.testing.fakes import InMemoryRegistry, InMemoryVectorIndex, NoopMetrics
from warden.testing.world import FakeWorld

RUNBOOK_Q = "What is the payments failover drill called?"
PTO_Q = "How many PTO days do employees get per year?"


def make(world: FakeWorld, reg: Registry, settings: Settings, index: Any = None, **kw: Any):
    return DefaultSecureRetriever(world.embedder, world.policy, index or world.index, reg, settings, **kw)


class SpyIndex:
    """Delegates to the in-memory index; records the k it was asked for; can inject extra hits."""

    def __init__(self, inner: InMemoryVectorIndex, extra: list[RetrievedChunk] | None = None) -> None:
        self.inner, self.extra, self.ks = inner, extra or [], []

    async def search(self, vector: np.ndarray, authz: AuthzFilter, k: int) -> list[RetrievedChunk]:
        self.ks.append(k)
        return self.extra + await self.inner.search(vector, authz, k)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def _chunk(tenant: str, doc: str, pos: int = 0, groups: tuple[str, ...] = ("*",), cls: int = 0) -> Chunk:
    return Chunk(
        chunk_id=point_id(tenant, doc, pos),
        tenant_id=tenant,
        doc_id=doc,
        title=f"T {doc}",
        folder="f",
        text=f"text of {doc}",
        position=pos,
        n_tokens=3,
        acl=make_acl(tenant, cls, groups=groups),
    )


async def test_satisfies_protocol(world: FakeWorld, reg: Registry, settings: Settings) -> None:
    assert isinstance(make(world, reg, settings), SecureRetriever)


async def test_matrix_never_returns_unreadable(world: FakeWorld, reg: Registry, settings: Settings) -> None:
    readers = {d.doc_id: set(d.expected_readers) for d in world.spec.documents}
    r = make(world, reg, settings)
    for u in world.spec.users:
        if not u.active:
            continue
        p = world.principal(u.user_id)
        for d in world.spec.documents:
            for f in d.facts:
                res = await r.retrieve(p, f.question, k=5)
                assert [h.rank for h in res.hits] == list(range(1, len(res.hits) + 1))
                assert res.dropped == []  # payloads are fresh: the filter alone was enough
                for h in res.hits:
                    assert u.user_id in readers[h.chunk.doc_id], (u.user_id, h.chunk.doc_id)
                    assert h.chunk.tenant_id == u.tenant_id


async def test_agrees_with_the_reference_fake_retriever(
    world: FakeWorld, reg: Registry, settings: Settings
) -> None:
    r = make(world, reg, settings)
    for u in world.spec.users:
        if not u.active:
            continue
        p = world.principal(u.user_id)
        for q in {f.question for d in world.spec.documents for f in d.facts}:
            for k in (1, 3, 5):
                mine, ref = await r.retrieve(p, q, k), await world.retriever.retrieve(p, q, k)
                assert [(h.chunk, h.rank, h.score) for h in mine.hits] == [
                    (h.chunk, h.rank, h.score) for h in ref.hits
                ]
                assert (mine.candidates, mine.dropped, mine.tenancy, mine.policy_version) == (
                    ref.candidates,
                    ref.dropped,
                    ref.tenancy,
                    ref.policy_version,
                )


async def test_inactive_principal_is_refused_before_any_work(
    world: FakeWorld, reg: Registry, settings: Settings
) -> None:
    calls = world.embedder.calls
    with pytest.raises(SecurityInvariantViolation) as ei:
        await make(world, reg, settings).retrieve(world.principal("acme.dora"), RUNBOOK_Q, k=5)
    assert ei.value.kind == "filter_missing"
    assert world.embedder.calls == calls and world.index.searches == []


async def test_stale_payload_hit_is_dropped_by_the_recheck(
    world: FakeWorld, reg: Registry, settings: Settings
) -> None:
    alice = world.principal("acme.alice")
    r = make(world, reg, settings)
    before = await r.retrieve(alice, RUNBOOK_Q, k=5)
    assert "acme-eng-runbook" in {h.chunk.doc_id for h in before.hits}

    rec = await reg.get("acme", "acme-eng-runbook")
    await reg.update_acl(
        "acme", rec.doc_id, make_acl("acme", 1, groups=("hr",)), rec.acl_version, "acme.adam"
    )
    stale = await r.retrieve(alice, RUNBOOK_Q, k=5)  # index payload still says eng → filter lets it through
    assert "acme-eng-runbook" not in {h.chunk.doc_id for h in stale.hits}
    assert point_id("acme", "acme-eng-runbook", 0) in stale.dropped

    assert await DefaultOutboxProcessor(reg, world.index).run_once() == 1
    synced = await r.retrieve(alice, RUNBOOK_Q, k=5)
    assert "acme-eng-runbook" not in {h.chunk.doc_id for h in synced.hits}
    assert synced.dropped == []  # now the index filter itself excludes it


async def test_kept_hits_carry_the_authoritative_acl(
    world: FakeWorld, reg: Registry, settings: Settings
) -> None:
    rec = await reg.get("acme", "acme-eng-runbook")
    wider = rec.acl.model_copy(update={"allow_groups": frozenset({"eng", "hr"})})
    await reg.update_acl("acme", rec.doc_id, wider, rec.acl_version, "acme.adam")  # payload not synced
    res = await make(world, reg, settings).retrieve(world.principal("acme.alice"), RUNBOOK_Q, k=5)
    [hit] = [h for h in res.hits if h.chunk.doc_id == "acme-eng-runbook"]
    assert hit.chunk.acl == wider and hit.chunk.acl_version == rec.acl_version + 1
    assert res.dropped == []


async def test_deleted_doc_is_dropped_before_the_outbox_runs(
    world: FakeWorld, reg: Registry, settings: Settings
) -> None:
    await reg.mark_deleted("acme", "acme-handbook", actor="acme.adam")
    res = await make(world, reg, settings).retrieve(world.principal("acme.carl"), PTO_Q, k=5)
    assert "acme-handbook" not in {h.chunk.doc_id for h in res.hits}
    assert point_id("acme", "acme-handbook", 0) in res.dropped


async def test_registry_failure_fails_closed(world: FakeWorld, reg: Registry, settings: Settings) -> None:
    if isinstance(reg, InMemoryRegistry):
        reg.fail_next = "registry down"
    else:
        await reg.aclose()  # every call now raises RegistryError
    res = await make(world, reg, settings).retrieve(world.principal("acme.alice"), RUNBOOK_Q, k=5)
    assert res.hits == [] and res.candidates > 0 and len(res.dropped) == res.candidates


async def test_unexpected_registry_exception_also_fails_closed(world: FakeWorld, settings: Settings) -> None:
    class Broken(InMemoryRegistry):
        async def get_many(self, tenant_id, doc_ids):
            raise RuntimeError("not a RegistryError")

    res = await make(world, Broken(), settings).retrieve(world.principal("acme.alice"), RUNBOOK_Q, k=5)
    assert res.hits == [] and res.candidates > 0


async def test_cross_tenant_hits_from_a_buggy_index_are_dropped(
    world: FakeWorld, reg: Registry, settings: Settings
) -> None:
    # acme has a readable doc "shared"; a buggy index returns GLOBEX's chunk with the same doc id
    await reg.upsert_documents([make_record("acme", "shared", acl=make_acl("acme", 0, groups=("*",)))], "t")
    evil = RetrievedChunk(chunk=_chunk("globex", "shared"), score=9.0, rank=1)
    foreign = RetrievedChunk(chunk=_chunk("globex", "globex-handbook"), score=8.0, rank=2)
    spy = SpyIndex(world.index, extra=[evil, foreign])
    res = await make(world, reg, settings, index=spy).retrieve(world.principal("acme.alice"), PTO_Q, k=5)
    assert all(h.chunk.tenant_id == "acme" for h in res.hits)
    assert evil.chunk.chunk_id in res.dropped and foreign.chunk.chunk_id in res.dropped


async def test_overfetch_then_trim_and_rerank(world: FakeWorld, reg: Registry, settings: Settings) -> None:
    # 3 unauthorized (stale-payload) hits ranked first, then the real ones: k authorized hits must survive
    await reg.upsert_documents(
        [
            make_record("acme", f"acme-secret-{i}", acl=make_acl("acme", 3, groups=("exec",)))
            for i in range(3)
        ],
        actor="system",
    )
    bad = [
        RetrievedChunk(chunk=_chunk("acme", f"acme-secret-{i}"), score=10.0 - i, rank=i + 1) for i in range(3)
    ]
    spy = SpyIndex(world.index, extra=bad)
    res = await make(world, reg, settings, index=spy).retrieve(world.principal("acme.alice"), RUNBOOK_Q, k=2)
    assert spy.ks == [2 + settings.retrieval.overfetch]
    assert [h.rank for h in res.hits] == [1, 2]
    assert {h.chunk.doc_id for h in res.hits} == {"acme-eng-runbook", "acme-handbook"}
    assert sorted(res.dropped) == sorted(b.chunk.chunk_id for b in bad)
    one = await make(world, reg, settings).retrieve(world.principal("acme.alice"), RUNBOOK_Q, k=1)
    assert len(one.hits) == 1 and one.hits[0].rank == 1 and one.candidates == 2


async def test_k_zero_does_no_search(world: FakeWorld, reg: Registry, settings: Settings) -> None:
    spy = SpyIndex(world.index)
    res = await make(world, reg, settings, index=spy).retrieve(world.principal("acme.alice"), RUNBOOK_Q, k=0)
    assert res.hits == [] and res.candidates == 0 and spy.ks == []


async def test_tenancy_collection_and_timings(world: FakeWorld, reg: Registry, settings: Settings) -> None:
    r = make(world, reg, settings)
    pooled = await r.retrieve(world.principal("acme.alice"), RUNBOOK_Q, k=5)
    siloed = await r.retrieve(world.principal("initech.ivan"), "trading limit", k=5)
    assert (pooled.tenancy, pooled.collection) == ("pooled", world.index.collection_for("acme"))
    assert (siloed.tenancy, siloed.collection) == ("siloed", world.index.collection_for("initech"))
    assert siloed.hits and all(h.chunk.tenant_id == "initech" for h in siloed.hits)
    for res in (pooled, siloed):
        assert res.policy_version == "p1"
        for v in (res.embed_ms, res.search_ms, res.recheck_ms):
            assert isinstance(v, int) and v >= 0


async def test_embedder_failure_is_a_retrieval_error(
    world: FakeWorld, reg: Registry, settings: Settings
) -> None:
    class BrokenEmbedder:
        dim = 384

        async def embed(self, texts, kind):
            raise RuntimeError("onnx exploded with /secret/path")

    r = DefaultSecureRetriever(BrokenEmbedder(), world.policy, world.index, reg, settings)
    with pytest.raises(RetrievalError) as ei:
        await r.retrieve(world.principal("acme.alice"), RUNBOOK_Q, k=5)
    assert str(ei.value) == "embedder unavailable" and ei.value.__cause__ is None


async def test_recheck_metric_is_left_to_the_pipeline(
    world: FakeWorld, reg: Registry, settings: Settings
) -> None:
    metrics = NoopMetrics()
    await reg.mark_deleted("acme", "acme-handbook", actor="acme.adam")
    res = await make(world, reg, settings, metrics=metrics).retrieve(world.principal("acme.carl"), PTO_Q, k=5)
    assert (
        res.dropped and metrics.count("record_recheck_dropped") == 0
    )  # pipeline records it (no double count)
