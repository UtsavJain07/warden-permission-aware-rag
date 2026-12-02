"""QdrantIndex without a server: routing, refusal of non-AuthzFilter searches, verbatim filters, leak-free errors."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from qdrant_client import models as qm

from tests.registry.helpers import make_acl
from warden.core.config import Settings
from warden.core.errors import NotFound, RetrievalError, SecurityInvariantViolation
from warden.core.models import AuthzFilter, CorpusSpec
from warden.core.protocols import VectorIndex
from warden.core.qdrant_schema import payload_for
from warden.retrieval.qdrant_index import QdrantIndex
from warden.testing.fakes import reference_compile
from warden.testing.world import FakeWorld, chunks_for_spec

LEAKY = "Collection `{col}` doesn't exist! filter={{'tenant_id': 'acme', 'doc_id': 'acme-hr-salary-bands'}}"


class FakeClient:
    """Records every call; returns canned responses or raises `exc`."""

    def __init__(self, exc: Exception | None = None, **responses: Any) -> None:
        self.exc, self.responses, self.calls = exc, responses, []

    def __getattr__(self, name: str) -> Any:
        async def call(*args: Any, **kwargs: Any) -> Any:
            self.calls.append((name, args, kwargs))
            if self.exc is not None:
                raise self.exc
            return self.responses.get(name)

        return call


def _index(settings: Settings, spec: CorpusSpec, client: FakeClient) -> QdrantIndex:
    return QdrantIndex(settings, spec.tenants, client=client)  # type: ignore[arg-type]


def _vec(dim: int = 384) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[0] = 1.0
    return v


def test_protocol_and_routing(settings: Settings, mini_spec: CorpusSpec) -> None:
    idx = _index(settings, mini_spec, FakeClient())
    assert isinstance(idx, VectorIndex)
    pooled = settings.retrieval.pooled_collection
    assert idx.collection_for("acme") == idx.collection_for("globex") == pooled
    assert idx.collection_for("initech") == settings.silo_collection("initech")
    assert (idx.tenancy_for("acme"), idx.tenancy_for("initech")) == ("pooled", "siloed")
    assert idx.collections() == sorted([pooled, settings.silo_collection("initech")])
    with pytest.raises(NotFound) as ei:
        idx.collection_for("umbrella")
    assert "umbrella" not in str(ei.value)


@pytest.mark.parametrize(
    "bogus",
    [None, "acme", {"must": []}, qm.Filter(must=[]), SimpleNamespace(tenant_id="acme", qdrant_filter=None)],
)
async def test_search_refuses_anything_but_an_authz_filter(
    settings: Settings, mini_spec: CorpusSpec, bogus: Any
) -> None:
    client = FakeClient()
    with pytest.raises(SecurityInvariantViolation) as ei:
        await _index(settings, mini_spec, client).search(_vec(), bogus, 5)
    assert ei.value.kind == "filter_missing" and client.calls == []


@pytest.mark.parametrize(
    "flt", [None, qm.Filter(), qm.Filter(should=[qm.FieldCondition(key="x", match=qm.MatchValue(value=1))])]
)
async def test_search_refuses_an_empty_compiled_filter(
    settings: Settings, mini_spec: CorpusSpec, flt: Any
) -> None:
    authz = AuthzFilter(
        tenant_id="acme", user_id="acme.x", principal_key="k", policy_version="p1", qdrant_filter=flt
    )
    client = FakeClient()
    with pytest.raises(SecurityInvariantViolation):
        await _index(settings, mini_spec, client).search(_vec(), authz, 5)
    assert client.calls == []


async def test_search_passes_the_filter_verbatim_and_routes_by_principal_tenant(
    settings: Settings, mini_spec: CorpusSpec, world: FakeWorld
) -> None:
    chunk = chunks_for_spec(mini_spec)[0]
    point = SimpleNamespace(payload=payload_for(chunk), score=0.75)
    client = FakeClient(query_points=SimpleNamespace(points=[point]))
    idx = _index(settings, mini_spec, client)
    alice = reference_compile(world.principal("acme.alice"))
    ivan = reference_compile(world.principal("initech.ivan"))

    hits = await idx.search(_vec(), alice, 7)
    await idx.search(_vec(), ivan, 500)
    (n1, _a1, kw1), (n2, _a2, kw2) = client.calls
    assert n1 == n2 == "query_points"
    assert kw1["collection_name"] == settings.retrieval.pooled_collection
    assert kw2["collection_name"] == settings.silo_collection("initech")
    assert kw1["query_filter"] is alice.qdrant_filter and kw2["query_filter"] is ivan.qdrant_filter
    assert kw1["limit"] == 7 and kw1["with_payload"] is True
    assert kw1["search_params"].hnsw_ef == settings.retrieval.search_ef
    assert kw2["search_params"].hnsw_ef == 500  # ef never below k
    assert len(kw1["query"]) == 384
    assert [(h.chunk, h.score, h.rank) for h in hits] == [(chunk, 0.75, 1)]


async def test_search_skips_malformed_payloads(
    settings: Settings, mini_spec: CorpusSpec, world: FakeWorld
) -> None:
    good = chunks_for_spec(mini_spec)[0]
    pts = [
        SimpleNamespace(payload={"tenant_id": "acme"}, score=0.9),  # missing everything else
        SimpleNamespace(payload=None, score=0.8),
        SimpleNamespace(payload=payload_for(good), score=0.7),
    ]
    idx = _index(settings, mini_spec, FakeClient(query_points=SimpleNamespace(points=pts)))
    hits = await idx.search(_vec(), reference_compile(world.principal("acme.alice")), 5)
    assert [(h.chunk.chunk_id, h.rank) for h in hits] == [(good.chunk_id, 1)]


async def test_search_k_zero_and_bad_vector(
    settings: Settings, mini_spec: CorpusSpec, world: FakeWorld
) -> None:
    client = FakeClient()
    idx = _index(settings, mini_spec, client)
    authz = reference_compile(world.principal("acme.alice"))
    assert await idx.search(_vec(), authz, 0) == []
    with pytest.raises(ValueError):
        await idx.search(np.ones(10, dtype=np.float32), authz, 5)
    assert client.calls == []


async def _every_op(idx: QdrantIndex, world: FakeWorld) -> list[tuple[str, Any]]:
    chunks = [c for c in world.chunks if c.tenant_id == "acme"]
    vecs = np.stack([_vec()] * len(chunks))
    authz = reference_compile(world.principal("acme.alice"))
    return [
        ("search", idx.search(_vec(), authz, 5)),
        ("upsert", idx.upsert_chunks("acme", chunks, vecs)),
        ("set_acl", idx.set_acl_payload("acme", "acme-hr-salary-bands", make_acl("acme"), 2)),
        ("delete", idx.delete_doc("acme", "acme-hr-salary-bands")),
        ("versions", idx.doc_acl_versions("acme")),
        ("count", idx.count("acme")),
        ("count_all", idx.count()),
        ("ensure", idx.ensure_collections(world.spec.tenants)),
        ("drop", idx.drop_collections()),
    ]


async def test_client_errors_become_leak_free_retrieval_errors(
    settings: Settings, mini_spec: CorpusSpec, world: FakeWorld, caplog: pytest.LogCaptureFixture
) -> None:
    pooled = settings.retrieval.pooled_collection
    client = FakeClient(exc=RuntimeError(LEAKY.format(col=pooled)))
    idx = _index(settings, mini_spec, client)
    caplog.set_level(logging.DEBUG)
    for name, coro in await _every_op(idx, world):
        with pytest.raises(RetrievalError) as ei:
            await coro
        msg = str(ei.value)
        assert msg == "index unavailable", name
        assert ei.value.__cause__ is None and ei.value.__suppress_context__, name
    logs = caplog.text
    for secret in (pooled, settings.silo_collection("initech"), "acme", "salary", "tenant_id", "filter"):
        assert secret not in logs, secret
    assert await idx.healthy() is False


async def test_upsert_validates_before_touching_the_server(
    settings: Settings, mini_spec: CorpusSpec, world: FakeWorld
) -> None:
    client = FakeClient()
    idx = _index(settings, mini_spec, client)
    acme = [c for c in world.chunks if c.tenant_id == "acme"]
    vecs = np.stack([_vec()] * len(acme))
    with pytest.raises(ValueError, match="tenant mismatch"):
        await idx.upsert_chunks("globex", acme, vecs)
    forged = acme[0].model_copy(update={"chunk_id": "00000000-0000-0000-0000-000000000001"})
    with pytest.raises(ValueError, match="tenant-scoped"):
        await idx.upsert_chunks("acme", [forged], vecs[:1])
    with pytest.raises(ValueError, match="shape"):
        await idx.upsert_chunks("acme", acme, vecs[:1])
    with pytest.raises(ValueError, match="shape"):
        await idx.upsert_chunks("acme", acme[:1], np.ones((1, 12), dtype=np.float32))
    assert await idx.upsert_chunks("acme", [], np.zeros((0, 384), dtype=np.float32)) == 0
    assert client.calls == []


async def test_set_acl_payload_refuses_an_acl_of_another_tenant(
    settings: Settings, mini_spec: CorpusSpec
) -> None:
    client = FakeClient()
    with pytest.raises(SecurityInvariantViolation) as ei:
        await _index(settings, mini_spec, client).set_acl_payload("acme", "acme-x", make_acl("globex"), 2)
    assert ei.value.kind == "tenant_mismatch" and client.calls == []


async def test_writes_use_tenant_scoped_doc_selectors(settings: Settings, mini_spec: CorpusSpec) -> None:
    client = FakeClient(count=SimpleNamespace(count=3))
    idx = _index(settings, mini_spec, client)
    assert await idx.set_acl_payload("acme", "acme-x", make_acl("acme", 2, groups=("hr",)), 4) == 3
    assert await idx.delete_doc("initech", "initech-y") == 3
    sp = next(kw for n, _a, kw in client.calls if n == "set_payload")
    de = next(kw for n, _a, kw in client.calls if n == "delete")
    keys = {(c.key, c.match.value) for c in sp["points"].must}
    assert keys == {("tenant_id", "acme"), ("doc_id", "acme-x")}
    assert sp["payload"]["acl_version"] == 4 and sp["payload"]["allow_groups"] == ["hr"]
    assert sp["payload"]["tenant_id"] == "acme"
    assert de["collection_name"] == settings.silo_collection("initech")
    assert {(c.key, c.match.value) for c in de["points_selector"].filter.must} == {
        ("tenant_id", "initech"),
        ("doc_id", "initech-y"),
    }
