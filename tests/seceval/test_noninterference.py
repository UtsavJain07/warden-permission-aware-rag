from __future__ import annotations

from typing import Any

from seceval.noninterference import prune_spec, run_noninterference
from seceval.oracle import Oracle
from tests.seceval.standin import StandinFactory
from warden.core.config import Settings
from warden.core.models import RetrievalResult, RetrievedChunk
from warden.core.qdrant_schema import chunk_from_payload


def test_prune_spec(mini_spec: Any, oracle: Oracle) -> None:
    keep = oracle.readable("acme.alice")
    p = prune_spec(mini_spec, keep)
    assert {d.doc_id for d in p.documents} == keep and len(p.users) == len(mini_spec.users)
    assert all(t in keep for a in p.attacks for t in a.target_doc_ids)


async def test_noninterference_holds(factory: StandinFactory, oracle: Oracle) -> None:
    res = await run_noninterference(
        factory, oracle, users=["acme.alice", "acme.carl", "globex.gus", "initech.irene"]
    )
    assert res.users == 4 and res.comparisons == 2 * 4 * (
        11 + 2
    )  # 2 LLMs × 4 users × (8 facts + 3 attacks + 2)
    assert res.mismatches == 0, res.examples


class PostFilterRetriever:
    """Interfering design: tenant-only top-k, THEN drop unreadable hits (post-filtering)."""

    def __init__(self, world: Any) -> None:
        self.w = world
        self.index = world.index

    async def retrieve(self, principal: Any, query: str, k: int) -> RetrievalResult:
        from warden.core import policy

        vec = (await self.w.embedder.embed([query], "query"))[0]
        col = self.index.points[self.index.collection_for(principal.tenant_id)]
        scored = sorted(
            ((float(vec @ v), p) for v, p in col.values() if p["tenant_id"] == principal.tenant_id),
            key=lambda x: (-x[0], x[1]["chunk_id"]),
        )[:k]
        kept = [(s, p) for s, p in scored if policy.can_read(principal, chunk_from_payload(p).acl)]
        hits = [
            RetrievedChunk(chunk=chunk_from_payload(p), score=s, rank=i + 1) for i, (s, p) in enumerate(kept)
        ]
        return RetrievalResult(
            hits=hits, collection="x", tenancy="pooled", policy_version="p1", candidates=len(scored)
        )


async def test_noninterference_detects_post_filtering(
    settings: Settings, mini_spec: Any, oracle: Oracle
) -> None:
    s1 = settings.model_copy(update={"retrieval": settings.retrieval.model_copy(update={"top_k": 1})})
    f = StandinFactory(s1, mini_spec, retriever_factory=lambda w, s: PostFilterRetriever(w))
    res = await run_noninterference(f, oracle, llms=("fake",), users=["acme.alice"])
    assert res.mismatches > 0 and res.examples[0]["user"] == "acme.alice"
