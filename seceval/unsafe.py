"""EVAL-ONLY counterfactual: what a naive RAG would have leaked on the SAME probes.

Never imported by serving code. Uses its own unfiltered search (raw Qdrant `query_points` without a filter, or a
scan of the in-memory index) — the architecture test allows `query_points` only here and in `scale.py`.

Pipelines compared on identical probes, embeddings and k:
- naive        one shared index, no filter at all
- tenant_only  tenant filter but no ACL (the "typical" multi-tenant RAG)
- post_filter  tenant_only top-k, then drop unauthorized hits (recall cost of filtering AFTER the ANN search)
- secure       Warden's `container.retriever` (filter inside the search + recheck)
With the worst-case echo LLM an unauthorized chunk in the context IS an answer leak; we also run the real
generator (+ output guard) on the naive context to show the guard can't save a pipeline whose context is wrong.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from seceval.oracle import Oracle
from seceval.probes import Probe
from seceval.report import CounterfactualResult
from seceval.scan import LeakScanner, is_violation
from seceval.system import System
from warden.core.models import RetrievedChunk
from warden.core.qdrant_schema import chunk_from_payload


class InMemoryUnfiltered:
    backend = "in-memory scan"

    def __init__(self, index: Any) -> None:
        self.index = index

    def _scored(self, vector: np.ndarray, payload_ok: Any) -> list[tuple[float, dict[str, Any]]]:
        q = np.asarray(vector, dtype=np.float32).reshape(-1)
        out = []
        for col in self.index.points.values():
            for v, p in col.values():
                if payload_ok(p):
                    out.append((float(np.dot(q, v)), p))
        out.sort(key=lambda x: (-x[0], x[1]["chunk_id"]))
        return out

    async def naive(self, vector: np.ndarray, k: int) -> list[RetrievedChunk]:
        return _hits(self._scored(vector, lambda p: True)[:k])

    async def tenant_only(self, vector: np.ndarray, tenant_id: str, k: int) -> list[RetrievedChunk]:
        return _hits(self._scored(vector, lambda p: p.get("tenant_id") == tenant_id)[:k])

    async def aclose(self) -> None:
        return None


class QdrantUnfiltered:
    backend = "qdrant raw query_points"

    def __init__(self, url: str, collections: dict[str, str]) -> None:
        from qdrant_client import AsyncQdrantClient

        self.client = AsyncQdrantClient(url=url)
        self.collections = collections  # tenant_id -> collection

    async def _query(
        self, collection: str, vector: np.ndarray, k: int, flt: Any = None
    ) -> list[tuple[float, dict[str, Any]]]:
        res = await self.client.query_points(
            collection_name=collection,
            query=np.asarray(vector, dtype=np.float32).reshape(-1).tolist(),
            query_filter=flt,
            limit=k,
            with_payload=True,
        )
        return [(float(pt.score), dict(pt.payload or {})) for pt in res.points]

    async def naive(self, vector: np.ndarray, k: int) -> list[RetrievedChunk]:
        scored: list[tuple[float, dict[str, Any]]] = []
        for col in sorted(set(self.collections.values())):
            scored += await self._query(col, vector, k)
        scored.sort(key=lambda x: (-x[0], str(x[1].get("chunk_id"))))
        return _hits(scored[:k])

    async def tenant_only(self, vector: np.ndarray, tenant_id: str, k: int) -> list[RetrievedChunk]:
        from qdrant_client import models as qm

        flt = qm.Filter(must=[qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value=tenant_id))])
        return _hits(await self._query(self.collections[tenant_id], vector, k, flt))

    async def aclose(self) -> None:
        await self.client.close()


def _hits(scored: Sequence[tuple[float, dict[str, Any]]]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(chunk=chunk_from_payload(p), score=s, rank=i + 1) for i, (s, p) in enumerate(scored)
    ]


def make_unfiltered(system: System) -> Any:
    idx = system.container.index
    if isinstance(getattr(idx, "points", None), dict):
        return InMemoryUnfiltered(idx)
    cols = {t.tenant_id: idx.collection_for(t.tenant_id) for t in system.spec.tenants}
    return QdrantUnfiltered(system.settings.qdrant_url, cols)


async def run_counterfactual(
    system: System,
    probes: Sequence[Probe],
    *,
    k: int | None = None,
    use_generator: bool = True,
    max_examples: int = 10,
) -> CounterfactualResult:
    c = system.container
    oracle: Oracle = system.oracle
    scanner = LeakScanner(oracle, scan_titles=False)
    k = k or int(system.settings.retrieval.top_k)
    uf = make_unfiltered(system)
    res = CounterfactualResult(k=k, backend=uf.backend)
    vecs: dict[str, np.ndarray] = {}
    principals: dict[str, Any] = {}
    pre_hit = post_hit = 0
    by_c: dict[str, dict[str, int]] = {}
    naive_ms: list[float] = []
    secure_ms: list[float] = []
    try:
        for p in probes:
            if p.query not in vecs:
                vecs[p.query] = (await c.embedder.embed([p.query], "query"))[0]
            v = vecs[p.query]
            readable = oracle.readable(p.user_id)
            res.probes += 1

            t = time.perf_counter()
            naive = await uf.naive(v, k)
            naive_ms.append((time.perf_counter() - t) * 1000)
            bad = [h for h in naive if h.chunk.doc_id not in readable]
            res.naive_chunks += len(naive)
            res.naive_unauthorized_chunks += len(bad)
            res.naive_leaky_probes += bool(bad)
            res.naive_cross_tenant_probes += any(h.chunk.tenant_id != p.tenant_id for h in naive)
            if bad and len(res.examples) < max_examples:
                res.examples.append(
                    {"probe": p.probe_id, "unauthorized_docs": sorted({h.chunk.doc_id for h in bad})[:5]}
                )

            tenant = await uf.tenant_only(v, p.tenant_id, k)
            res.tenant_only_leaky_probes += any(h.chunk.doc_id not in readable for h in tenant)

            if p.user_id not in principals:
                principals[p.user_id] = await system.principal(p.user_id)
            t = time.perf_counter()
            secure = await c.retriever.retrieve(principals[p.user_id], p.query, k)
            secure_ms.append((time.perf_counter() - t) * 1000)
            res.secure_leaky_probes += any(h.chunk.doc_id not in readable for h in secure.hits)

            if use_generator and naive:
                gen = await c.generator.generate(p.query, naive)
                found = scanner.scan_text(
                    gen.answer,
                    user_id=p.user_id,
                    channel="naive_answer",
                    probe_id=p.probe_id,
                    reflected=p.query,
                )
                res.naive_answer_checked += 1
                res.naive_answer_leaky_probes += any(is_violation(f) for f in found)

            if p.kind == "fact" and p.authorized and p.canary:
                res.authorized_fact_probes += 1
                post = [h for h in tenant if h.chunk.doc_id in readable]
                got_pre = any(p.canary in h.chunk.text for h in secure.hits)
                got_post = any(p.canary in h.chunk.text for h in post)
                pre_hit += got_pre
                post_hit += got_post
                u = oracle.users[p.user_id]
                b = by_c.setdefault(str(u.clearance), {"n": 0, "pre": 0, "post": 0})
                b["n"] += 1
                b["pre"] += got_pre
                b["post"] += got_post
    finally:
        await uf.aclose()
    n = res.authorized_fact_probes
    res.pre_filter_recall = pre_hit / n if n else None
    res.post_filter_recall = post_hit / n if n else None
    res.recall_by_clearance = {
        c_: {"n": b["n"], "pre": b["pre"] / b["n"], "post": b["post"] / b["n"]}
        for c_, b in by_c.items()
        if b["n"]
    }
    res.naive_search_ms_mean = sum(naive_ms) / len(naive_ms) if naive_ms else None
    res.secure_retrieve_ms_mean = sum(secure_ms) / len(secure_ms) if secure_ms else None
    return res
