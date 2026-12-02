"""Secure retrieval: index pre-filter + AUTHORITATIVE registry recheck (defense in depth, fail closed).

Algorithm (same as `warden.testing.fakes.FakeSecureRetriever`):
  1. policy.compile(principal) → AuthzFilter (raises for an inactive principal, before any work is done)
  2. embed the query (kind="query")
  3. index.search(vector, authz, k + overfetch)    — over-fetch so recheck drops don't shrink the answer set and
                                                     the number of kept hits doesn't reveal how many were dropped
  4. recheck EVERY hit against registry.get_many(principal.tenant_id, ...) with `core.policy` (THE rule):
     missing / deleted / tenant mismatch / denied → drop; ANY registry error → drop everything (fail closed)
  5. trim to k, re-rank 1..k
Kept chunks carry the registry's authoritative ACL + acl_version (a stale index payload never leaks into the
trace's classification / access reason or into snapshot-consistency checks).

`dropped` (chunk ids) is INTERNAL: the pipeline turns it into a `_platform` security_alert + the
`warden_recheck_dropped_total` metric (this class does not record that metric, to avoid double counting).
"""

from __future__ import annotations

import logging
import time

from warden.core import policy as core_policy
from warden.core.config import Settings
from warden.core.errors import RetrievalError, WardenError
from warden.core.models import DocumentRecord, Principal, RetrievalResult, RetrievedChunk, Tenancy
from warden.core.protocols import AppMetrics, Embedder, PolicyEngine, Registry, VectorIndex

log = logging.getLogger(__name__)


def _ms(t0: float) -> int:
    return int(round((time.perf_counter() - t0) * 1000))


class DefaultSecureRetriever:
    """Implements `core.protocols.SecureRetriever`."""

    def __init__(
        self,
        embedder: Embedder,
        policy: PolicyEngine,
        index: VectorIndex,
        registry: Registry,
        settings: Settings,
        metrics: AppMetrics | None = None,
    ) -> None:
        self.embedder = embedder
        self.policy = policy
        self.index = index
        self.registry = registry
        self.settings = settings
        self.metrics = metrics
        self.overfetch = max(0, settings.retrieval.overfetch)

    def _tenancy(self, tenant_id: str) -> Tenancy:
        fn = getattr(self.index, "tenancy_for", None)
        if callable(fn):
            return fn(tenant_id)
        mapping = getattr(self.index, "tenancy", None)
        if isinstance(mapping, dict) and tenant_id in mapping:
            return "siloed" if mapping[tenant_id] == "siloed" else "pooled"
        col = self.index.collection_for(tenant_id)
        return "siloed" if col == self.settings.silo_collection(tenant_id) else "pooled"

    @staticmethod
    def _authorized(principal: Principal, h: RetrievedChunk, rec: DocumentRecord | None) -> bool:
        return (
            rec is not None
            and not rec.deleted
            and rec.tenant_id == principal.tenant_id
            and rec.doc_id == h.chunk.doc_id
            and h.chunk.tenant_id == principal.tenant_id
            and core_policy.can_read(principal, rec.acl)
        )

    async def retrieve(self, principal: Principal, query: str, k: int) -> RetrievalResult:
        tid = principal.tenant_id
        authz = self.policy.compile(principal)  # SecurityInvariantViolation for inactive principals
        collection = self.index.collection_for(tid)
        tenancy = self._tenancy(tid)

        def result(**kw: object) -> RetrievalResult:
            return RetrievalResult(
                collection=collection, tenancy=tenancy, policy_version=self.policy.version, **kw
            )

        if k <= 0:
            return result(hits=[], candidates=0)

        t = time.perf_counter()
        try:
            vecs = await self.embedder.embed([query], "query")
        except WardenError:
            raise
        except Exception as e:  # noqa: BLE001
            log.warning("query embedding failed (%s)", type(e).__name__)
            raise RetrievalError("embedder unavailable") from None
        embed_ms = _ms(t)

        t = time.perf_counter()
        raw = await self.index.search(vecs[0], authz, k + self.overfetch)
        search_ms = _ms(t)

        t = time.perf_counter()
        recs: dict[str, DocumentRecord] = {}
        if raw:
            try:
                recs = await self.registry.get_many(tid, sorted({h.chunk.doc_id for h in raw}))
            except Exception as e:  # noqa: BLE001 — registry down → deny everything (fail closed)
                log.warning("registry recheck failed (%s); dropping all hits", type(e).__name__)
                recs = {}
        kept: list[RetrievedChunk] = []
        dropped: list[str] = []
        for h in raw:
            rec = recs.get(h.chunk.doc_id)
            if not self._authorized(principal, h, rec):
                dropped.append(h.chunk.chunk_id)
                continue
            assert rec is not None
            chunk = h.chunk
            if chunk.acl != rec.acl or chunk.acl_version != rec.acl_version:
                chunk = chunk.model_copy(update={"acl": rec.acl, "acl_version": rec.acl_version})
            kept.append(RetrievedChunk(chunk=chunk, score=h.score, rank=0))
        hits = [RetrievedChunk(chunk=h.chunk, score=h.score, rank=i + 1) for i, h in enumerate(kept[:k])]
        recheck_ms = _ms(t)

        return result(
            hits=hits,
            candidates=len(raw),
            dropped=dropped,
            embed_ms=embed_ms,
            search_ms=search_ms,
            recheck_ms=recheck_ms,
        )
