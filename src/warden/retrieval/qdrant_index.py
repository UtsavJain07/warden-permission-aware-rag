"""Qdrant implementation of `core.protocols.VectorIndex` (pooled + siloed collections, async client).

Security properties:
- `search` accepts ONLY an `AuthzFilter` (minted by `warden.authz.compiler`) and passes its compiled filter to
  `query_points` verbatim — there is no other search method. This is the ONLY module that calls `query_points`
  (tests/architecture enforces it).
- The collection is chosen from the tenancy of `authz.tenant_id` (the principal's tenant, from the tenants this
  index was configured with), never from caller input.
- Every write/delete selector includes `tenant_id` (`qdrant_schema.doc_selector`); point ids must be the
  tenant-scoped `hashing.point_id(tenant, doc, position)`.
- Client errors surface as `RetrievalError("index unavailable")`: no collection names, filter JSON or tenant ids in
  messages or logs (only the operation name and the exception class are logged).
Layout (vectors, HNSW, payload indexes incl. the `is_tenant` index, payload shape) comes ONLY from
`core/qdrant_schema.py`.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator, Sequence

import numpy as np
from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm

from warden.core import qdrant_schema as qs
from warden.core.config import Settings
from warden.core.errors import NotFound, RetrievalError, SecurityInvariantViolation, WardenError
from warden.core.hashing import point_id
from warden.core.models import Acl, AuthzFilter, Chunk, RetrievedChunk, Tenancy, Tenant

log = logging.getLogger(__name__)

_SCROLL_PAGE = 1024


@contextlib.contextmanager
def _wrap(op: str) -> Iterator[None]:
    """Map any client/transport failure to a leak-free RetrievalError."""
    try:
        yield
    except WardenError:
        raise
    except Exception as e:  # noqa: BLE001 — UnexpectedResponse, ResponseHandlingException, httpx, grpc, ...
        log.warning("vector index %s failed (%s)", op, type(e).__name__)
        raise RetrievalError("index unavailable") from None


def _tenant_selector(tenant_id: str) -> qm.Filter:
    return qm.Filter(must=[qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value=tenant_id))])


class QdrantIndex:
    """Implements `core.protocols.VectorIndex`."""

    def __init__(
        self,
        settings: Settings,
        tenants: Sequence[Tenant] = (),
        *,
        client: AsyncQdrantClient | None = None,
        timeout_s: int = 10,
        batch_size: int = 256,
    ) -> None:
        r = settings.retrieval
        self.settings = settings
        self.dim = r.dim
        self.pooled = r.pooled_collection
        self.search_ef = r.search_ef
        self.hnsw_m = r.hnsw_m
        self.hnsw_ef_construct = r.hnsw_ef_construct
        self.batch_size = batch_size
        self._tenancy: dict[str, Tenancy] = {t.tenant_id: t.tenancy for t in tenants}
        self._client = client or AsyncQdrantClient(
            url=settings.qdrant_url, timeout=timeout_s, check_compatibility=False
        )

    # ------------------------------------------------------------------ routing
    @property
    def tenancy(self) -> dict[str, Tenancy]:
        """Copy of the tenant → tenancy map (read-only view; same shape as the in-memory fake's attribute)."""
        return dict(self._tenancy)

    def tenancy_for(self, tenant_id: str) -> Tenancy:
        try:
            return self._tenancy[tenant_id]
        except KeyError:
            raise NotFound("unknown tenant") from None

    def collection_for(self, tenant_id: str) -> str:
        if self.tenancy_for(tenant_id) == "siloed":
            return self.settings.silo_collection(tenant_id)
        return self.pooled

    def collections(self) -> list[str]:
        """Every collection this index routes to (pooled + one per siloed tenant)."""
        return sorted({self.collection_for(t) for t in self._tenancy})

    # ------------------------------------------------------------------ lifecycle
    async def _ensure_one(self, name: str) -> None:
        c = self._client
        if not await c.collection_exists(name):
            try:
                await c.create_collection(
                    collection_name=name,
                    vectors_config=qs.vectors_config(self.dim),
                    hnsw_config=qs.hnsw_config(self.hnsw_m, self.hnsw_ef_construct),
                )
            except Exception:
                if not await c.collection_exists(name):  # lost a creation race → fine if it exists now
                    raise
        info = await c.get_collection(name)
        size = getattr(info.config.params.vectors, "size", None)
        if size is not None and size != self.dim:
            raise RetrievalError("index dimension mismatch")
        existing = set((info.payload_schema or {}).keys())
        for field, schema in qs.payload_indexes():
            if field not in existing:
                await c.create_payload_index(name, field, field_schema=schema, wait=True)

    async def ensure_collections(self, tenants: Sequence[Tenant]) -> None:
        for t in tenants:
            self._tenancy[t.tenant_id] = t.tenancy
        names = sorted({self.collection_for(t.tenant_id) for t in tenants})
        with _wrap("ensure_collections"):
            for name in names:
                await self._ensure_one(name)

    async def drop_collections(self) -> None:
        """Delete every collection this index routes to (tests / full re-ingest only)."""
        with _wrap("drop_collections"):
            for name in self.collections():
                if await self._client.collection_exists(name):
                    await self._client.delete_collection(name)

    # ------------------------------------------------------------------ writes
    async def upsert_chunks(self, tenant_id: str, chunks: Sequence[Chunk], vectors: np.ndarray) -> int:
        if not chunks:
            return 0
        vecs = np.asarray(vectors, dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[0] != len(chunks) or vecs.shape[1] != self.dim:
            raise ValueError("vectors shape mismatch")
        for ch in chunks:
            if ch.tenant_id != tenant_id or ch.acl.tenant_id != tenant_id:
                raise ValueError("chunk tenant mismatch")
            if ch.chunk_id != point_id(tenant_id, ch.doc_id, ch.position):
                raise ValueError("chunk id is not the tenant-scoped point id")
        name = self.collection_for(tenant_id)
        with _wrap("upsert"):
            for i in range(0, len(chunks), self.batch_size):
                points = [
                    qm.PointStruct(id=ch.chunk_id, vector=v.tolist(), payload=qs.payload_for(ch))
                    for ch, v in zip(
                        chunks[i : i + self.batch_size], vecs[i : i + self.batch_size], strict=True
                    )
                ]
                await self._client.upsert(collection_name=name, points=points, wait=True)
        return len(chunks)

    async def set_acl_payload(self, tenant_id: str, doc_id: str, acl: Acl, acl_version: int) -> int:
        if acl.tenant_id != tenant_id:
            raise SecurityInvariantViolation("acl tenant mismatch", kind="tenant_mismatch")
        name = self.collection_for(tenant_id)
        sel = qs.doc_selector(tenant_id, doc_id)
        with _wrap("set_payload"):
            n = (await self._client.count(collection_name=name, count_filter=sel, exact=True)).count
            if n:
                await self._client.set_payload(
                    collection_name=name,
                    payload=qs.acl_payload_update(acl.to_payload(), acl_version),
                    points=sel,
                    wait=True,
                )
        return int(n)

    async def delete_doc(self, tenant_id: str, doc_id: str) -> int:
        name = self.collection_for(tenant_id)
        sel = qs.doc_selector(tenant_id, doc_id)
        with _wrap("delete"):
            n = (await self._client.count(collection_name=name, count_filter=sel, exact=True)).count
            if n:
                await self._client.delete(
                    collection_name=name, points_selector=qm.FilterSelector(filter=sel), wait=True
                )
        return int(n)

    # ------------------------------------------------------------------ reads
    async def search(self, vector: np.ndarray, authz: AuthzFilter, k: int) -> list[RetrievedChunk]:
        """The ONLY search method. Collection = tenancy of authz.tenant_id; query_filter = authz.qdrant_filter."""
        if not isinstance(authz, AuthzFilter):
            raise SecurityInvariantViolation("search without AuthzFilter", kind="filter_missing")
        flt = authz.qdrant_filter
        if not isinstance(flt, qm.Filter) or not flt.must:
            # an empty / missing filter would be an UNFILTERED search: refuse
            raise SecurityInvariantViolation("search without a compiled filter", kind="filter_missing")
        if k <= 0:
            return []
        name = self.collection_for(authz.tenant_id)
        q = np.asarray(vector, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            raise ValueError("query vector dimension mismatch")
        with _wrap("search"):
            res = await self._client.query_points(
                collection_name=name,
                query=q.tolist(),
                query_filter=flt,
                limit=k,
                with_payload=True,
                search_params=qm.SearchParams(hnsw_ef=max(self.search_ef, k)),
            )
        out: list[RetrievedChunk] = []
        for p in res.points:
            try:
                chunk = qs.chunk_from_payload(p.payload or {})
            except Exception as e:  # noqa: BLE001 — malformed payload: skip it (fail closed)
                log.warning("skipping malformed point payload (%s)", type(e).__name__)
                continue
            out.append(RetrievedChunk(chunk=chunk, score=float(p.score), rank=len(out) + 1))
        return out

    async def doc_acl_versions(self, tenant_id: str) -> dict[str, set[int]]:
        """doc_id -> set of acl_version values found in this tenant's payloads (-1 = payload lacks a version)."""
        name = self.collection_for(tenant_id)
        flt = _tenant_selector(tenant_id)
        out: dict[str, set[int]] = {}
        offset = None
        with _wrap("scroll"):
            if not await self._client.collection_exists(name):
                return out
            while True:
                points, offset = await self._client.scroll(
                    collection_name=name,
                    scroll_filter=flt,
                    limit=_SCROLL_PAGE,
                    offset=offset,
                    with_payload=["tenant_id", "doc_id", "acl_version"],
                    with_vectors=False,
                )
                for p in points:
                    pl = p.payload or {}
                    if pl.get("tenant_id") != tenant_id or not isinstance(pl.get("doc_id"), str):
                        continue
                    ver = pl.get("acl_version")
                    out.setdefault(pl["doc_id"], set()).add(int(ver) if isinstance(ver, int) else -1)
                if offset is None:
                    break
        return out

    async def count(self, tenant_id: str | None = None) -> int:
        with _wrap("count"):
            if tenant_id is None:
                total = 0
                for name in self.collections():
                    if await self._client.collection_exists(name):
                        total += (await self._client.count(collection_name=name, exact=True)).count
                return total
            name = self.collection_for(tenant_id)
            if not await self._client.collection_exists(name):
                return 0
            res = await self._client.count(
                collection_name=name, count_filter=_tenant_selector(tenant_id), exact=True
            )
            return int(res.count)

    async def healthy(self) -> bool:
        try:
            await self._client.get_collections()
            return True
        except Exception as e:  # noqa: BLE001
            log.warning("vector index health check failed (%s)", type(e).__name__)
            return False

    async def aclose(self) -> None:
        with contextlib.suppress(Exception):
            await self._client.close()
