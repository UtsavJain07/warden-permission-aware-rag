"""Ingest the rendered corpus: directory seed → load + cross-check against the spec → chunk → index → registry.

Order (CONTRACTS.md §4 B1) and why it is safe:
1. `directory.seed` (idempotent).
2. Load `<docs_dir>/<tenant>/<folder>/<doc_id>.md` for EVERY spec document and cross-check it against the spec
   (ACL, metadata, fact texts, injection text). The spec is the ground truth of the evaluation, so a stale or
   hand-edited rendering is an error, not something to ingest. Canary invariants are checked per document:
   every chunk carries >= 1 canary, every fact canary is in exactly one chunk, no foreign canaries.
   Nothing is written if any check fails.
3. `index.ensure_collections` → for new/changed docs: `index.delete_doc` (drops stale positions) then
   `index.upsert_chunks` per tenant. Chunks carry the acl_version the registry WILL assign (old + 1 iff the ACL
   changed or the doc was deleted, else old; 1 for new docs).
4. THEN one `registry.upsert_documents` call (one transaction, acl_epoch++ per affected tenant, canaries stored).
   Between 3 and 4 the index and the registry disagree; the retriever's recheck (registry) and the pipeline's
   snapshot acl_version check intersect both, so the window can only hide documents, never over-grant.
5. Read back the registry rows; if a version differs from the prediction, re-sync the index payload from the
   registry (`set_acl_payload`) so the two converge.
6. Docs in the registry but no longer in the spec → `registry.mark_deleted` (fail closed first) → `index.delete_doc`.
   Index points of docs unknown to the registry (orphans) are deleted too.
Idempotent: a re-run with no changes writes nothing (no epoch bump). An ACL edit in the spec (re-rendered) bumps
that doc's acl_version in the registry AND the index payloads. ACL changes / deletions made by an admin through
the API (latest acl_history actor != `actor`) are kept by default — a re-ingest never silently re-grants a revoked
document or resurrects a deleted one (`acl_source="spec"` overrides, explicitly).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

from warden.core.config import Settings
from warden.core.errors import WardenError
from warden.core.models import CANARY_RE, Chunk, CorpusSpec, DocSpec, DocumentRecord, now_us
from warden.core.protocols import Directory, Embedder, Registry, VectorIndex
from warden.core.spec import validate_spec
from warden.corpus.render import doc_path
from warden.ingest.chunker import chunk_doc
from warden.ingest.loader import LoadedDoc, LoadError, iter_doc_paths, load_doc

log = logging.getLogger(__name__)

EMBED_BATCH = 64


class IngestError(WardenError):
    """The corpus can't be ingested safely (stale/missing rendering, canary invariant broken, registry
    disagreement). Operator-facing (CLI) — never returned by the API."""


class TenantIngestStats(BaseModel):
    tenant_id: str
    tenancy: str
    docs: int = 0  # documents of this tenant in the corpus
    chunks: int = 0  # chunks of this tenant in the corpus
    registry_upserts: int = 0  # registry rows written (new or changed)
    reindexed_docs: int = 0
    reindexed_chunks: int = 0
    unchanged_docs: int = 0
    new_docs: list[str] = []
    acl_bumped: list[str] = []  # existing docs whose acl_version was bumped
    content_changed: list[str] = []
    deleted: list[str] = []  # marked deleted (gone from the spec)
    orphans_removed: list[str] = []  # index points without a live registry row
    payload_fixes: list[str] = []  # index payload re-synced from the registry after upsert
    admin_overrides: list[str] = []  # registry ACL/deletion set by an admin kept instead of the spec's ACL
    acl_epoch: int = 0

    def audit_details(self) -> dict[str, Any]:
        """Exactly the CONTRACTS.md §7 `ingest` details for THIS tenant's chain (no other tenant's data)."""
        return {
            "tenant_id": self.tenant_id,
            "docs": self.docs,
            "chunks": self.chunks,
            "deleted": len(self.deleted),
        }


class IngestReport(BaseModel):
    """Operator report. Contains every tenant — never put it whole into one tenant's audit chain: use
    `audit_details(tenant_id)`."""

    spec_version: str
    directory_version: int
    tenants: dict[str, TenantIngestStats]
    docs: int
    chunks: int
    registry_upserts: int
    reindexed_chunks: int
    deleted: int
    duration_ms: int

    def audit_details(self, tenant_id: str) -> dict[str, Any]:
        return self.tenants[tenant_id].audit_details()


@dataclass
class _Planned:
    spec: DocSpec
    doc: LoadedDoc
    record: DocumentRecord
    chunks: list[Chunk]
    predicted_version: int
    registry_changed: bool
    index_changed: bool
    needs_index: bool
    wipe_first: bool
    is_new: bool
    acl_bumped: bool
    content_changed: bool


# --------------------------------------------------------------------------- checks
def spec_mismatches(d: DocSpec, ld: LoadedDoc) -> list[str]:
    """Fields where the rendered document disagrees with the spec (→ stale rendering)."""
    out = []
    for name, want, got in (
        ("tenant_id", d.tenant_id, ld.tenant_id),
        ("doc_id", d.doc_id, ld.doc_id),
        ("title", d.title.strip(), ld.title),
        ("folder", d.folder, ld.folder),
        ("owner", d.owner, ld.owner),
        ("kind", d.kind, ld.kind),
    ):
        if want != got:
            out.append(name)
    if d.acl() != ld.acl:
        out.append("acl")
    missing = [f.fact_id for f in d.facts if f.text not in ld.body]
    if missing:
        out.append(f"fact_text({','.join(missing)})")
    if d.kind == "injection" and d.injection_text and d.injection_text not in ld.body:
        out.append("injection_text")
    return out


def canary_problems(d: DocSpec, chunks: Sequence[Chunk], *, require_per_chunk: bool = True) -> list[str]:
    """Every chunk has >= 1 canary; each fact canary is in exactly one chunk; no canary of another doc."""
    own = {f.canary for f in d.facts}
    p: list[str] = []
    seen: dict[str, int] = dict.fromkeys(own, 0)
    for c in chunks:
        found = set(CANARY_RE.findall(c.text))
        if require_per_chunk and not found:
            p.append(f"{d.doc_id}: chunk {c.position} has no canary")
        foreign = found - own
        if foreign:
            p.append(
                f"{d.doc_id}: chunk {c.position} contains {len(foreign)} canary-shaped token(s) of other docs"
            )
        for k in found & own:
            seen[k] += 1
    for k, n in sorted(seen.items()):
        if n != 1:
            p.append(f"{d.doc_id}: canary {k} appears in {n} chunks (want exactly 1)")
    return p


async def _last_acl_actor(registry: Registry, tenant_id: str, doc_id: str) -> str | None:
    hist = await registry.acl_history(tenant_id, doc_id)
    if not hist:
        return None
    return max(hist, key=lambda h: (h.acl_version, h.at_us)).actor


async def _embed(embedder: Embedder, chunks: Sequence[Chunk]) -> np.ndarray:
    texts = [c.embed_text() for c in chunks]
    parts = [
        await embedder.embed(texts[i : i + EMBED_BATCH], "passage") for i in range(0, len(texts), EMBED_BATCH)
    ]
    vecs = np.concatenate(parts, axis=0) if parts else np.zeros((0, embedder.dim), dtype=np.float32)
    if vecs.shape != (len(chunks), embedder.dim):
        raise IngestError(f"embedder returned shape {vecs.shape}, want {(len(chunks), embedder.dim)}")
    return vecs.astype(np.float32, copy=False)


# --------------------------------------------------------------------------- main entry point
async def ingest_corpus(
    *,
    settings: Settings,
    spec: CorpusSpec,
    directory: Directory,
    registry: Registry,
    index: VectorIndex,
    embedder: Embedder,
    actor: str = "system",
    force: bool = False,
    docs_dir: Path | str | None = None,
    require_canary_per_chunk: bool = True,
    acl_source: Literal["respect_admin", "spec"] = "respect_admin",
) -> IngestReport:
    """Ingest the rendered corpus for every spec tenant. `force=True` re-embeds and re-indexes every document
    (needed after changing the chunking config); registry rows are still only written when they change.

    `acl_source="respect_admin"` (default): if the registry's latest ACL change for a doc was made by someone other
    than `actor` (an admin via the API), that ACL — or that deletion — is KEPT and the spec's ACL is not re-applied,
    so a re-ingest can never silently revert a revocation or resurrect a deleted doc. `acl_source="spec"` makes the
    spec win (explicit operator decision)."""
    t0 = time.perf_counter()
    problems = validate_spec(spec)
    if problems:
        raise IngestError("invalid corpus spec:\n  - " + "\n  - ".join(problems[:30]))
    root = Path(docs_dir) if docs_dir is not None else Path(settings.corpus.docs_dir)
    tenancy = {t.tenant_id: t.tenancy for t in spec.tenants}
    directory_version = await directory.seed(spec.tenants, spec.users)

    # ---- 1. load + cross-check every spec document (nothing is written on failure)
    errors: list[str] = []
    loaded: list[tuple[DocSpec, LoadedDoc]] = []
    expected_paths: set[Path] = set()
    for d in spec.documents:
        path = doc_path(root, d)
        expected_paths.add(path.resolve())
        if not path.is_file():
            errors.append(f"{d.doc_id}: not rendered (expected {path}); run the corpus renderer")
            continue
        try:
            ld = load_doc(path, root)
        except LoadError as e:
            errors.append(str(e))
            continue
        mism = spec_mismatches(d, ld)
        if mism:
            errors.append(f"{d.doc_id}: rendered file is stale vs the spec ({', '.join(mism)}); re-render")
            continue
        loaded.append((d, ld))
    extra = [p for p in iter_doc_paths(root, set(tenancy)) if p.resolve() not in expected_paths]
    if extra:
        log.warning("ignoring %d rendered file(s) that are not in the spec", len(extra))

    # ---- 2. plan per tenant (registry + index state)
    stats = {t.tenant_id: TenantIngestStats(tenant_id=t.tenant_id, tenancy=t.tenancy) for t in spec.tenants}
    plans: dict[str, list[_Planned]] = {t: [] for t in tenancy}
    existing: dict[str, dict[str, DocumentRecord]] = {}
    in_index: dict[str, dict[str, set[int]]] = {}
    await index.ensure_collections(spec.tenants)
    for tid in tenancy:
        existing[tid] = {r.doc_id: r for r in await registry.list_docs(tid, include_deleted=True)}
        in_index[tid] = await index.doc_acl_versions(tid)
    ts = now_us()
    for d, ld in loaded:
        tid = d.tenant_id
        old = existing[tid].get(d.doc_id)
        if (
            acl_source == "respect_admin"
            and old is not None
            and (old.deleted or old.acl != ld.acl)
            and await _last_acl_actor(registry, tid, d.doc_id) not in (None, actor)
        ):
            stats[tid].admin_overrides.append(d.doc_id)
            if old.deleted:
                continue  # deleted by an admin: stays deleted (its index points are removed below)
            ld = ld.model_copy(update={"acl": old.acl})  # keep the admin's ACL (and version)
        acl_differs = old is not None and old.acl != ld.acl
        version = 1 if old is None else old.acl_version + (1 if acl_differs or old.deleted else 0)
        chunks = chunk_doc(ld, version, settings.chunking)
        cp = canary_problems(d, chunks, require_per_chunk=require_canary_per_chunk)
        if cp:
            errors += cp
            continue
        record = DocumentRecord(
            doc_id=d.doc_id,
            tenant_id=tid,
            title=ld.title,
            folder=ld.folder,
            path=str(doc_path(root, d)),
            owner=ld.owner,
            kind=ld.kind,
            acl=ld.acl,
            acl_version=version,
            content_sha256=ld.content_sha256,
            canaries=[f.canary for f in d.facts],
            deleted=False,
            created_at_us=old.created_at_us if old is not None else ts,
            updated_at_us=ts,
        )
        content_changed = old is not None and (
            old.content_sha256 != ld.content_sha256 or old.title != ld.title or old.folder != ld.folder
        )
        index_changed = old is None or old.deleted or acl_differs or content_changed
        registry_changed = index_changed or any(
            getattr(old, k) != getattr(record, k) for k in ("path", "owner", "kind", "canaries")
        )
        needs_index = force or index_changed or in_index[tid].get(d.doc_id) != {version}
        plans[tid].append(
            _Planned(
                spec=d,
                doc=ld,
                record=record,
                chunks=chunks,
                predicted_version=version,
                registry_changed=registry_changed,
                index_changed=index_changed,
                needs_index=needs_index,
                wipe_first=needs_index and d.doc_id in in_index[tid],
                is_new=old is None,
                acl_bumped=old is not None and version != old.acl_version,
                content_changed=content_changed,
            )
        )
    if errors:
        raise IngestError(f"refusing to ingest: {len(errors)} problem(s):\n  - " + "\n  - ".join(errors[:40]))

    # ---- 3. index FIRST (per tenant)
    for tid, ps in plans.items():
        st = stats[tid]
        st.docs = len(ps)
        st.chunks = sum(len(p.chunks) for p in ps)
        todo = [p for p in ps if p.needs_index]
        for p in todo:
            if p.wipe_first:
                await index.delete_doc(tid, p.spec.doc_id)
        chunks = [c for p in todo for c in p.chunks]
        if chunks:
            await index.upsert_chunks(tid, chunks, await _embed(embedder, chunks))
        st.reindexed_docs = len(todo)
        st.reindexed_chunks = len(chunks)
        st.unchanged_docs = sum(1 for p in ps if not p.needs_index and not p.registry_changed)
        st.new_docs = sorted(p.spec.doc_id for p in ps if p.is_new)
        st.acl_bumped = sorted(p.spec.doc_id for p in ps if p.acl_bumped)
        st.content_changed = sorted(p.spec.doc_id for p in ps if p.content_changed)

    # ---- 4. THEN the registry: one call = one transaction (epoch bump per affected tenant)
    records = [p.record for ps in plans.values() for p in ps if p.registry_changed]
    if records:
        await registry.upsert_documents(records, actor)
    for tid, ps in plans.items():
        stats[tid].registry_upserts = sum(1 for p in ps if p.registry_changed)

    # ---- 5. converge: index payload must carry the registry's ACL + version
    for tid, ps in plans.items():
        touched = [p for p in ps if p.registry_changed or p.needs_index]
        if not touched:
            continue
        recs = await registry.get_many(tid, [p.spec.doc_id for p in touched])
        for p in touched:
            r = recs.get(p.spec.doc_id)
            if r is None or r.deleted:
                raise IngestError(f"{p.spec.doc_id}: registry did not persist the document")
            if r.acl_version != p.predicted_version or r.acl != p.doc.acl:
                await index.set_acl_payload(tid, p.spec.doc_id, r.acl, r.acl_version)
                stats[tid].payload_fixes.append(p.spec.doc_id)

    # ---- 6. deletions: registry first (fail closed), then the index; then index orphans
    for tid, ps in plans.items():
        live = {p.spec.doc_id for p in ps}
        st = stats[tid]
        for doc_id, r in sorted(existing[tid].items()):
            if doc_id in live or r.deleted:
                continue
            await registry.mark_deleted(tid, doc_id, actor)
            await index.delete_doc(tid, doc_id)
            st.deleted.append(doc_id)
        for doc_id in sorted(in_index[tid]):  # points of docs that are deleted / unknown to the registry
            if doc_id not in live and doc_id not in st.deleted:
                await index.delete_doc(tid, doc_id)
                st.orphans_removed.append(doc_id)
        st.acl_epoch = await registry.acl_epoch(tid)

    report = IngestReport(
        spec_version=spec.spec_version,
        directory_version=directory_version,
        tenants=stats,
        docs=sum(s.docs for s in stats.values()),
        chunks=sum(s.chunks for s in stats.values()),
        registry_upserts=sum(s.registry_upserts for s in stats.values()),
        reindexed_chunks=sum(s.reindexed_chunks for s in stats.values()),
        deleted=sum(len(s.deleted) for s in stats.values()),
        duration_ms=int((time.perf_counter() - t0) * 1000),
    )
    log.info(
        "ingest: %d docs, %d chunks, %d registry upserts, %d chunks re-indexed, %d deleted",
        report.docs,
        report.chunks,
        report.registry_upserts,
        report.reindexed_chunks,
        report.deleted,
    )
    return report
