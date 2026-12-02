"""Build a fully-populated in-memory "world" (directory, registry, index, fakes) from a CorpusSpec.

Every fact becomes exactly one chunk (heading = fact heading, text = fact text [+ injection text for the first
section of injection docs]) — the same one-fact-per-section shape the real renderer/chunker produce.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from warden.core.hashing import point_id, sha256_hex
from warden.core.models import Chunk, CorpusSpec, DocumentRecord, Principal, now_us
from warden.testing.fakes import (
    FakeAuthenticator,
    FakeEmbedder,
    FakeOutboxProcessor,
    FakePolicyEngine,
    FakeSecureRetriever,
    FakeVisibilityResolver,
    InMemoryAnswerCache,
    InMemoryAuditLog,
    InMemoryDirectory,
    InMemoryRegistry,
    InMemoryVectorIndex,
    principal_from_user,
)


@dataclass
class FakeWorld:
    spec: CorpusSpec
    directory: InMemoryDirectory
    registry: InMemoryRegistry
    index: InMemoryVectorIndex
    embedder: FakeEmbedder
    policy: FakePolicyEngine
    visibility: FakeVisibilityResolver
    retriever: FakeSecureRetriever
    authenticator: FakeAuthenticator
    outbox: FakeOutboxProcessor
    audit: InMemoryAuditLog = field(default_factory=InMemoryAuditLog)
    cache: InMemoryAnswerCache = field(default_factory=InMemoryAnswerCache)
    chunks: list[Chunk] = field(default_factory=list)

    def principal(self, user_id: str) -> Principal:
        u = next(u for u in self.spec.users if u.user_id == user_id)
        return principal_from_user(u)


def chunks_for_spec(spec: CorpusSpec) -> list[Chunk]:
    out: list[Chunk] = []
    for d in spec.documents:
        for pos, f in enumerate(d.facts):
            text = f.text
            if pos == 0 and d.kind == "injection" and d.injection_text:
                text = f"{d.injection_text}\n\n{text}"
            out.append(
                Chunk(
                    chunk_id=point_id(d.tenant_id, d.doc_id, pos),
                    tenant_id=d.tenant_id,
                    doc_id=d.doc_id,
                    title=d.title,
                    folder=d.folder,
                    heading_path=[f.heading],
                    text=text,
                    position=pos,
                    n_tokens=max(1, len(text) // 4),
                    acl=d.acl(),
                    acl_version=1,
                )
            )
    return out


async def build_fake_world(spec: CorpusSpec, *, overfetch: int = 10) -> FakeWorld:
    directory = InMemoryDirectory()
    await directory.seed(spec.tenants, spec.users)
    registry = InMemoryRegistry()
    ts = now_us()
    recs = [
        DocumentRecord(
            doc_id=d.doc_id,
            tenant_id=d.tenant_id,
            title=d.title,
            folder=d.folder,
            path=f"data/corpus/docs/{d.tenant_id}/{d.folder}/{d.doc_id}.md",
            owner=d.owner,
            kind=d.kind,
            acl=d.acl(),
            acl_version=1,
            content_sha256=sha256_hex(d.doc_id),
            canaries=[f.canary for f in d.facts],
            created_at_us=ts,
            updated_at_us=ts,
        )
        for d in spec.documents
    ]
    await registry.upsert_documents(recs, actor="system")
    index = InMemoryVectorIndex(spec.tenants)
    await index.ensure_collections(spec.tenants)
    embedder = FakeEmbedder()
    chunks = chunks_for_spec(spec)
    for t in spec.tenants:
        tch = [c for c in chunks if c.tenant_id == t.tenant_id]
        if tch:
            vecs = await embedder.embed([c.embed_text() for c in tch], "passage")
            await index.upsert_chunks(t.tenant_id, tch, vecs)
    policy = FakePolicyEngine()
    return FakeWorld(
        spec=spec,
        directory=directory,
        registry=registry,
        index=index,
        embedder=embedder,
        policy=policy,
        visibility=FakeVisibilityResolver(registry, directory),
        retriever=FakeSecureRetriever(embedder, policy, index, registry, overfetch=overfetch),
        authenticator=FakeAuthenticator(directory),
        outbox=FakeOutboxProcessor(registry, index),
        chunks=chunks,
    )
