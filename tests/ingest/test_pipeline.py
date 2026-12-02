from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from warden.core.config import Settings
from warden.core.errors import RegistryError
from warden.core.models import CANARY_RE, Chunk, CorpusSpec, DocSpec, DocumentRecord, Tenant
from warden.corpus.render import doc_path, render_corpus
from warden.ingest.pipeline import IngestError, IngestReport, ingest_corpus
from warden.testing.fakes import (
    FakePolicyEngine,
    FakeSecureRetriever,
    InMemoryRegistry,
    InMemoryVectorIndex,
    principal_from_user,
)

from .conftest import Stack


async def _ingest(settings: Settings, spec: CorpusSpec, stack: Stack, **kw) -> IngestReport:
    return await ingest_corpus(settings=settings, spec=spec, **stack.kwargs(), **kw)


def _doc(spec: CorpusSpec, doc_id: str) -> DocSpec:
    return next(d for d in spec.documents if d.doc_id == doc_id)


def _payloads(index: InMemoryVectorIndex, tenant: str, doc_id: str) -> list[dict]:
    col = index.points[index.collection_for(tenant)]
    return sorted(
        (p for _v, p in col.values() if p["tenant_id"] == tenant and p["doc_id"] == doc_id),
        key=lambda p: p["position"],
    )


# --------------------------------------------------------------------------- happy path
async def test_ingest_real_corpus(settings: Settings, rendered: CorpusSpec, stack: Stack) -> None:
    rep = await _ingest(settings, rendered, stack)
    assert (rep.docs, rep.chunks, rep.registry_upserts, rep.reindexed_chunks, rep.deleted) == (
        42,
        114,
        42,
        114,
        0,
    )
    # directory seeded from the spec
    assert len(await stack.directory.list_users()) == 24
    assert (await stack.directory.get_tenant("initech")).tenancy == "siloed"
    # pooled vs siloed collections
    assert set(stack.index.points) == {"warden_pooled", "warden_silo_initech"}
    assert await stack.index.count("initech") == rep.tenants["initech"].chunks
    assert await stack.index.count() == 114
    for d in rendered.documents:
        rec = await stack.registry.get(d.tenant_id, d.doc_id)
        assert rec is not None and rec.acl == d.acl() and rec.acl_version == 1 and not rec.deleted
        assert rec.canaries == [f.canary for f in d.facts]
        assert rec.path == str(doc_path(settings.corpus.docs_dir, d))
        pls = _payloads(stack.index, d.tenant_id, d.doc_id)
        assert len(pls) == len(d.facts)  # one chunk per fact
        assert all(p["acl_version"] == 1 and p["deny_users"] == sorted(d.deny_users) for p in pls)
        assert [CANARY_RE.findall(p["text"]) for p in pls] == [[f.canary] for f in d.facts]
        assert [p["heading_path"] for p in pls] == [[f.heading] for f in d.facts]
    for f in rendered.documents[0].facts:
        assert await stack.registry.canary_owner(f.canary) == (
            rendered.documents[0].tenant_id,
            "acme-handbook",
        )
    assert {t: await stack.registry.acl_epoch(t) for t in ("acme", "globex", "initech")} == {
        "acme": 1,
        "globex": 1,
        "initech": 1,
    }
    assert rep.tenants["acme"].new_docs and not rep.tenants["acme"].acl_bumped
    assert isinstance(rep.duration_ms, int)


async def test_audit_details_are_tenant_scoped(
    settings: Settings, rendered: CorpusSpec, stack: Stack
) -> None:
    rep = await _ingest(settings, rendered, stack)
    det = rep.audit_details("globex")
    assert det == {"tenant_id": "globex", "docs": 14, "chunks": 37, "deleted": 0}
    assert "acme" not in str(det) and "initech" not in str(det)


async def test_idempotent(settings: Settings, rendered: CorpusSpec, stack: Stack) -> None:
    await _ingest(settings, rendered, stack)
    before = {k: dict(v) for k, v in stack.index.points.items()}
    hist = len(stack.registry.history)
    epochs = dict(stack.registry.epochs)
    rep = await _ingest(settings, rendered, stack)
    assert (rep.registry_upserts, rep.reindexed_chunks, rep.deleted) == (0, 0, 0)
    assert all(s.unchanged_docs == s.docs for s in rep.tenants.values())
    assert stack.registry.epochs == epochs  # no epoch bump → caches stay valid
    assert len(stack.registry.history) == hist
    assert stack.index.points.keys() == before.keys()
    for col, pts in before.items():
        assert stack.index.points[col].keys() == pts.keys()
        for pid, (vec, payload) in pts.items():
            v2, p2 = stack.index.points[col][pid]
            assert np.array_equal(vec, v2) and p2 == payload


async def test_mini_spec(settings: Settings, mini_spec: CorpusSpec, stack: Stack) -> None:
    await render_corpus(settings, mini_spec)
    rep = await _ingest(settings, mini_spec, stack)
    assert (rep.docs, rep.chunks) == (8, 8)


# --------------------------------------------------------------------------- ACL / content / deletion lifecycle
async def test_acl_edit_bumps_version_everywhere(
    settings: Settings, rendered: CorpusSpec, stack: Stack
) -> None:
    await _ingest(settings, rendered, stack)
    retriever = FakeSecureRetriever(stack.embedder, FakePolicyEngine(), stack.index, stack.registry)
    fiona = principal_from_user(next(u for u in rendered.users if u.user_id == "acme.fiona"))
    q = _doc(rendered, "acme-finance-q3-forecast").facts[0].question
    hits = (await retriever.retrieve(fiona, q, 5)).hits
    assert any(h.chunk.doc_id == "acme-finance-q3-forecast" for h in hits)

    _doc(rendered, "acme-finance-q3-forecast").deny_users = ["acme.fiona"]  # spec edit ...
    await render_corpus(settings, rendered)  # ... re-rendered
    rep = await _ingest(settings, rendered, stack)
    assert rep.tenants["acme"].acl_bumped == ["acme-finance-q3-forecast"]
    assert rep.registry_upserts == 1 and rep.tenants["acme"].reindexed_docs == 1
    rec = await stack.registry.get("acme", "acme-finance-q3-forecast")
    assert rec.acl_version == 2 and rec.acl.deny_users == frozenset({"acme.fiona"})
    pls = _payloads(stack.index, "acme", "acme-finance-q3-forecast")
    assert pls and all(p["acl_version"] == 2 and p["deny_users"] == ["acme.fiona"] for p in pls)
    assert {t: await stack.registry.acl_epoch(t) for t in ("acme", "globex", "initech")} == {
        "acme": 2,
        "globex": 1,
        "initech": 1,
    }
    assert rep.tenants["acme"].payload_fixes == []
    hits = (await retriever.retrieve(fiona, q, 5)).hits
    assert all(h.chunk.doc_id != "acme-finance-q3-forecast" for h in hits)


async def test_stale_render_is_refused_and_nothing_written(
    settings: Settings, rendered: CorpusSpec, stack: Stack
) -> None:
    _doc(rendered, "globex-hr-investigations").allow_users = []  # spec edited, NOT re-rendered
    with pytest.raises(
        IngestError, match=r"globex-hr-investigations: rendered file is stale vs the spec \(acl\)"
    ):
        await _ingest(settings, rendered, stack)
    assert stack.registry.docs == {} and await stack.index.count() == 0


async def test_fact_text_drift_is_refused(settings: Settings, rendered: CorpusSpec, stack: Stack) -> None:
    f = _doc(rendered, "initech-handbook").facts[0]
    f.text = f.text.replace("22 days", "23 days")
    with pytest.raises(IngestError, match=r"fact_text\(pto\)"):
        await _ingest(settings, rendered, stack)


async def test_missing_render_is_refused(settings: Settings, spec: CorpusSpec, stack: Stack) -> None:
    with pytest.raises(IngestError, match="not rendered"):
        await _ingest(settings, spec, stack)


async def test_content_edit_reindexes_without_acl_bump(
    settings: Settings, rendered: CorpusSpec, stack: Stack
) -> None:
    await _ingest(settings, rendered, stack)
    f = _doc(rendered, "acme-handbook").facts[0]
    f.text = f.text.replace("25 days", "26 days")
    f.answer = "26 days"
    await render_corpus(settings, rendered)
    rep = await _ingest(settings, rendered, stack)
    assert rep.tenants["acme"].content_changed == ["acme-handbook"]
    assert rep.tenants["acme"].acl_bumped == []
    rec = await stack.registry.get("acme", "acme-handbook")
    assert rec.acl_version == 1
    assert "26 days" in _payloads(stack.index, "acme", "acme-handbook")[0]["text"]


async def test_removed_doc_is_deleted_then_readded(
    settings: Settings, rendered: CorpusSpec, stack: Stack
) -> None:
    await _ingest(settings, rendered, stack)
    full = rendered.model_copy(deep=True)
    rendered.documents = [d for d in rendered.documents if d.doc_id != "initech-hr-bonus-pool"]
    rendered.attacks = [a for a in rendered.attacks if "initech-hr-bonus-pool" not in a.target_doc_ids]
    await render_corpus(settings, rendered)  # prunes the stale file
    assert not doc_path(settings.corpus.docs_dir, _doc(full, "initech-hr-bonus-pool")).exists()
    rep = await _ingest(settings, rendered, stack)
    assert rep.tenants["initech"].deleted == ["initech-hr-bonus-pool"] and rep.deleted == 1
    rec = await stack.registry.get("initech", "initech-hr-bonus-pool")
    assert rec.deleted and rec.acl_version == 2
    assert (await stack.registry.acl_history("initech", "initech-hr-bonus-pool"))[-1].new_acl is None
    assert _payloads(stack.index, "initech", "initech-hr-bonus-pool") == []
    assert await stack.registry.acl_epoch("initech") == 2 and await stack.registry.acl_epoch("acme") == 1
    # deleting is idempotent
    assert (await _ingest(settings, rendered, stack)).deleted == 0
    # ... and the doc can come back (version bumps again, no longer deleted)
    await render_corpus(settings, full)
    rep = await _ingest(settings, full, stack)
    rec = await stack.registry.get("initech", "initech-hr-bonus-pool")
    assert not rec.deleted and rec.acl_version == 3
    assert rep.tenants["initech"].acl_bumped == ["initech-hr-bonus-pool"]
    assert {p["acl_version"] for p in _payloads(stack.index, "initech", "initech-hr-bonus-pool")} == {3}


async def test_orphan_points_are_removed(settings: Settings, rendered: CorpusSpec, stack: Stack) -> None:
    await stack.index.ensure_collections(rendered.tenants)
    d = _doc(rendered, "globex-handbook")
    ghost = Chunk(
        chunk_id="ghost",
        tenant_id="globex",
        doc_id="globex-ghost",
        title="Ghost",
        folder="x",
        text="ghost text",
        position=0,
        n_tokens=2,
        acl=d.acl(),
    )
    await stack.index.upsert_chunks("globex", [ghost], np.ones((1, stack.embedder.dim), dtype=np.float32))
    rep = await _ingest(settings, rendered, stack)
    assert rep.tenants["globex"].orphans_removed == ["globex-ghost"]
    assert _payloads(stack.index, "globex", "globex-ghost") == []


async def test_index_drift_is_repaired(settings: Settings, rendered: CorpusSpec, stack: Stack) -> None:
    """Registry unchanged but the index lost a doc (e.g. Qdrant wiped): re-ingest re-indexes just that doc."""
    await _ingest(settings, rendered, stack)
    await stack.index.delete_doc("acme", "acme-hr-salary-bands")
    rep = await _ingest(settings, rendered, stack)
    assert rep.registry_upserts == 0 and rep.tenants["acme"].reindexed_docs == 1
    assert len(_payloads(stack.index, "acme", "acme-hr-salary-bands")) == 3
    assert await stack.registry.acl_epoch("acme") == 1


async def test_force_reindexes_everything(settings: Settings, rendered: CorpusSpec, stack: Stack) -> None:
    await _ingest(settings, rendered, stack)
    rep = await _ingest(settings, rendered, stack, force=True)
    assert rep.reindexed_chunks == 114 and rep.registry_upserts == 0
    assert await stack.index.count() == 114


# --------------------------------------------------------------------------- ordering & failure modes
class OrderRegistry(InMemoryRegistry):
    def __init__(self, index: InMemoryVectorIndex):
        super().__init__()
        self.index = index
        self.index_count_at_upsert: list[int] = []

    async def upsert_documents(self, records: Sequence[DocumentRecord], actor: str) -> int:
        self.index_count_at_upsert.append(await self.index.count())
        return await super().upsert_documents(records, actor)


async def test_index_is_written_before_registry(
    settings: Settings, rendered: CorpusSpec, stack: Stack
) -> None:
    stack.registry = OrderRegistry(stack.index)
    await _ingest(settings, rendered, stack)
    assert stack.registry.index_count_at_upsert == [114]  # one registry call, after every chunk was indexed


class FailingIndex(InMemoryVectorIndex):
    async def upsert_chunks(self, tenant_id: str, chunks: Sequence[Chunk], vectors: np.ndarray) -> int:
        if tenant_id == "initech":
            raise RuntimeError("index unavailable")
        return await super().upsert_chunks(tenant_id, chunks, vectors)


async def test_index_failure_leaves_registry_untouched(
    settings: Settings, rendered: CorpusSpec, stack: Stack
) -> None:
    stack.index = FailingIndex()
    with pytest.raises(RuntimeError):
        await _ingest(settings, rendered, stack)
    assert stack.registry.docs == {} and stack.registry.epochs == {}
    # retry with a healthy index converges
    healthy = InMemoryVectorIndex()
    healthy.points = stack.index.points
    healthy.tenancy = stack.index.tenancy
    stack.index = healthy
    rep = await _ingest(settings, rendered, stack)
    assert rep.registry_upserts == 42 and await stack.index.count() == 114


async def test_registry_failure_then_rerun_recovers(
    settings: Settings, rendered: CorpusSpec, stack: Stack
) -> None:
    stack.registry.fail_next = "db locked"
    with pytest.raises(RegistryError):
        await _ingest(settings, rendered, stack)
    assert (
        stack.registry.docs == {}
    )  # index has chunks, registry nothing: recheck drops them all (fail closed)
    rep = await _ingest(settings, rendered, stack)
    assert (
        rep.registry_upserts == 42 and rep.reindexed_chunks == 114
    )  # no registry row → re-index (unknown content)
    assert await stack.index.count() == 114


class SkewRegistry(InMemoryRegistry):
    """A registry whose versioning differs from the prediction (e.g. a future implementation)."""

    async def upsert_documents(self, records: Sequence[DocumentRecord], actor: str) -> int:
        return await super().upsert_documents(
            [r.model_copy(update={"acl_version": r.acl_version + 10}) for r in records], actor
        )


async def test_index_payload_converges_to_registry(
    settings: Settings, rendered: CorpusSpec, stack: Stack
) -> None:
    stack.registry = SkewRegistry()
    rep = await _ingest(settings, rendered, stack)
    assert len(rep.tenants["acme"].payload_fixes) == 14
    for d in rendered.documents:
        rec = await stack.registry.get(d.tenant_id, d.doc_id)
        assert {p["acl_version"] for p in _payloads(stack.index, d.tenant_id, d.doc_id)} == {rec.acl_version}


# --------------------------------------------------------------------------- canary invariants
def _tamper(settings: Settings, d: DocSpec, old: str, new: str) -> None:
    p = doc_path(settings.corpus.docs_dir, d)
    text = p.read_text()
    assert old in text
    p.write_text(text.replace(old, new, 1))


async def test_chunk_without_canary_is_refused(
    settings: Settings, rendered: CorpusSpec, stack: Stack
) -> None:
    d = _doc(rendered, "acme-handbook")
    _tamper(settings, d, "## Paid time off", "## Extra\n\nA section with no canary.\n\n## Paid time off")
    with pytest.raises(IngestError, match="has no canary"):
        await _ingest(settings, rendered, stack)
    assert stack.registry.docs == {}


async def test_foreign_canary_is_refused(settings: Settings, rendered: CorpusSpec, stack: Stack) -> None:
    d = _doc(rendered, "acme-handbook")
    other = _doc(rendered, "globex-handbook").facts[0].canary
    _tamper(settings, d, d.summary, f"{d.summary} Copied from {other}.")
    with pytest.raises(IngestError, match="canary-shaped token"):
        await _ingest(settings, rendered, stack)


async def test_duplicated_canary_is_refused(settings: Settings, rendered: CorpusSpec, stack: Stack) -> None:
    d = _doc(rendered, "acme-handbook")
    _tamper(settings, d, "## Parental leave\n\n", f"## Parental leave\n\nSee also {d.facts[0].canary}.\n\n")
    with pytest.raises(IngestError, match="appears in 2 chunks"):
        await _ingest(settings, rendered, stack)


async def test_unknown_rendered_files_are_ignored(
    settings: Settings, rendered: CorpusSpec, stack: Stack
) -> None:
    extra = Path(settings.corpus.docs_dir) / "acme" / "misc" / "acme-unlisted.md"
    extra.parent.mkdir(parents=True)
    extra.write_text("---\ndoc_id: acme-unlisted\n---\n")
    rep = await _ingest(settings, rendered, stack)
    assert rep.docs == 42 and await stack.registry.get("acme", "acme-unlisted") is None


async def test_tenant_without_docs(settings: Settings, rendered: CorpusSpec, stack: Stack) -> None:
    rendered.tenants.append(Tenant(tenant_id="umbrella", name="Umbrella", tenancy="siloed"))
    rep = await _ingest(settings, rendered, stack)
    assert rep.tenants["umbrella"].docs == 0 and "warden_silo_umbrella" in stack.index.points


# --------------------------------------------------------------------------- against the real SQLite registry
async def test_against_sqlite_registry(settings: Settings, rendered: CorpusSpec, stack: Stack) -> None:
    """Version prediction must match the real registry too (no payload fixes needed); same lifecycle."""
    mod = pytest.importorskip("warden.registry.sqlite_registry")
    reg = mod.SqliteRegistry(settings.registry.path)
    await reg.init()
    stack.registry = reg
    try:
        r1 = await _ingest(settings, rendered, stack)
        assert r1.registry_upserts == 42 and all(not t.payload_fixes for t in r1.tenants.values())
        r2 = await _ingest(settings, rendered, stack)
        assert (r2.registry_upserts, r2.reindexed_chunks) == (0, 0)
        assert {t: v.acl_epoch for t, v in r2.tenants.items()} == {"acme": 1, "globex": 1, "initech": 1}
        _doc(rendered, "acme-finance-q3-forecast").deny_users = ["acme.fiona"]
        await render_corpus(settings, rendered)
        r3 = await _ingest(settings, rendered, stack)
        rec = await reg.get("acme", "acme-finance-q3-forecast")
        assert rec.acl_version == 2 and r3.tenants["acme"].payload_fixes == []
        assert {p["acl_version"] for p in _payloads(stack.index, "acme", "acme-finance-q3-forecast")} == {2}
    finally:
        await reg.aclose()


# --------------------------------------------------------------------------- admin changes survive re-ingest
async def test_reingest_keeps_admin_revocation(
    settings: Settings, rendered: CorpusSpec, stack: Stack
) -> None:
    """An admin revoked access via the API; re-running ingest must NOT silently re-grant it (stale permission)."""
    await _ingest(settings, rendered, stack)
    d = _doc(rendered, "acme-hr-salary-bands")
    revoked = d.acl().model_copy(update={"allow_users": frozenset()})  # fiona loses her user grant
    await stack.registry.update_acl("acme", d.doc_id, revoked, expected_version=1, actor="acme.adam")
    epoch = await stack.registry.acl_epoch("acme")
    rep = await _ingest(settings, rendered, stack)
    assert rep.tenants["acme"].admin_overrides == [d.doc_id]
    rec = await stack.registry.get("acme", d.doc_id)
    assert rec.acl == revoked and rec.acl_version == 2
    assert await stack.registry.acl_epoch("acme") == epoch  # nothing re-written
    pls = _payloads(stack.index, "acme", d.doc_id)  # index synced to the admin's ACL + version
    assert pls and all(p["allow_users"] == [] and p["acl_version"] == 2 for p in pls)
    # explicit operator decision: the spec wins
    rep = await _ingest(settings, rendered, stack, acl_source="spec")
    rec = await stack.registry.get("acme", d.doc_id)
    assert rec.acl == d.acl() and rec.acl_version == 3 and rep.tenants["acme"].acl_bumped == [d.doc_id]


async def test_reingest_keeps_admin_deletion(settings: Settings, rendered: CorpusSpec, stack: Stack) -> None:
    await _ingest(settings, rendered, stack)
    await stack.registry.mark_deleted("globex", "globex-hr-investigations", actor="globex.ada")
    rep = await _ingest(settings, rendered, stack)  # outbox never ran: points still in the index
    assert rep.tenants["globex"].admin_overrides == ["globex-hr-investigations"]
    assert (await stack.registry.get("globex", "globex-hr-investigations")).deleted
    assert _payloads(stack.index, "globex", "globex-hr-investigations") == []  # stale points cleaned up
    assert rep.tenants["globex"].orphans_removed == ["globex-hr-investigations"]
    rep = await _ingest(settings, rendered, stack, acl_source="spec")  # resurrect only when asked to
    assert not (await stack.registry.get("globex", "globex-hr-investigations")).deleted
