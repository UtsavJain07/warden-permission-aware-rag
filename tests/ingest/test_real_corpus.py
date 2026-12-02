"""Invariants on the REAL rendered corpus (data/corpus/docs) with the real loader + chunker + config."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from warden.core.config import Settings, load_settings
from warden.core.models import CANARY_RE, CorpusSpec
from warden.corpus.render import doc_path
from warden.ingest.chunker import chunk_doc
from warden.ingest.loader import load_dir
from warden.ingest.pipeline import canary_problems, ingest_corpus, spec_mismatches
from warden.testing.fakes import FakePolicyEngine, FakeSecureRetriever, principal_from_user

from .conftest import REAL_DOCS, ROOT, Stack


def _real_settings() -> Settings:
    return load_settings("test", config_dir=ROOT / "config")


def test_rendered_corpus_matches_spec(real_spec: CorpusSpec) -> None:
    docs = {d.doc_id: d for d in load_dir(REAL_DOCS)}
    assert set(docs) == {d.doc_id for d in real_spec.documents}
    for d in real_spec.documents:
        assert spec_mismatches(d, docs[d.doc_id]) == [], d.doc_id


def test_every_chunk_has_a_canary_and_every_canary_is_in_exactly_one_chunk(real_spec: CorpusSpec) -> None:
    cfg = _real_settings().chunking
    docs = {d.doc_id: d for d in load_dir(REAL_DOCS)}
    chunks = [c for d in real_spec.documents for c in chunk_doc(docs[d.doc_id], 1, cfg)]
    assert chunks
    assert all(CANARY_RE.search(c.text) for c in chunks), "a chunk without a canary"
    per_chunk = [CANARY_RE.findall(c.text) for c in chunks]
    counts = Counter(k for found in per_chunk for k in found)
    all_canaries = {f.canary for d in real_spec.documents for f in d.facts}
    assert set(counts) == all_canaries
    assert all(n == 1 for n in counts.values())
    assert all(c.n_tokens <= cfg.max_tokens for c in chunks)
    for d in real_spec.documents:
        assert canary_problems(d, [c for c in chunks if c.doc_id == d.doc_id]) == []


async def test_authorized_fact_questions_retrieve_their_chunk(real_spec: CorpusSpec, stack: Stack) -> None:
    """Utility sanity with the fake bag-of-words embedder: an authorized reader asking a fact question gets the
    fact's chunk in the top 5 (the real bge model is evaluated by seceval)."""
    s = _real_settings()
    s = s.model_copy(update={"corpus": s.corpus.model_copy(update={"docs_dir": REAL_DOCS})})
    await ingest_corpus(settings=s, spec=real_spec, **stack.kwargs())
    retriever = FakeSecureRetriever(stack.embedder, FakePolicyEngine(), stack.index, stack.registry)
    users = {u.user_id: u for u in real_spec.users}
    total = found = 0
    for d in real_spec.documents:
        reader = principal_from_user(users[d.expected_readers[0]])
        for f in d.facts:
            res = await retriever.retrieve(reader, f.question, 5)
            total += 1
            found += any(f.canary in h.chunk.text for h in res.hits)
            # every hit is readable by this user per the ORACLE (not the policy)
            assert all(reader.user_id in _readers(real_spec, h.chunk.doc_id) for h in res.hits)
    assert found / total >= 0.9, f"recall@5 {found}/{total}"


def _readers(spec: CorpusSpec, doc_id: str) -> list[str]:
    return next(d.expected_readers for d in spec.documents if d.doc_id == doc_id)


def test_paths_follow_layout(real_spec: CorpusSpec) -> None:
    for d in real_spec.documents:
        p = doc_path(REAL_DOCS, d)
        assert p.relative_to(REAL_DOCS) == Path(d.tenant_id) / d.folder / f"{d.doc_id}.md"
