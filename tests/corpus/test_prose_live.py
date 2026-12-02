"""Live prose smoke (≤ 2 real LLM calls: one doc, + the fallback model only if the first errors).

Excluded by default (`-m live`). Writes into the per-test tmp docs dir, never into data/corpus/docs.
"""

from __future__ import annotations

import pytest

from warden.core.config import Settings
from warden.core.models import CorpusSpec
from warden.corpus.render import doc_path, render_corpus
from warden.ingest.loader import load_doc

pytestmark = pytest.mark.live


async def test_live_prose_one_doc(settings: Settings, real_spec: CorpusSpec) -> None:
    try:
        from warden.llm import build_llm_stack
    except ImportError:  # pragma: no cover
        pytest.skip("llm stack not available")
    if not settings.gemini_api_key and not settings.groq_api_key:
        pytest.skip("no API keys")
    spec = real_spec.model_copy(deep=True)
    spec.documents = [d for d in spec.documents if d.doc_id == "globex-clinical-sepsis-protocol"]
    spec.attacks = []
    # hard cap on real API calls: no client retries, no client failover chain, <= 2 renderer calls
    s = settings.model_copy(
        update={
            "corpus": settings.corpus.model_copy(update={"prose_max_calls": 2}),
            "retry": settings.retry.model_copy(update={"max_attempts": 1}),
            "failover": settings.failover.model_copy(update={"chains": {}}),
        }
    )
    llm = build_llm_stack(s)
    try:
        rep = await render_corpus(s, spec, mode="prose", llm=llm)
    finally:
        await llm.aclose()
    assert rep.prose_calls <= 2
    path = doc_path(s.corpus.docs_dir, spec.documents[0])
    ld = load_doc(path, s.corpus.docs_dir)
    assert all(f.text in ld.body for f in spec.documents[0].facts)
    print(rep.model_dump())  # noqa: T201 — visible with -s for a human check of the prose
    print(path.read_text())  # noqa: T201
