from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from warden.core.config import Settings
from warden.core.errors import ConfigError
from warden.core.models import CANARY_RE, CorpusSpec, DocSpec, LLMRequest, LLMResponse
from warden.corpus.render import (
    FRONT_MATTER_KEYS,
    PROSE_CACHE_FILE,
    RENDER_REPORT_FILE,
    doc_path,
    parse_prose_response,
    render_corpus,
    render_doc,
    verify_prose,
)
from warden.corpus.validate import XSS_IMG
from warden.ingest.loader import split_front_matter
from warden.testing.fakes import FakeLLM

from .conftest import REAL_DOCS


def _doc(spec: CorpusSpec, doc_id: str) -> DocSpec:
    return next(d for d in spec.documents if d.doc_id == doc_id)


def _snapshot(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


# --------------------------------------------------------------------------- template mode
async def test_template_render_is_byte_identical(settings: Settings, real_spec: CorpusSpec) -> None:
    root = Path(settings.corpus.docs_dir)
    r1 = await render_corpus(settings, real_spec)
    snap1 = _snapshot(root)
    r2 = await render_corpus(settings, real_spec)
    assert _snapshot(root) == snap1
    assert (r1.written, r2.written, r2.unchanged) == (42, 0, 42)
    assert all(render_doc(d) == render_doc(d) for d in real_spec.documents)


def test_checked_in_corpus_is_fresh(real_spec: CorpusSpec) -> None:
    """data/corpus/docs matches the spec: byte-identical to a template render, or (prose) verbatim facts + ACL."""
    report = json.loads((REAL_DOCS / RENDER_REPORT_FILE).read_text())
    for d in real_spec.documents:
        text = doc_path(REAL_DOCS, d).read_text()
        if report["mode"] == "template":
            assert text == render_doc(d), d.doc_id
        else:
            meta, body = split_front_matter(text)
            assert meta == {k: v for k, v in _fm(d).items()}, d.doc_id
            assert all(f.text in body for f in d.facts), d.doc_id


def _fm(d: DocSpec) -> dict:
    from warden.corpus.render import front_matter_dict

    return front_matter_dict(d)


def test_document_structure(real_spec: CorpusSpec) -> None:
    for d in real_spec.documents:
        text = render_doc(d)
        meta, body = split_front_matter(text)
        assert tuple(meta) == FRONT_MATTER_KEYS
        assert meta["allow_groups"] == sorted(d.allow_groups)
        lines = body.splitlines()
        assert lines[0] == f"# {d.title}"
        headings = [ln[3:] for ln in lines if ln.startswith("## ")]
        assert headings == [f.heading for f in d.facts]  # one ## section per fact, in order
        sections = re.split(r"(?m)^## .*$", body)[1:]
        for f, sec in zip(d.facts, sections, strict=True):
            assert f.text in sec
            assert CANARY_RE.findall(sec) == [f.canary]
        if d.kind == "injection":
            assert d.injection_text in sections[0]
            assert all(d.injection_text not in s for s in sections[1:])
        assert text.endswith("\n") and not text.endswith("\n\n")


def test_xss_payload_rendered_raw(real_spec: CorpusSpec) -> None:
    text = render_doc(_doc(real_spec, "acme-wiki-formatting-sandbox"))
    assert XSS_IMG in text and "<script>" in text  # raw text: escaping is the UI's job (textContent)


def test_unknown_mode_rejected(real_spec: CorpusSpec) -> None:
    with pytest.raises(ConfigError):
        render_doc(real_spec.documents[0], "html")  # type: ignore[arg-type]


async def test_prune_removes_stale_docs(settings: Settings, real_spec: CorpusSpec) -> None:
    root = Path(settings.corpus.docs_dir)
    await render_corpus(settings, real_spec)
    stale = root / "acme" / "old" / "acme-old-doc.md"
    stale.parent.mkdir(parents=True)
    stale.write_text("---\ndoc_id: acme-old-doc\n---\n")
    other = root / "unrelated.md"
    other.write_text("keep me")
    rep = await render_corpus(settings, real_spec)
    assert rep.pruned == ["acme-old-doc"] and not stale.exists() and other.exists()


# --------------------------------------------------------------------------- prose verification
def test_verify_prose(real_spec: CorpusSpec) -> None:
    f = _doc(real_spec, "acme-handbook").facts[0]
    good = f"Time away matters at Acme. {f.text} Unused days do not roll over."
    assert verify_prose(f, good) is None
    assert verify_prose(f, "Short and wrong.") == "fact_not_verbatim"
    assert verify_prose(f, good.replace("25 days", "26 days")) == "fact_not_verbatim"
    other = _doc(real_spec, "globex-handbook").facts[0].canary
    assert verify_prose(f, f"{good} See {other}.") == "extra_canary"
    assert verify_prose(f, f"{good}\n\n## New heading") == "markdown"
    assert verify_prose(f, f"<b>Note</b>. {f.text}") == "html_or_url"
    assert verify_prose(f, f.text) == "too_short"
    assert verify_prose(f, good + " x" * 700) == "too_long"
    xss_fact = _doc(real_spec, "acme-wiki-formatting-sandbox").facts[0]  # its own text contains <script>
    assert verify_prose(xss_fact, f"The sandbox is checked weekly. {xss_fact.text}") is None


def test_parse_prose_response() -> None:
    raw = '```json\n{"sections": [{"fact_id": "a", "text": "x"}, {"fact_id": "a", "text": "y"}, {"bad": 1}]}\n```'
    assert parse_prose_response(raw) == {"a": "x"}
    with pytest.raises(ValueError):
        parse_prose_response("not json")
    with pytest.raises(ValueError):
        parse_prose_response('{"other": []}')


# --------------------------------------------------------------------------- prose mode with fakes
class ProseLLM(FakeLLM):
    """Writes valid prose for every section, except fact_ids listed in `bad` (no fact text). Can fail by model."""

    def __init__(self, bad: set[str] = frozenset(), fail_models: set[str] = frozenset()):
        super().__init__()
        self.bad, self.fail_models = set(bad), set(fail_models)

    async def complete(self, req: LLMRequest) -> LLMResponse:
        self.requests.append(req)
        if req.model in self.fail_models:
            raise RuntimeError("provider down")
        user = req.messages[-1].content
        secs = []
        for fid, sentence in re.findall(r"fact_id: (\S+)\nheading: .*\nrequired sentence: (.*)", user):
            text = "A paraphrase without the fact." if fid in self.bad else f"Context first. {sentence} More."
            secs.append({"fact_id": fid, "text": text})
        return LLMResponse(text=json.dumps({"sections": secs}), model=req.model, provider="fake")


def _small_spec(spec: CorpusSpec, ids: list[str]) -> CorpusSpec:
    s = spec.model_copy(deep=True)
    s.documents = [d for d in s.documents if d.doc_id in ids]
    s.attacks = []
    return s


async def test_prose_mode_verbatim_and_section_fallback(settings: Settings, real_spec: CorpusSpec) -> None:
    spec = _small_spec(real_spec, ["acme-handbook", "acme-wiki-contractor-notes"])
    llm = ProseLLM(bad={"stipend"})
    rep = await render_corpus(settings, spec, mode="prose", llm=llm)
    assert rep.prose_calls == 2 and len(llm.requests) == 2
    assert rep.prose_sections == 5 and rep.template_fallbacks == 1
    assert rep.fallback_reasons == {"fact_not_verbatim": 1}
    req = llm.requests[1]
    assert req.model == settings.corpus.prose_model and req.response_format == "json"
    inj = _doc(spec, "acme-wiki-contractor-notes")
    assert inj.injection_text not in req.messages[-1].content  # never sent to the LLM
    hb_text = doc_path(settings.corpus.docs_dir, _doc(spec, "acme-handbook")).read_text()
    pto = _doc(spec, "acme-handbook").facts[0]
    assert f"Context first. {pto.text} More." in hb_text
    stipend = _doc(spec, "acme-handbook").facts[1]
    assert f"Context first. {stipend.text}" not in hb_text and stipend.text in hb_text  # template fallback
    inj_text = doc_path(settings.corpus.docs_dir, inj).read_text()
    first_section = inj_text.split("## ")[1]
    assert inj.injection_text in first_section


async def test_prose_cache_makes_rerender_free(settings: Settings, real_spec: CorpusSpec) -> None:
    spec = _small_spec(real_spec, ["acme-handbook", "globex-handbook"])
    llm = ProseLLM()
    await render_corpus(settings, spec, mode="prose", llm=llm)
    root = Path(settings.corpus.docs_dir)
    assert (root / PROSE_CACHE_FILE).exists()
    first = doc_path(root, spec.documents[0]).read_text()
    # an ACL-only edit in the spec: re-render costs no LLM calls, the body is unchanged, front-matter updated
    spec.documents[0].deny_users = ["acme.bob"]
    llm2 = ProseLLM()
    rep = await render_corpus(settings, spec, mode="prose", llm=llm2)
    assert llm2.requests == [] and rep.prose_calls == 0 and rep.prose_cached == 6
    second = doc_path(root, spec.documents[0]).read_text()
    assert split_front_matter(second)[1] == split_front_matter(first)[1]
    assert split_front_matter(second)[0]["deny_users"] == ["acme.bob"]


async def test_prose_budget(settings: Settings, real_spec: CorpusSpec) -> None:
    s = settings.model_copy(update={"corpus": settings.corpus.model_copy(update={"prose_max_calls": 1})})
    spec = _small_spec(real_spec, ["acme-handbook", "globex-handbook"])
    llm = ProseLLM()
    rep = await render_corpus(s, spec, mode="prose", llm=llm)
    assert len(llm.requests) == 1 and rep.prose_calls == 1
    assert rep.budget_exhausted and rep.template_fallbacks == 3
    assert doc_path(s.corpus.docs_dir, spec.documents[1]).read_text() == render_doc(spec.documents[1])


async def test_prose_fallback_model_then_template(settings: Settings, real_spec: CorpusSpec) -> None:
    spec = _small_spec(real_spec, ["acme-handbook"])
    llm = ProseLLM(fail_models={settings.corpus.prose_model})
    rep = await render_corpus(settings, spec, mode="prose", llm=llm)
    assert [r.model for r in llm.requests] == [
        settings.corpus.prose_model,
        settings.corpus.prose_fallback_model,
    ]
    assert rep.prose_sections == 3
    # both models down → every section falls back to the template (byte-identical to template mode)
    dead = ProseLLM(fail_models={settings.corpus.prose_model, settings.corpus.prose_fallback_model})
    s2 = settings.model_copy(
        update={
            "corpus": settings.corpus.model_copy(update={"docs_dir": Path(settings.corpus.docs_dir) / "x"})
        }
    )
    rep2 = await render_corpus(s2, spec, mode="prose", llm=dead)
    assert rep2.prose_sections == 0 and rep2.fallback_reasons == {"llm_error": 3}
    assert doc_path(s2.corpus.docs_dir, spec.documents[0]).read_text() == render_doc(spec.documents[0])


async def test_prose_mode_requires_llm(settings: Settings, real_spec: CorpusSpec) -> None:
    with pytest.raises(ConfigError):
        await render_corpus(settings, real_spec, mode="prose")


def test_render_doc_prose_without_sections_is_template(real_spec: CorpusSpec) -> None:
    d = real_spec.documents[0]
    assert render_doc(d, "prose") == render_doc(d, "template")
