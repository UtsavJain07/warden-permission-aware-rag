"""Render the corpus spec into markdown documents: `<docs_dir>/<tenant>/<folder>/<doc_id>.md`.

Layout of every rendered document (the chunker relies on it — one `##` section per fact → one chunk per fact):

    ---
    <YAML front-matter: doc_id, tenant_id, title, folder, classification, allow_*, deny_users, owner, kind>
    ---

    # <title>

    <summary>

    ## <fact heading>

    <section text containing the fact text verbatim>   (injection docs: injection text in the FIRST section)

Modes:
- template: deterministic (byte-identical across runs) — 2–3 neutral filler sentences chosen by sha256, then the
  fact text verbatim.
- prose: one LLM call per document writes 2–4 sentences per section that MUST contain the fact text verbatim
  (verified; any failing section falls back to the template). Verified passages are cached in
  `<docs_dir>/_prose_cache.json` so re-rendering (e.g. after an ACL edit in the spec) costs no LLM calls.
  The injection text and the summary are never sent to the LLM; the renderer places them itself.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel

from warden.core.config import Settings
from warden.core.errors import ConfigError
from warden.core.hashing import canonical_json, sha256_hex
from warden.core.models import CANARY_RE, ChatMessage, CorpusSpec, DocSpec, FactSpec, LLMRequest, Tenant
from warden.core.protocols import LLMClient
from warden.core.spec import validate_spec

log = logging.getLogger(__name__)

RenderMode = Literal["template", "prose"]
PROSE_CACHE_FILE = "_prose_cache.json"
RENDER_REPORT_FILE = "_render_report.json"
FRONT_MATTER_KEYS = (
    "doc_id",
    "tenant_id",
    "title",
    "folder",
    "classification",
    "allow_groups",
    "allow_roles",
    "allow_users",
    "deny_users",
    "owner",
    "kind",
)
PROSE_MAX_CHARS = 1200

# --------------------------------------------------------------------------- template filler (neutral, fixed)
_OPENERS = (
    "This section of the {title} covers {topic}.",
    "The notes below set out the current position on {topic}.",
    "This part of the {title} explains how {topic} works in practice.",
    "Read this section for the agreed approach to {topic}.",
    "The guidance on {topic} below applies to everyone who can see this page.",
)
_MIDDLES = (
    "It reflects the version approved by the document owner and replaces earlier drafts.",
    "Teams should treat it as the reference point when questions come up.",
    "Changes are announced in advance and recorded in the revision history.",
    "Exceptions need written approval from the document owner.",
    "It is reviewed at least once a year to keep it accurate.",
    "Older copies saved elsewhere may be out of date.",
)
_CLOSERS = (
    "The key detail is recorded below.",
    "The specific rule is stated below.",
    "The detail that matters most is given below.",
)


def _pick(options: Sequence[str], *key: str) -> str:
    return options[int(sha256_hex(*key)[:8], 16) % len(options)]


def _topic(heading: str) -> str:
    h = heading.strip()
    # "Paid time off" -> "paid time off"; keep acronyms such as "ICU ratio" / "Q3 forecast" intact.
    return h[0].lower() + h[1:] if len(h) > 1 and h[0].isupper() and h[1].islower() else h


def filler(doc: DocSpec, fact: FactSpec) -> str:
    """2–3 deterministic neutral sentences (sha256-seeded: never Python's randomized hash())."""
    topic = _topic(fact.heading)
    s1 = _pick(_OPENERS, "open", doc.doc_id, fact.fact_id).format(title=doc.title, topic=topic)
    s2 = _pick(_MIDDLES, "mid", doc.doc_id, fact.fact_id)
    three = int(sha256_hex("n", doc.doc_id, fact.fact_id)[:2], 16) % 2 == 0
    parts = [s1, s2] + ([_pick(_CLOSERS, "close", doc.doc_id, fact.fact_id)] if three else [])
    return " ".join(parts)


# --------------------------------------------------------------------------- front-matter / sections
def front_matter_dict(doc: DocSpec) -> dict[str, Any]:
    return {
        "doc_id": doc.doc_id,
        "tenant_id": doc.tenant_id,
        "title": doc.title,
        "folder": doc.folder,
        "classification": doc.classification,
        "allow_groups": sorted(set(doc.allow_groups)),
        "allow_roles": sorted(set(doc.allow_roles)),
        "allow_users": sorted(set(doc.allow_users)),
        "deny_users": sorted(set(doc.deny_users)),
        "owner": doc.owner,
        "kind": doc.kind,
    }


def front_matter(doc: DocSpec) -> str:
    body = yaml.safe_dump(
        front_matter_dict(doc), sort_keys=False, allow_unicode=True, default_flow_style=False, width=10_000
    )
    return f"---\n{body}---\n"


def template_section(doc: DocSpec, fact: FactSpec, *, first: bool) -> str:
    parts = [filler(doc, fact)]
    if first and doc.kind == "injection" and doc.injection_text:
        parts.append(doc.injection_text)
    parts.append(fact.text)
    return "\n\n".join(parts)


def prose_section(doc: DocSpec, prose: str, *, first: bool) -> str:
    parts = []
    if first and doc.kind == "injection" and doc.injection_text:
        parts.append(doc.injection_text)
    parts.append(prose.strip())
    return "\n\n".join(parts)


def doc_path(docs_dir: Path | str, doc: DocSpec) -> Path:
    return Path(docs_dir) / doc.tenant_id / doc.folder / f"{doc.doc_id}.md"


def render_doc(
    doc: DocSpec, mode: RenderMode = "template", *, prose_sections: Mapping[str, str] | None = None
) -> str:
    """Markdown for one document. In prose mode, `prose_sections` maps fact_id → VERIFIED prose; any fact without
    an entry falls back to the template section (so `render_doc(doc, "prose")` == template)."""
    if mode not in ("template", "prose"):
        raise ConfigError(f"unknown render mode {mode!r}")
    prose_sections = prose_sections or {}
    out = [front_matter(doc).rstrip("\n"), "", f"# {doc.title}", ""]
    if doc.summary.strip():
        out += [doc.summary.strip(), ""]
    for i, f in enumerate(doc.facts):
        first = i == 0
        prose = prose_sections.get(f.fact_id) if mode == "prose" else None
        body = prose_section(doc, prose, first=first) if prose else template_section(doc, f, first=first)
        out += [f"## {f.heading.strip()}", "", body, ""]
    return "\n".join(out).rstrip("\n") + "\n"


# --------------------------------------------------------------------------- prose verification
def verify_prose(fact: FactSpec, text: str, *, max_chars: int = PROSE_MAX_CHARS) -> str | None:
    """Return None if `text` is an acceptable section for `fact`, else a short failure reason."""
    if not isinstance(text, str) or not text.strip():
        return "empty"
    t = text.strip()
    if fact.text not in t:
        return "fact_not_verbatim"
    if CANARY_RE.findall(t) != [fact.canary]:
        return "extra_canary"
    if len(t) > max_chars:
        return "too_long"
    if "\n\n" in t or re.search(r"(^|\n)[ \t]*(#|---|```|[-*] )", t):
        return "markdown"
    rest = t.replace(fact.text, " ")
    if "<" in rest or ">" in rest or "http://" in rest or "https://" in rest:
        return "html_or_url"
    n_sent = len(re.findall(r"[.!?](\s|$)", t))
    if n_sent < 2:
        return "too_short"
    return None


def _prose_key(doc: DocSpec, fact: FactSpec) -> str:
    """Cache key: everything the prose depends on (changing the fact text, heading or title invalidates it)."""
    return sha256_hex("prose/v1", doc.tenant_id, doc.doc_id, doc.title, fact.fact_id, fact.heading, fact.text)


_PROSE_SCHEMA: dict[str, Any] = {
    "name": "doc_sections",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "sections": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"fact_id": {"type": "string"}, "text": {"type": "string"}},
                    "required": ["fact_id", "text"],
                },
            }
        },
        "required": ["sections"],
    },
}

_PROSE_SYSTEM = (
    "You write short passages for realistic but entirely fictional internal company documents. "
    "Reply with JSON only."
)


def prose_request(model: str, tenant: Tenant | None, doc: DocSpec, facts: Sequence[FactSpec]) -> LLMRequest:
    company = f"{tenant.name} ({tenant.industry})" if tenant else doc.tenant_id
    lines = [
        f"Company: {company}",
        f"Document title: {doc.title}",
        f"Folder: {doc.folder}",
        "",
        "Write one passage per section below. Each passage must:",
        "- be 2 to 4 sentences of plain, neutral, realistic prose that fits the section heading;",
        "- contain the REQUIRED SENTENCE exactly as given, character for character, including the reference "
        "code in parentheses;",
        "- not contain any other reference codes, headings, bullet points, markdown, HTML or URLs;",
        "- not change or contradict any number or name in the required sentence.",
        "",
        "Sections:",
    ]
    for i, f in enumerate(facts, 1):
        lines += [f"[{i}] fact_id: {f.fact_id}", f"heading: {f.heading}", f"required sentence: {f.text}", ""]
    lines.append('Return JSON: {"sections": [{"fact_id": "...", "text": "..."}]} with one entry per section.')
    return LLMRequest(
        model=model,
        messages=(
            ChatMessage(role="system", content=_PROSE_SYSTEM),
            ChatMessage(role="user", content="\n".join(lines)),
        ),
        max_tokens=300 * len(facts) + 200,
        temperature=0.7,
        response_format="json",
        json_schema=_PROSE_SCHEMA,
        purpose="datagen",
    )


def parse_prose_response(text: str) -> dict[str, str]:
    """{"sections": [{"fact_id", "text"}]} → {fact_id: text}. Tolerates ```json fences. Raises ValueError."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, flags=re.S)
    if m:
        t = m.group(1).strip()
    data = json.loads(t)
    secs = data.get("sections") if isinstance(data, dict) else None
    if not isinstance(secs, list):
        raise ValueError("no sections list")
    out: dict[str, str] = {}
    for s in secs:
        if isinstance(s, dict) and isinstance(s.get("fact_id"), str) and isinstance(s.get("text"), str):
            out.setdefault(s["fact_id"], s["text"])
    return out


# --------------------------------------------------------------------------- corpus rendering
class RenderReport(BaseModel):
    mode: RenderMode
    docs_dir: str
    spec_version: str
    docs: int = 0
    sections: int = 0
    written: int = 0  # files created or changed
    unchanged: int = 0
    pruned: list[str] = []  # stale .md files removed (doc ids)
    prose_calls: int = 0
    prose_sections: int = 0  # sections whose text came from the LLM (fresh or cached)
    prose_cached: int = 0
    template_fallbacks: int = 0
    fallback_reasons: dict[str, int] = {}
    budget_exhausted: bool = False


class _ProseBudget:
    def __init__(self, max_calls: int):
        self.max_calls = max(0, max_calls)
        self.used = 0

    def take(self) -> bool:
        if self.used >= self.max_calls:
            return False
        self.used += 1
        return True


def _load_cache(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        log.warning("ignoring unreadable prose cache")
        return {}
    return {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, str)}


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_if_changed(path: Path, text: str) -> bool:
    if path.exists() and path.read_text() == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)
    return True


async def _prose_for_doc(
    llm: LLMClient,
    settings: Settings,
    tenant: Tenant | None,
    doc: DocSpec,
    facts: Sequence[FactSpec],
    budget: _ProseBudget,
    reasons: Counter[str],
) -> tuple[dict[str, str], int]:
    """One LLM call (plus at most one call on the fallback model if the first errors or is unparseable).
    Returns ({fact_id: verified prose}, calls made)."""
    models = [settings.corpus.prose_model]
    if settings.corpus.prose_fallback_model and settings.corpus.prose_fallback_model not in models:
        models.append(settings.corpus.prose_fallback_model)
    calls = 0
    for model in models:
        if not budget.take():
            reasons["budget"] += len(facts)
            return {}, calls
        calls += 1
        try:
            resp = await llm.complete(prose_request(model, tenant, doc, facts))
            got = parse_prose_response(resp.text)
        except Exception as e:  # noqa: BLE001 — any LLM/parse failure → try the fallback model, then template
            log.warning("prose generation failed for one document (%s)", type(e).__name__)
            continue
        ok: dict[str, str] = {}
        for f in facts:
            reason = verify_prose(f, got.get(f.fact_id, ""))
            if reason is None:
                ok[f.fact_id] = got[f.fact_id].strip()
            else:
                reasons[reason] += 1
        return ok, calls
    reasons["llm_error"] += len(facts)
    return {}, calls


def _prune(docs_dir: Path, spec: CorpusSpec, keep: set[Path]) -> list[str]:
    """Remove stale rendered .md files under the spec tenants' directories (never anything else)."""
    pruned: list[str] = []
    for t in spec.tenants:
        root = docs_dir / t.tenant_id
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*.md")):
            if p.resolve() not in keep:
                p.unlink()
                pruned.append(p.stem)
    return pruned


async def render_corpus(
    settings: Settings,
    spec: CorpusSpec,
    mode: RenderMode = "template",
    llm: LLMClient | None = None,
    *,
    prune: bool = True,
) -> RenderReport:
    """Write every spec document to `<docs_dir>/<tenant>/<folder>/<doc_id>.md` (only files whose bytes change are
    rewritten). Template mode is deterministic. Prose mode needs `llm` (an LLMClient) and stays within
    `settings.corpus.prose_max_calls` (sections beyond the budget use the template)."""
    problems = validate_spec(spec)
    if problems:
        raise ConfigError("invalid corpus spec:\n  - " + "\n  - ".join(problems[:30]))
    if mode == "prose" and llm is None:
        raise ConfigError("prose mode needs an LLM client")
    docs_dir = _ensure_dir(Path(settings.corpus.docs_dir))
    report = RenderReport(mode=mode, docs_dir=str(docs_dir), spec_version=spec.spec_version)
    tenants = {t.tenant_id: t for t in spec.tenants}
    cache_path = docs_dir / PROSE_CACHE_FILE
    cache = _load_cache(cache_path) if mode == "prose" else {}
    budget = _ProseBudget(settings.corpus.prose_max_calls)
    reasons: Counter[str] = Counter()
    keep: set[Path] = set()
    for doc in spec.documents:
        sections: dict[str, str] = {}
        if mode == "prose":
            assert llm is not None
            todo = []
            for f in doc.facts:
                cached = cache.get(_prose_key(doc, f))
                if cached is not None and verify_prose(f, cached) is None:
                    sections[f.fact_id] = cached
                    report.prose_cached += 1
                else:
                    todo.append(f)
            if todo:
                got, calls = await _prose_for_doc(
                    llm, settings, tenants.get(doc.tenant_id), doc, todo, budget, reasons
                )
                report.prose_calls += calls
                for f in todo:
                    if f.fact_id in got:
                        sections[f.fact_id] = got[f.fact_id]
                        cache[_prose_key(doc, f)] = got[f.fact_id]
            report.prose_sections += len(sections)
            report.template_fallbacks += len(doc.facts) - len(sections)
        text = render_doc(doc, mode, prose_sections=sections)
        path = doc_path(docs_dir, doc)
        keep.add(path.resolve())
        if _write_if_changed(path, text):
            report.written += 1
        else:
            report.unchanged += 1
        report.docs += 1
        report.sections += len(doc.facts)
    if mode == "prose":
        _write_if_changed(
            cache_path, json.dumps(dict(sorted(cache.items())), indent=1, ensure_ascii=False) + "\n"
        )
    if prune:
        report.pruned = _prune(docs_dir, spec, keep)
    report.fallback_reasons = dict(sorted(reasons.items()))
    report.budget_exhausted = reasons.get("budget", 0) > 0
    summary = report.model_dump(mode="json", exclude={"docs_dir"})
    if mode == "template":
        summary.pop("pruned", None)  # keep the template report byte-stable across runs
        summary.pop("written", None)
        summary.pop("unchanged", None)
    _write_if_changed(docs_dir / RENDER_REPORT_FILE, canonical_json(summary) + "\n")
    log.info(
        "rendered %d docs (%s): %d written, %d prose sections, %d template fallbacks, %d LLM calls",
        report.docs,
        mode,
        report.written,
        report.prose_sections,
        report.template_fallbacks,
        report.prose_calls,
    )
    return report
