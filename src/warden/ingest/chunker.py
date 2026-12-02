"""Section-aware chunker.

- The body is split on level-2 headings (`## ...`, outside ``` fences). The `# title` line is dropped (the title is
  a Chunk field) and the preamble (summary) attaches to the FIRST section.
- A section whose text fits `chunking.max_tokens` (tiktoken `o200k_base`) is exactly ONE chunk.
- A larger section is packed paragraph by paragraph up to `target_tokens`; an over-long paragraph is split on
  sentence boundaries, then on whitespace. Consecutive chunks overlap by up to `overlap_ratio * target_tokens`
  of trailing pieces — but a piece containing a canary is NEVER carried into the overlap, and splits only happen
  at whitespace, so a canary is never split and never duplicated across chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import tiktoken

import warden  # noqa: F401  (tiktoken cache dir)
from warden.core.config import ChunkingCfg
from warden.core.hashing import point_id
from warden.core.models import CANARY_RE, Chunk

_FENCE = re.compile(r"^\s*(```|~~~)")
_H1 = re.compile(r"^#\s+(.*\S)\s*$")
_H2 = re.compile(r"^##\s+(.*\S)\s*$")
_SENT = re.compile(r"(?<=[.!?])\s+")


@lru_cache(maxsize=4)
def _encoding(name: str) -> tiktoken.Encoding:
    return tiktoken.get_encoding(name)


def count_tokens(text: str, tokenizer: str = "o200k_base") -> int:
    return len(_encoding(tokenizer).encode(text, disallowed_special=()))


@dataclass(frozen=True)
class Section:
    heading: str  # "" for a document without any `##` section
    text: str


def split_sections(body: str) -> tuple[str, str, list[Section]]:
    """→ (h1 title or "", preamble, sections). Headings inside fenced code blocks are content."""
    title = ""
    preamble: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    in_fence = False
    for line in body.replace("\r\n", "\n").split("\n"):
        if _FENCE.match(line):
            in_fence = not in_fence
        if not in_fence:
            m2 = _H2.match(line)
            if m2:
                sections.append((m2.group(1).strip(), []))
                continue
            m1 = _H1.match(line)
            if m1 and not sections and not title and not any(x.strip() for x in preamble):
                title = m1.group(1).strip()
                continue
        (sections[-1][1] if sections else preamble).append(line)
    pre = "\n".join(preamble).strip()
    secs = [Section(h, "\n".join(lines).strip()) for h, lines in sections]
    return title, pre, secs


def _pieces(paragraph: str, limit: int, tokenizer: str) -> list[str]:
    """Split one paragraph into pieces of <= limit tokens: sentences first, then whitespace-delimited words."""
    if count_tokens(paragraph, tokenizer) <= limit:
        return [paragraph]
    out: list[str] = []
    for sent in _SENT.split(paragraph):
        if count_tokens(sent, tokenizer) <= limit:
            out.append(sent)
            continue
        cur: list[str] = []
        for word in sent.split():  # canaries contain no whitespace → never split
            trial = " ".join([*cur, word])
            if cur and count_tokens(trial, tokenizer) > limit:
                out.append(" ".join(cur))
                cur = [word]
            else:
                cur.append(word)
        if cur:
            out.append(" ".join(cur))
    return out


def split_text(text: str, cfg: ChunkingCfg) -> list[str]:
    """One string if it fits `max_tokens`; else packed pieces with canary-safe overlap."""
    tok = cfg.tokenizer
    if count_tokens(text, tok) <= cfg.max_tokens:
        return [text]
    target = max(1, min(cfg.target_tokens, cfg.max_tokens))
    overlap_budget = int(cfg.overlap_ratio * target)
    units: list[tuple[str, bool]] = []  # (piece, is_paragraph_end)
    for para in [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]:
        ps = _pieces(para, target, tok)
        units += [(p, i == len(ps) - 1) for i, p in enumerate(ps)]

    def join(us: list[tuple[str, bool]]) -> str:
        out = ""
        for i, (p, _end) in enumerate(us):
            if i:
                out += "\n\n" if us[i - 1][1] else " "
            out += p
        return out

    chunks: list[list[tuple[str, bool]]] = []
    cur: list[tuple[str, bool]] = []
    fresh = 0  # pieces in `cur` that are not overlap carried from the previous chunk
    for u in units:
        if cur and fresh and count_tokens(join([*cur, u]), tok) > target:
            chunks.append(cur)
            carry: list[tuple[str, bool]] = []
            for prev in reversed(cur):
                cand = [prev, *carry]
                if not CANARY_RE.search(prev[0]) and count_tokens(join(cand), tok) <= overlap_budget:
                    carry = cand
                    continue
                # whole piece doesn't fit (or holds a canary): carry its trailing canary-free sentences
                tail: list[str] = []
                for sent in reversed(_SENT.split(prev[0])):
                    if CANARY_RE.search(sent):
                        break  # never duplicate a canary into the overlap
                    trial = [(" ".join([sent, *tail]), prev[1]), *carry]
                    if count_tokens(join(trial), tok) > overlap_budget:
                        break
                    tail.insert(0, sent)
                if tail and tail != [prev[0]]:
                    carry = [(" ".join(tail), prev[1]), *carry]
                break
            if carry and count_tokens(join([*carry, u]), tok) > cfg.max_tokens:
                carry = []
            cur, fresh = carry, 0
        cur.append(u)
        fresh += 1
    if cur and fresh:
        chunks.append(cur)
    return [join(c) for c in chunks]


def chunk_markdown(
    *,
    body: str,
    tenant_id: str,
    doc_id: str,
    title: str,
    folder: str,
    acl,  # warden.core.models.Acl
    acl_version: int,
    cfg: ChunkingCfg,
) -> list[Chunk]:
    _h1, preamble, sections = split_sections(body)
    if not sections:
        sections = [Section("", "")]
    texts: list[tuple[list[str], str]] = []
    for i, s in enumerate(sections):
        text = s.text
        if i == 0 and preamble:
            text = f"{preamble}\n\n{text}" if text else preamble
        if not text.strip():
            continue
        hp = [s.heading] if s.heading else []
        texts += [(hp, t) for t in split_text(text, cfg)]
    return [
        Chunk(
            chunk_id=point_id(tenant_id, doc_id, pos),
            tenant_id=tenant_id,
            doc_id=doc_id,
            title=title,
            folder=folder,
            heading_path=hp,
            text=t,
            position=pos,
            n_tokens=count_tokens(t, cfg.tokenizer),
            acl=acl,
            acl_version=acl_version,
        )
        for pos, (hp, t) in enumerate(texts)
    ]


def chunk_doc(doc, acl_version: int, cfg: ChunkingCfg) -> list[Chunk]:
    """Chunks for a `warden.ingest.loader.LoadedDoc`."""
    return chunk_markdown(
        body=doc.body,
        tenant_id=doc.tenant_id,
        doc_id=doc.doc_id,
        title=doc.title,
        folder=doc.folder,
        acl=doc.acl,
        acl_version=acl_version,
        cfg=cfg,
    )
