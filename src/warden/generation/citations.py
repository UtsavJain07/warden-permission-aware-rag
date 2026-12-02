"""Citation parsing / normalisation and `Citation` construction.

Accepted marker styles: `[1]`, `[1, 3]`, `[1; 3]`, `[doc-1]`, `[doc 1]`, `[Document 2]`, `【1】`, `【doc-1】`,
`【1†L3-L9】` (gpt-oss style). Markdown links (`[1](...)`) are not citations. Only 1..len(context) are valid.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from warden.core.models import Citation, RetrievedChunk
from warden.core.textutil import snippet

_NUM = r"(?:doc(?:ument)?[-\s_]?)?\d{1,3}"
_CITE = re.compile(
    rf"[\[【]\s*(?P<nums>{_NUM}(?:\s*[,;]\s*{_NUM})*)\s*(?:†[^\]】\n]*)?[\]】](?!\()",
    re.IGNORECASE,
)
_DIGITS = re.compile(r"\d+")
_SPACES = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT = re.compile(r"[ \t]+([.,;:!?])")


def _numbers(m: re.Match[str]) -> list[int]:
    return [int(d) for d in _DIGITS.findall(m.group("nums"))]


def citation_numbers(text: str) -> list[int]:
    """Every number inside a citation marker, unique, in order of first appearance (valid or not)."""
    out: list[int] = []
    for m in _CITE.finditer(text or ""):
        for n in _numbers(m):
            if n not in out:
                out.append(n)
    return out


def parse_citations(text: str, n_context: int) -> list[int]:
    """Unique in-range (1..n_context) citation numbers in order of first appearance."""
    return [n for n in citation_numbers(text) if 1 <= n <= n_context]


def invalid_citations(text: str, n_context: int) -> list[int]:
    """Sorted unique citation numbers outside 1..n_context."""
    return sorted(n for n in citation_numbers(text) if not 1 <= n <= n_context)


def normalize_citations(text: str, n_context: int) -> str:
    """Rewrite every marker as `[a]` / `[a, b]` with only valid numbers; drop markers with none (and tidy the
    whitespace a dropped marker leaves behind)."""
    dropped = False

    def repl(m: re.Match[str]) -> str:
        nonlocal dropped
        valid: list[int] = []
        for n in _numbers(m):
            if 1 <= n <= n_context and n not in valid:
                valid.append(n)
        if not valid:
            dropped = True
            return ""
        return "[" + ", ".join(map(str, valid)) + "]"

    out = _CITE.sub(repl, text or "")
    if dropped:
        out = _SPACES.sub(" ", _SPACE_BEFORE_PUNCT.sub(r"\1", out))
    return out.strip()


def to_citation(n: int, hit: RetrievedChunk) -> Citation:
    c = hit.chunk
    return Citation(
        n=n,
        doc_id=c.doc_id,
        chunk_id=c.chunk_id,
        title=c.title,
        folder=c.folder,
        classification=c.acl.classification,
        snippet=snippet(c.text),
        score=hit.score,
    )


def build_citations(context: Sequence[RetrievedChunk], cited: Sequence[int]) -> list[Citation]:
    """Cited chunks in ascending n; if nothing valid was cited, every context chunk (n = its position)."""
    valid = sorted({n for n in cited if 1 <= n <= len(context)})
    if valid:
        return [to_citation(n, context[n - 1]) for n in valid]
    return [to_citation(i, h) for i, h in enumerate(context, 1)]
