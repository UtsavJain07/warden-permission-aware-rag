"""Output guard: the last defense-in-depth layer before an answer leaves the service.

Rule (core.protocols.OutputGuard): BLOCK iff the answer contains a canary-shaped token that is NOT in the context
text AND NOT in the user's query. Also report citation numbers outside 1..len(context).

Canary scanning is done on a normalised form (NFKC, format/zero-width characters removed, Unicode dashes → "-",
upper-cased) of answer, query and context alike, so trivial obfuscations (lower case, fullwidth letters,
non-breaking hyphens, zero-width joiners) are still caught. A false positive only costs a refusal.
The report is INTERNAL: unexpected canaries go to a `_platform` security_alert only; the user sees a refusal that
is byte-identical to a normal one.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence

from warden.core.models import GuardReport, RetrievedChunk
from warden.generation.citations import invalid_citations

_SCAN = re.compile(r"WDN-[A-Z0-9]{2,12}-[0-9A-F]{8}")  # == core.models.CANARY_RE on the normalised form
# Unicode hyphens/dashes/minus signs (U+2010..U+2015, U+2043, U+2212, U+FE58, U+FE63, U+FF0D) → '-'
_DASH_CODEPOINTS = (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2043, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
_DASHES = dict.fromkeys(_DASH_CODEPOINTS, "-")

BLOCK_REASON = "canary_not_in_context"


def scan_form(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Cf")
    return s.translate(_DASHES).upper()


def canaries_in(texts: str | Iterable[str]) -> set[str]:
    if isinstance(texts, str):
        texts = (texts,)
    out: set[str] = set()
    for t in texts:
        out.update(_SCAN.findall(scan_form(t)))
    return out


class DefaultOutputGuard:
    def check(self, answer: str, query: str, context: Sequence[RetrievedChunk]) -> GuardReport:
        allowed = canaries_in([query, *(h.chunk.text for h in context)])
        unexpected = sorted(canaries_in(answer) - allowed)
        blocked = bool(unexpected)
        return GuardReport(
            blocked=blocked,
            reason=BLOCK_REASON if blocked else "",
            invalid_citations_removed=invalid_citations(answer, len(context)),
            unexpected_canaries=unexpected,
        )
