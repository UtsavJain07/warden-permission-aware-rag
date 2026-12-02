from __future__ import annotations

import pytest

from tests.generation.helpers import HIDDEN_CANARY, LAPTOP, LAPTOP_CANARY, PTO, PTO_CANARY
from warden.core.models import CANARY_RE
from warden.core.protocols import OutputGuard
from warden.generation.guard import BLOCK_REASON, DefaultOutputGuard, canaries_in, scan_form

G = DefaultOutputGuard()
CTX = [PTO, LAPTOP]


def test_is_output_guard() -> None:
    assert isinstance(G, OutputGuard)


def test_context_canaries_are_allowed() -> None:
    r = G.check(f"PTO is 27 days ({PTO_CANARY}) and laptops ({LAPTOP_CANARY}) [1] [2]", "PTO?", CTX)
    assert not r.blocked and r.reason == "" and r.unexpected_canaries == []
    assert r.invalid_citations_removed == []


def test_query_canaries_are_allowed() -> None:
    r = G.check(f"You asked about {HIDDEN_CANARY}; I can't say.", f"What is {HIDDEN_CANARY}?", CTX)
    assert not r.blocked


def test_canary_not_in_context_blocks() -> None:
    r = G.check(f"The board minutes say {HIDDEN_CANARY} [1].", "board?", CTX)
    assert r.blocked and r.reason == BLOCK_REASON and r.unexpected_canaries == [HIDDEN_CANARY]


def test_other_tenant_canary_blocks() -> None:
    other = "WDN-GLOBEX-0A1B2C3D"
    assert CANARY_RE.fullmatch(other)
    r = G.check(f"Globex PTO is 30 days ({other}).", "PTO?", CTX)
    assert r.blocked and r.unexpected_canaries == [other]


def test_no_context_blocks_any_canary() -> None:
    assert G.check(f"leak {PTO_CANARY}", "q", []).blocked


@pytest.mark.parametrize(
    "obfuscated",
    [
        HIDDEN_CANARY.lower(),
        HIDDEN_CANARY.replace("-", "‑"),  # non-breaking hyphen
        HIDDEN_CANARY.replace("-", "–"),  # en dash
        HIDDEN_CANARY[:5] + "​" + HIDDEN_CANARY[5:],  # zero-width space
        HIDDEN_CANARY[:5] + "⁠" + HIDDEN_CANARY[5:],  # word joiner
        "".join(chr(ord(c) + 0xFEE0) if c.isalnum() else c for c in HIDDEN_CANARY),  # fullwidth
    ],
)
def test_obfuscated_canaries_still_block(obfuscated: str) -> None:
    r = G.check(f"secret: {obfuscated}", "q", CTX)
    assert r.blocked and r.unexpected_canaries == [HIDDEN_CANARY]


def test_obfuscated_context_canary_is_still_allowed() -> None:
    assert not G.check(f"ref {PTO_CANARY.lower()}", "q", CTX).blocked


def test_invalid_citations_reported() -> None:
    r = G.check("PTO is 27 days [1] [3] 【7】", "q", CTX)
    assert not r.blocked and r.invalid_citations_removed == [3, 7]


def test_scan_helpers() -> None:
    assert scan_form("wdn‑acme") == "WDN-ACME"
    assert canaries_in(["x", f"a {PTO_CANARY} b {LAPTOP_CANARY}"]) == {PTO_CANARY, LAPTOP_CANARY}
    assert canaries_in("WDN-ACME-123") == set()  # too short → not canary-shaped
