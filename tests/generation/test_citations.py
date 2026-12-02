from __future__ import annotations

import pytest

from tests.generation.helpers import LAPTOP, PTO, make_hit
from warden.generation.citations import (
    build_citations,
    citation_numbers,
    invalid_citations,
    normalize_citations,
    parse_citations,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("PTO is 27 days [1].", [1]),
        ("PTO is 27 days 【2】.", [2]),
        ("See [doc-3] and [doc 1].", [3, 1]),
        ("Both [1, 2] say so; also [2].", [1, 2]),
        ("Mixed [Doc1; doc2] styles", [1, 2]),
        ("gpt-oss style 【1†L3-L9】", [1]),
        ("Document style [Document 2]", [2]),
        ("[1](https://evil.example) is a link, not a citation", []),
        ("Out of range [4] and [0] are ignored [1]", [1]),
        ("no citations here", []),
        ("year [2024] is not a marker", []),
    ],
)
def test_parse_citations_styles(text: str, expected: list[int]) -> None:
    assert parse_citations(text, 3) == expected


def test_citation_numbers_and_invalid() -> None:
    text = "A [1] B [9, 2] C 【0】 D [9]"
    assert citation_numbers(text) == [1, 9, 2, 0]
    assert invalid_citations(text, 2) == [0, 9]
    assert invalid_citations("ok [1] [2]", 2) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("PTO is 27 days 【1】.", "PTO is 27 days [1]."),
        ("PTO is 27 days [doc-1].", "PTO is 27 days [1]."),
        ("PTO is 27 days [1, 9].", "PTO is 27 days [1]."),
        ("PTO is 27 days [9].", "PTO is 27 days."),
        (
            "PTO is 27 days [9] and laptops are encrypted [2].",
            "PTO is 27 days and laptops are encrypted [2].",
        ),
        ("A [2; 1; 2]", "A [2, 1]"),
        ("  untouched text , spacing stays  ", "untouched text , spacing stays"),
    ],
)
def test_normalize_citations(text: str, expected: str) -> None:
    assert normalize_citations(text, 2) == expected


def test_build_citations_cited_only_ascending() -> None:
    cits = build_citations([PTO, LAPTOP], [2, 1, 2, 7])
    assert [c.n for c in cits] == [1, 2]
    c = cits[0]
    assert (c.doc_id, c.chunk_id, c.title, c.folder) == (
        "zeta-handbook",
        PTO.chunk.chunk_id,
        "Employee Handbook",
        "handbook",
    )
    assert c.classification == 0 and c.score == PTO.score
    assert c.snippet.startswith("## Paid time off Full-time employees receive 27 days")
    assert [c.n for c in build_citations([PTO, LAPTOP], [2])] == [2]


def test_build_citations_none_cited_means_all_context() -> None:
    cits = build_citations([PTO, LAPTOP], [])
    assert [(c.n, c.doc_id) for c in cits] == [(1, "zeta-handbook"), (2, "zeta-it-policy")]
    assert build_citations([PTO], [5]) == build_citations([PTO], [])


def test_snippet_is_bounded() -> None:
    cit = build_citations([make_hit(1, "x " * 1000)], [1])[0]
    assert len(cit.snippet) <= 240
