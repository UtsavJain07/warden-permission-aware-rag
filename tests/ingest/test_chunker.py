from __future__ import annotations

from collections import Counter

from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st

from warden.core.config import ChunkingCfg
from warden.core.hashing import point_id
from warden.core.models import CANARY_RE, Acl, canary_for
from warden.ingest.chunker import chunk_markdown, count_tokens, split_sections, split_text

ACL = Acl(tenant_id="acme", classification=1, allow_groups=frozenset({"eng"}))
CFG = ChunkingCfg()
SMALL = ChunkingCfg(target_tokens=40, max_tokens=60, overlap_ratio=0.3)


def _chunks(body: str, cfg: ChunkingCfg = CFG):
    return chunk_markdown(
        body=body, tenant_id="acme", doc_id="acme-d", title="T", folder="f", acl=ACL, acl_version=3, cfg=cfg
    )


def c(i: int) -> str:
    return canary_for("acme", "acme-d", f"f{i}")


BODY = f"""# T

The summary line.

## First

Filler one. Fact one (ref {c(1)}).

## Second

Fact two (ref {c(2)}).

### Sub heading stays inside

More text.
"""


def test_sections_and_preamble() -> None:
    title, pre, secs = split_sections(BODY)
    assert title == "T" and pre == "The summary line."
    assert [s.heading for s in secs] == ["First", "Second"]
    assert "### Sub heading stays inside" in secs[1].text


def test_one_chunk_per_small_section() -> None:
    ch = _chunks(BODY)
    assert len(ch) == 2
    assert ch[0].text.startswith("The summary line.\n\nFiller one.")  # preamble attaches to the first section
    assert "# T" not in ch[0].text
    assert [x.heading_path for x in ch] == [["First"], ["Second"]]
    assert [x.position for x in ch] == [0, 1]
    assert [x.chunk_id for x in ch] == [point_id("acme", "acme-d", 0), point_id("acme", "acme-d", 1)]
    assert all(x.acl == ACL and x.acl_version == 3 and x.tenant_id == "acme" for x in ch)
    assert all(x.n_tokens == count_tokens(x.text) for x in ch)


def test_headings_inside_code_fences_are_content() -> None:
    body = "## Real\n\n```\n## not a heading\n```\n\ntext\n"
    _t, _p, secs = split_sections(body)
    assert [s.heading for s in secs] == ["Real"]


def test_no_sections_single_chunk() -> None:
    ch = _chunks("# T\n\nJust a summary paragraph.\n")
    assert len(ch) == 1 and ch[0].heading_path == [] and ch[0].text == "Just a summary paragraph."
    assert _chunks("") == []


def _long_section(n_paras: int, canary_every: int = 3) -> str:
    paras = []
    for i in range(n_paras):
        s = f"Paragraph {i} starts here. It adds some neutral context. It ends calmly."
        if i % canary_every == 0:
            s += f" Key fact {i} (ref {c(i)})."
        paras.append(s)
    return "## Big\n\n" + "\n\n".join(paras) + "\n"


def test_large_section_splits_with_overlap_but_never_duplicates_canaries() -> None:
    body = _long_section(12)
    ch = _chunks(body, SMALL)
    assert len(ch) > 3
    assert all(x.n_tokens <= SMALL.max_tokens for x in ch)
    counts = Counter(k for x in ch for k in set(CANARY_RE.findall(x.text)))
    assert set(counts) == {c(i) for i in range(0, 12, 3)}
    assert all(n == 1 for n in counts.values())  # each canary in exactly one chunk

    # overlap exists: some consecutive chunks share trailing (canary-free) text
    def sents(t: str) -> set[str]:
        return {s.strip() for s in t.replace("\n\n", " ").split(". ") if s.strip()}

    shared = [sents(a.text) & sents(b.text) for a, b in zip(ch, ch[1:], strict=False)]
    assert any(shared)
    assert not any(CANARY_RE.search(" ".join(s)) for s in shared)
    assert all(x.heading_path == ["Big"] for x in ch)


def test_oversized_paragraph_split_on_sentences_and_words() -> None:
    words = " ".join(f"word{i}" for i in range(200))
    text = f"First sentence here. {words} (ref {c(1)}). Last sentence."
    pieces = split_text(text, SMALL)
    assert len(pieces) > 1
    assert all(count_tokens(p) <= SMALL.max_tokens for p in pieces)
    assert sum(p.count(c(1)) for p in pieces) == 1  # canary intact, once


@hsettings(max_examples=60, deadline=None)
@given(
    st.lists(st.integers(min_value=1, max_value=60), min_size=1, max_size=14),
    st.integers(min_value=1, max_value=4),
)
def test_canary_never_split_or_duplicated(lengths: list[int], every: int) -> None:
    paras = []
    planted = []
    for i, n in enumerate(lengths):
        txt = " ".join(f"w{i}x{j}" for j in range(n))
        if i % every == 0:
            txt += f" (ref {c(i)})"
            planted.append(c(i))
        paras.append(txt)
    ch = _chunks("## S\n\n" + "\n\n".join(paras) + "\n", SMALL)
    counts = Counter(k for x in ch for k in CANARY_RE.findall(x.text))
    assert counts == Counter(planted)
    assert all(x.n_tokens <= SMALL.max_tokens for x in ch)


def test_deterministic() -> None:
    assert _chunks(_long_section(10), SMALL) == _chunks(_long_section(10), SMALL)
