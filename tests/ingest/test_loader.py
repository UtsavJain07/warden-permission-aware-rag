from __future__ import annotations

from pathlib import Path

import pytest

from warden.ingest.loader import LoadError, load_dir, load_doc, merge_acl, parse_doc, split_front_matter

DOC = """---
doc_id: acme-x
tenant_id: acme
title: X Doc
folder: hr
classification: 1
allow_groups: [hr]
owner: acme.hana
---

# X Doc

Summary.

## A

Text (ref WDN-ACME-00000000).
"""


def _write(root: Path, rel: str, text: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def test_parse_basic() -> None:
    d = parse_doc(DOC, path="mem")
    assert (d.doc_id, d.tenant_id, d.folder, d.kind, d.owner) == (
        "acme-x",
        "acme",
        "hr",
        "normal",
        "acme.hana",
    )
    assert d.acl.classification == 1 and d.acl.allow_groups == frozenset({"hr"})
    assert d.acl.tenant_id == "acme" and not d.acl.deny_users
    assert d.body.startswith("# X Doc")
    assert len(d.content_sha256) == 64


def test_body_hash_ignores_front_matter() -> None:
    a = parse_doc(DOC, path="m")
    b = parse_doc(DOC.replace("allow_groups: [hr]", "allow_groups: [hr, eng]"), path="m")
    assert a.content_sha256 == b.content_sha256 and a.acl != b.acl


@pytest.mark.parametrize(
    ("change", "needle"),
    [
        (
            ("allow_groups: [hr]", "allow_group: [hr]"),
            "unknown front-matter keys",
        ),  # typo must not be ignored
        (("allow_groups: [hr]", "deny_user: [acme.bob]"), "unknown front-matter keys"),
        (("classification: 1", "classification: '1'"), "integer 0..3"),
        (("classification: 1", "classification: true"), "integer 0..3"),
        (("classification: 1", "classification: 7"), "integer 0..3"),
        (("classification: 1\n", ""), "classification missing"),
        (("allow_groups: [hr]", "allow_groups: hr"), "list of strings"),
        (("allow_groups: [hr]", "allow_groups: [1]"), "list of strings"),
        (("allow_groups: [hr]", "allow_users: ['*']"), "invalid ACL"),
        (("allow_groups: [hr]", "allow_groups: [HR]"), "invalid ACL"),
        (("owner: acme.hana\n", ""), "missing front-matter keys"),
        (("owner: acme.hana", "owner: globex.gail"), "owner must be a user"),
        (("doc_id: acme-x", "doc_id: globex-x"), "tenant-scoped"),
        (("doc_id: acme-x", "doc_id: Acme X"), "invalid id"),
        (("folder: hr", "folder: [hr]"), "folder must be a non-empty string"),
        (("owner: acme.hana", "owner: acme.hana\nkind: weird"), "kind must be"),
    ],
)
def test_parse_rejects(change: tuple[str, str], needle: str) -> None:
    with pytest.raises(LoadError, match=needle):
        parse_doc(DOC.replace(*change), path="mem")


@pytest.mark.parametrize(
    ("text", "needle"),
    [
        ("# no front matter\n", "missing YAML front-matter"),
        ("---\ndoc_id: x\n", "unterminated"),
        ("---\n- a\n- b\n---\nbody", "must be a mapping"),
        ("---\nkey: [unclosed\n---\nbody", "invalid YAML"),
    ],
)
def test_front_matter_errors(text: str, needle: str) -> None:
    with pytest.raises(LoadError, match=needle):
        split_front_matter(text)


def test_merge_rules() -> None:
    folder = {
        "classification": 2,
        "allow_groups": ["hr"],
        "allow_roles": ["manager"],
        "allow_users": ["acme.bob"],
        "deny_users": ["acme.carl"],
    }
    # doc lists REPLACE folder lists; deny is UNIONED; classification is MAX
    acl = merge_acl(
        "acme", folder, {"classification": 1, "allow_groups": ["eng"], "deny_users": ["acme.dora"]}, "t"
    )
    assert acl.classification == 2
    assert acl.allow_groups == frozenset({"eng"})
    assert acl.allow_roles == frozenset({"manager"})  # inherited (doc didn't set it)
    assert acl.allow_users == frozenset({"acme.bob"})
    assert acl.deny_users == frozenset({"acme.carl", "acme.dora"})
    # an explicit empty doc list replaces too (the doc author removed the grant on purpose)
    assert merge_acl("acme", folder, {"allow_users": []}, "t").allow_users == frozenset()
    # a doc can RAISE classification above the folder's
    assert merge_acl("acme", folder, {"classification": 3}, "t").classification == 3


def test_folder_acl_file_applies(tmp_path: Path) -> None:
    _write(tmp_path, "acme/hr/_acl.yaml", "classification: 2\ndeny_users: [acme.bob]\nallow_roles: [hr]\n")
    p = _write(tmp_path, "acme/hr/acme-x.md", DOC)
    d = load_doc(p, tmp_path)
    assert d.acl.classification == 2  # max(2, 1)
    assert d.acl.deny_users == frozenset({"acme.bob"})
    assert d.acl.allow_roles == frozenset({"hr"}) and d.acl.allow_groups == frozenset({"hr"})


def test_folder_acl_file_rejects_unknown_keys(tmp_path: Path) -> None:
    _write(tmp_path, "acme/hr/_acl.yaml", "tenant_id: globex\n")
    p = _write(tmp_path, "acme/hr/acme-x.md", DOC)
    with pytest.raises(LoadError, match="unknown keys"):
        load_doc(p, tmp_path)


def test_location_must_match_front_matter(tmp_path: Path) -> None:
    p = _write(tmp_path, "globex/hr/acme-x.md", DOC)  # acme doc dropped into globex's tree
    with pytest.raises(LoadError, match="location must be acme/hr/acme-x.md"):
        load_doc(p, tmp_path)
    p2 = _write(tmp_path, "acme/eng/acme-x.md", DOC)
    with pytest.raises(LoadError, match="location"):
        load_doc(p2, tmp_path)


def test_load_dir_skips_metadata_and_filters_tenants(tmp_path: Path) -> None:
    _write(tmp_path, "acme/hr/acme-x.md", DOC)
    _write(tmp_path, "acme/hr/_notes.md", "not a doc")
    _write(tmp_path, "_render_report.json", "{}")
    gdoc = DOC.replace("acme-x", "globex-x").replace("tenant_id: acme", "tenant_id: globex")
    _write(tmp_path, "globex/hr/globex-x.md", gdoc.replace("acme.hana", "globex.hal"))
    assert [d.doc_id for d in load_dir(tmp_path)] == ["acme-x", "globex-x"]
    assert [d.doc_id for d in load_dir(tmp_path, {"globex"})] == ["globex-x"]
    assert load_dir(tmp_path / "missing") == []
