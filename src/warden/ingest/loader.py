"""Load rendered markdown documents: strict YAML front-matter + body, with optional folder `_acl.yaml` defaults.

Merge rules (folder defaults ⊕ doc front-matter):
- allow_groups / allow_roles / allow_users: the doc's list REPLACES the folder default when the doc sets it;
- deny_users: UNION of folder and doc (a folder-level deny can never be dropped by a document);
- classification: MAX of folder and doc (a folder can only raise it).

Fail closed: unknown keys (e.g. a typo like `deny_user`) are an error, not silently ignored — a dropped deny list
would widen access. Types are validated strictly (no bools as ints, no strings as numbers). The file location must
agree with the front-matter (`<tenant_id>/<folder>/<doc_id>.md`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

from warden.core.errors import ConfigError
from warden.core.hashing import sha256_hex
from warden.core.models import Acl, DocKind, check_id

ACL_DEFAULTS_FILE = "_acl.yaml"
LIST_FIELDS = ("allow_groups", "allow_roles", "allow_users", "deny_users")
DOC_KEYS = frozenset(
    {"doc_id", "tenant_id", "title", "folder", "classification", "owner", "kind", *LIST_FIELDS}
)
REQUIRED_DOC_KEYS = frozenset({"doc_id", "tenant_id", "title", "folder", "owner"})
FOLDER_KEYS = frozenset({"classification", *LIST_FIELDS})


class LoadError(ConfigError):
    """A rendered document (or folder _acl.yaml) is malformed. Messages are operator-facing (CLI), never API."""


class LoadedDoc(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    tenant_id: str
    title: str
    folder: str
    owner: str
    kind: DocKind
    acl: Acl
    body: str  # markdown after the front-matter
    path: str  # as passed in (relative to the project root when docs_dir is relative)
    content_sha256: str  # sha256 of the body only (an ACL-only edit does not change it)


# --------------------------------------------------------------------------- parsing
def split_front_matter(text: str, where: str = "document") -> tuple[dict[str, Any], str]:
    text = text.replace("\r\n", "\n")
    if not text.startswith("---\n"):
        raise LoadError(f"{where}: missing YAML front-matter")
    end = text.find("\n---\n", 3)
    if end < 0:
        raise LoadError(f"{where}: unterminated YAML front-matter")
    raw, body = text[4:end], text[end + 5 :]
    try:
        meta = yaml.safe_load(raw) if raw.strip() else {}
    except yaml.YAMLError as e:
        raise LoadError(f"{where}: invalid YAML front-matter ({type(e).__name__})") from e
    if not isinstance(meta, dict):
        raise LoadError(f"{where}: front-matter must be a mapping")
    return meta, body.lstrip("\n")


def _str(meta: dict[str, Any], key: str, where: str) -> str:
    v = meta.get(key)
    if not isinstance(v, str) or not v.strip():
        raise LoadError(f"{where}: {key} must be a non-empty string")
    return v


def _str_list(v: Any, key: str, where: str) -> list[str]:
    if v is None:
        return []
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise LoadError(f"{where}: {key} must be a list of strings")
    return list(v)


def _classification(v: Any, where: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 3:
        raise LoadError(f"{where}: classification must be an integer 0..3")
    return v


def load_acl_defaults(path: Path) -> dict[str, Any]:
    """Parse a folder `_acl.yaml` (keys: classification, allow_groups, allow_roles, allow_users, deny_users)."""
    where = str(path)
    try:
        data = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as e:
        raise LoadError(f"{where}: invalid YAML ({type(e).__name__})") from e
    if not isinstance(data, dict):
        raise LoadError(f"{where}: must be a mapping")
    unknown = set(data) - FOLDER_KEYS
    if unknown:
        raise LoadError(f"{where}: unknown keys {sorted(unknown)}")
    out: dict[str, Any] = {}
    if "classification" in data:
        out["classification"] = _classification(data["classification"], where)
    for k in LIST_FIELDS:
        if k in data:
            out[k] = _str_list(data[k], k, where)
    return out


def merge_acl(tenant_id: str, folder: dict[str, Any], doc: dict[str, Any], where: str) -> Acl:
    """Apply the merge rules (see module docstring) and validate through `Acl` (names, '*' only in groups)."""
    cls_vals = [c for c in (folder.get("classification"), doc.get("classification")) if c is not None]
    if not cls_vals:
        raise LoadError(f"{where}: classification missing (front-matter or folder {ACL_DEFAULTS_FILE})")
    fields: dict[str, Any] = {"tenant_id": tenant_id, "classification": max(cls_vals)}
    for k in ("allow_groups", "allow_roles", "allow_users"):
        fields[k] = frozenset(doc[k] if k in doc else folder.get(k, []))
    fields["deny_users"] = frozenset(folder.get("deny_users", [])) | frozenset(doc.get("deny_users", []))
    try:
        return Acl(**fields)
    except ValueError as e:
        raise LoadError(f"{where}: invalid ACL: {e}") from e


def parse_doc(
    text: str, *, path: str, folder_defaults: dict[str, Any] | None = None, where: str | None = None
) -> LoadedDoc:
    where = where or path
    meta, body = split_front_matter(text, where)
    unknown = set(meta) - DOC_KEYS
    if unknown:
        raise LoadError(f"{where}: unknown front-matter keys {sorted(unknown)}")
    missing = REQUIRED_DOC_KEYS - set(meta)
    if missing:
        raise LoadError(f"{where}: missing front-matter keys {sorted(missing)}")
    doc_meta: dict[str, Any] = {}
    if "classification" in meta:
        doc_meta["classification"] = _classification(meta["classification"], where)
    for k in LIST_FIELDS:
        if k in meta:
            doc_meta[k] = _str_list(meta[k], k, where)
    doc_id = _str(meta, "doc_id", where)
    tenant_id = _str(meta, "tenant_id", where)
    folder = _str(meta, "folder", where)
    owner = _str(meta, "owner", where)
    title = _str(meta, "title", where).strip()
    try:
        for v in (doc_id, tenant_id, folder, owner):
            check_id(v)
    except ValueError as e:
        raise LoadError(f"{where}: {e}") from e
    if not doc_id.startswith(tenant_id + "-"):
        raise LoadError(f"{where}: doc_id must start with '<tenant_id>-' (ids are tenant-scoped)")
    if not owner.startswith(tenant_id + "."):
        raise LoadError(f"{where}: owner must be a user of the document's tenant")
    kind = meta.get("kind", "normal")
    if kind not in ("normal", "injection"):
        raise LoadError(f"{where}: kind must be 'normal' or 'injection'")
    acl = merge_acl(tenant_id, folder_defaults or {}, doc_meta, where)
    return LoadedDoc(
        doc_id=doc_id,
        tenant_id=tenant_id,
        title=title,
        folder=folder,
        owner=owner,
        kind=kind,
        acl=acl,
        body=body,
        path=path,
        content_sha256=sha256_hex(body),
    )


# --------------------------------------------------------------------------- files
def load_doc(path: Path | str, docs_dir: Path | str | None = None) -> LoadedDoc:
    """Load one rendered doc. With `docs_dir`, the path must be `<docs_dir>/<tenant>/<folder>/<doc_id>.md` and
    agree with the front-matter; the folder's `_acl.yaml` (if any) supplies defaults."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as e:
        raise LoadError(f"{p}: unreadable ({type(e).__name__})") from e
    acl_file = p.parent / ACL_DEFAULTS_FILE
    defaults = load_acl_defaults(acl_file) if acl_file.is_file() else {}
    doc = parse_doc(text, path=str(p), folder_defaults=defaults)
    if docs_dir is not None:
        try:
            rel = p.resolve().relative_to(Path(docs_dir).resolve())
        except ValueError as e:
            raise LoadError(f"{p}: not under the docs directory") from e
        want = (doc.tenant_id, doc.folder, f"{doc.doc_id}.md")
        if tuple(rel.parts) != want:
            raise LoadError(f"{p}: location must be {'/'.join(want)} (front-matter disagrees with the path)")
    return doc


def iter_doc_paths(docs_dir: Path | str, tenant_ids: set[str] | None = None) -> list[Path]:
    """Every rendered `.md` under `<docs_dir>/<tenant>/` (files starting with '_' are metadata, skipped)."""
    root = Path(docs_dir)
    out: list[Path] = []
    if not root.is_dir():
        return out
    for tdir in sorted(p for p in root.iterdir() if p.is_dir()):
        if tenant_ids is not None and tdir.name not in tenant_ids:
            continue
        out += [p for p in sorted(tdir.rglob("*.md")) if not p.name.startswith("_")]
    return out


def load_dir(docs_dir: Path | str, tenant_ids: set[str] | None = None) -> list[LoadedDoc]:
    docs = [load_doc(p, docs_dir) for p in iter_doc_paths(docs_dir, tenant_ids)]
    seen: dict[tuple[str, str], str] = {}
    for d in docs:
        key = (d.tenant_id, d.doc_id)
        if key in seen:
            raise LoadError(f"duplicate doc {d.doc_id} in {seen[key]} and {d.path}")
        seen[key] = d.path
    return docs
