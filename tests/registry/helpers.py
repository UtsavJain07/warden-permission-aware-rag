"""Builders shared by the registry / outbox / retrieval tests."""

from __future__ import annotations

from collections.abc import Iterable

from warden.core.hashing import sha256_hex
from warden.core.models import Acl, DocumentRecord
from warden.core.protocols import Registry


def make_acl(
    tenant: str = "acme",
    classification: int = 1,
    groups: Iterable[str] = ("eng",),
    roles: Iterable[str] = (),
    users: Iterable[str] = (),
    deny: Iterable[str] = (),
) -> Acl:
    return Acl(
        tenant_id=tenant,
        classification=classification,
        allow_groups=frozenset(groups),
        allow_roles=frozenset(roles),
        allow_users=frozenset(users),
        deny_users=frozenset(deny),
    )


def make_record(
    tenant: str,
    doc_id: str,
    *,
    acl: Acl | None = None,
    title: str | None = None,
    canaries: Iterable[str] = (),
    acl_version: int = 1,
    ts: int = 1_000_000,
    kind: str = "normal",
) -> DocumentRecord:
    return DocumentRecord(
        doc_id=doc_id,
        tenant_id=tenant,
        title=title or f"Title of {doc_id}",
        folder="folder",
        path=f"data/corpus/docs/{tenant}/folder/{doc_id}.md",
        owner=f"{tenant}.owner",
        kind=kind,
        acl=acl or make_acl(tenant),
        acl_version=acl_version,
        content_sha256=sha256_hex(tenant, doc_id),
        canaries=list(canaries),
        created_at_us=ts,
        updated_at_us=ts,
    )


async def copy_records(src: Registry, dst: Registry, tenants: Iterable[str]) -> None:
    """Copy every (incl. deleted) record of `tenants` from src into dst in one upsert."""
    recs = []
    for t in tenants:
        recs += await src.list_docs(t, include_deleted=True)
    await dst.upsert_documents(recs, actor="system")
