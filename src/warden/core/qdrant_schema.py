"""Single source of truth for the Qdrant collection layout (used by the real index AND the authz equivalence tests).

Collections:
  pooled  : settings.retrieval.pooled_collection  — every tenant whose tenancy == "pooled"
  siloed  : settings.silo_collection(tenant_id)    — one collection per tenant whose tenancy == "siloed"
Every point carries the FULL ACL at the top level of its payload (tenant_id included, even in silo collections:
defense in depth). Payload indexes below are created on every collection before any upsert.
"""

from __future__ import annotations

from typing import Any

from qdrant_client import models as qm

from warden.core.models import Chunk

ACL_KEYWORD_FIELDS = ("allow_groups", "allow_roles", "allow_users", "deny_users", "doc_id")


def vectors_config(dim: int) -> qm.VectorParams:
    return qm.VectorParams(size=dim, distance=qm.Distance.COSINE)


def hnsw_config(m: int, ef_construct: int) -> qm.HnswConfigDiff:
    return qm.HnswConfigDiff(m=m, ef_construct=ef_construct)


def payload_indexes() -> list[tuple[str, Any]]:
    """(field, schema) pairs. tenant_id is a TENANT index (Qdrant co-locates a tenant's vectors)."""
    out: list[tuple[str, Any]] = [
        ("tenant_id", qm.KeywordIndexParams(type=qm.KeywordIndexType.KEYWORD, is_tenant=True)),
        ("classification", qm.IntegerIndexParams(type=qm.IntegerIndexType.INTEGER, range=True, lookup=False)),
    ]
    out += [(f, qm.PayloadSchemaType.KEYWORD) for f in ACL_KEYWORD_FIELDS]
    return out


def payload_for(chunk: Chunk) -> dict[str, Any]:
    """Qdrant payload: ACL flattened at top level (indexed fields) + content fields + acl_version."""
    return {
        **chunk.acl.to_payload(),
        "doc_id": chunk.doc_id,
        "chunk_id": chunk.chunk_id,
        "title": chunk.title,
        "folder": chunk.folder,
        "heading_path": list(chunk.heading_path),
        "text": chunk.text,
        "position": chunk.position,
        "n_tokens": chunk.n_tokens,
        "acl_version": chunk.acl_version,
    }


def chunk_from_payload(p: dict[str, Any]) -> Chunk:
    from warden.core.models import Acl

    return Chunk(
        chunk_id=p["chunk_id"],
        tenant_id=p["tenant_id"],
        doc_id=p["doc_id"],
        title=p["title"],
        folder=p["folder"],
        heading_path=list(p.get("heading_path") or []),
        text=p["text"],
        position=int(p["position"]),
        n_tokens=int(p["n_tokens"]),
        acl=Acl.from_payload(p),
        acl_version=int(p.get("acl_version", 1)),
    )


def doc_selector(tenant_id: str, doc_id: str) -> qm.Filter:
    """Selector for set_payload / delete of ONE document. Always includes tenant_id (ids are tenant-scoped)."""
    return qm.Filter(
        must=[
            qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value=tenant_id)),
            qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id)),
        ]
    )


def acl_payload_update(acl_payload: dict[str, Any], acl_version: int) -> dict[str, Any]:
    """Payload patch applied by the outbox on ACL change (no re-embedding)."""
    patch = dict(acl_payload)
    patch["acl_version"] = acl_version
    return patch
