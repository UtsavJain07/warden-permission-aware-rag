"""Deterministic hashing, canonical JSON and ids."""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any

_NAMESPACE = uuid.UUID("2b7c4d1e-9a55-4f0b-8e61-3d2f7c9a0b44")  # fixed project namespace for uuid5

GENESIS_HASH = "0" * 64


def sha256_hex(*parts: str) -> str:
    """SHA-256 over parts joined by the ASCII unit separator, so ("ab","c") != ("a","bc")."""
    h = hashlib.sha256()
    for i, p in enumerate(parts):
        if i:
            h.update(b"\x1f")
        h.update(p.encode("utf-8"))
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    """The ONE serialization used for hashing (audit chain, fingerprints, cache keys).

    Sorted keys, no whitespace, UTF-8 kept as-is. Floats are forbidden in hashed payloads by
    convention (store integers such as microseconds instead) so re-serialization is byte-stable.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def point_id(tenant_id: str, doc_id: str, position: int) -> str:
    """Deterministic Qdrant point id (UUIDv5) for chunk `position` of a document."""
    return str(uuid.uuid5(_NAMESPACE, f"{tenant_id}/{doc_id}#{position}"))
