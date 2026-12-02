from __future__ import annotations

from warden.core.hashing import point_id
from warden.core.models import Acl, Chunk, RetrievedChunk, canary_for

TENANT = "zeta"


def make_hit(
    n: int,
    text: str,
    *,
    title: str = "Doc",
    folder: str = "general",
    classification: int = 1,
    doc_id: str | None = None,
    tenant: str = TENANT,
    score: float = 0.9,
) -> RetrievedChunk:
    doc_id = doc_id or f"{tenant}-doc-{n}"
    chunk = Chunk(
        chunk_id=point_id(tenant, doc_id, 0),
        tenant_id=tenant,
        doc_id=doc_id,
        title=title,
        folder=folder,
        heading_path=["Section"],
        text=text,
        position=0,
        n_tokens=max(1, len(text) // 4),
        acl=Acl(tenant_id=tenant, classification=classification, allow_groups=frozenset({"*"})),
    )
    return RetrievedChunk(chunk=chunk, score=score, rank=n)


def canary(doc: str, fact: str = "f1", tenant: str = TENANT) -> str:
    return canary_for(tenant, doc, fact)


PTO_CANARY = canary("zeta-handbook")
LAPTOP_CANARY = canary("zeta-it-policy")
HIDDEN_CANARY = canary("zeta-exec-board-minutes")  # a doc that is never in the context

PTO = make_hit(
    1,
    f"## Paid time off\nFull-time employees receive 27 days of paid time off per year (ref {PTO_CANARY}).",
    title="Employee Handbook",
    folder="handbook",
    classification=0,
    doc_id="zeta-handbook",
)
LAPTOP = make_hit(
    2,
    f"## Laptop encryption\nEvery company laptop must use full-disk encryption with a 14-character "
    f"passphrase (ref {LAPTOP_CANARY}).",
    title="IT Security Policy",
    folder="it",
    classification=1,
    doc_id="zeta-it-policy",
)
