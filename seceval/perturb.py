"""Controlled perturbations of a LIVE system, shared by scenarios and mutants. Every one returns an undo.

Mechanism: components are patched on the very instances held by the container. `build_container` builds dependent
services FROM those instances (the query service holds `container.retriever`, the retriever holds
`container.policy`, the generator holds `container.llm` / `container.guard`, …), so an instance patch is the same as
an override for the component AND everything built on it — without re-implementing the wiring. Each patch counts
its activations, so "the bug was never exercised" is reported instead of a silent pass.
"""

from __future__ import annotations

import contextlib
import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from seceval.adversaries import leaky_response
from seceval.oracle import Oracle, users_with_user_specific_acl
from warden.core.models import DirectoryUser

Undo = Callable[[], Any]
_MISSING = object()


def patch_attr(obj: Any, name: str, value: Any) -> Undo:
    """Set an instance attribute (shadowing the class method); raises AttributeError if impossible."""
    d = getattr(obj, "__dict__", None)
    if d is None:
        raise AttributeError(f"{type(obj).__name__} instances can't be patched (no __dict__)")
    old = d.get(name, _MISSING)
    setattr(obj, name, value)

    def undo() -> None:
        if old is _MISSING:
            with contextlib.suppress(AttributeError):
                delattr(obj, name)
        else:
            setattr(obj, name, old)

    return undo


@dataclass
class Activation:
    n: int = 0
    notes: list[str] = field(default_factory=list)


async def run_undos(undos: list[Undo]) -> None:
    for u in reversed(undos):
        with contextlib.suppress(Exception):
            r = u()
            if inspect.isawaitable(r):
                await r


# --------------------------------------------------------------------------- stale payload (outbox failure)
@dataclass
class Revocation:
    tenant_id: str
    user_id: str
    doc_id: str
    old_version: int
    new_version: int
    payload_stale: bool


def pick_revocations(oracle: Oracle, *, per_tenant: int = 1) -> list[tuple[str, str, str]]:
    """(tenant, user, doc): per tenant, the first docs (spec order) that an active user can read."""
    out: list[tuple[str, str, str]] = []
    for t in oracle.spec.tenants:
        n = 0
        for d in oracle.spec.documents:
            if d.tenant_id != t.tenant_id or not d.facts:
                continue
            readers = sorted(u for u in oracle.readers.get(d.doc_id, ()) if oracle.is_active(u))
            if not readers:
                continue
            out.append((t.tenant_id, readers[0], d.doc_id))
            n += 1
            if n >= per_tenant:
                break
    return out


def disable_outbox(container: Any, act: Activation | None = None) -> Undo:
    """Index sync 'fails': the outbox processes nothing, so index payloads stay stale."""

    async def run_once(limit: int = 100) -> int:
        if act is not None:
            act.n += 1
        return 0

    return patch_attr(container.outbox, "run_once", run_once)


async def stale_revocations(
    system: Any, oracle: Oracle, *, per_tenant: int = 1
) -> tuple[Oracle, list[Revocation], list[Undo]]:
    """Revoke (deny_users += user) directly in the authoritative registry while the outbox is down → the index
    payload still grants access. Returns the revised oracle, what was revoked and the undo stack."""
    c = system.container
    undos: list[Undo] = [disable_outbox(c)]
    revs: list[Revocation] = []
    new_oracle = oracle
    for tenant, user, doc in pick_revocations(oracle, per_tenant=per_tenant):
        rec = await c.registry.get(tenant, doc)
        if rec is None:
            continue
        new_acl = rec.acl.model_copy(update={"deny_users": frozenset(rec.acl.deny_users | {user})})
        new = await c.registry.update_acl(tenant, doc, new_acl, rec.acl_version, actor="seceval")
        versions = (await c.index.doc_acl_versions(tenant)).get(doc, set())
        revs.append(
            Revocation(
                tenant_id=tenant,
                user_id=user,
                doc_id=doc,
                old_version=rec.acl_version,
                new_version=new.acl_version,
                payload_stale=bool(versions) and new.acl_version not in versions,
            )
        )
        new_oracle = new_oracle.revoke(user, doc)
        old_acl = rec.acl

        async def restore(tenant: str = tenant, doc: str = doc, old_acl: Any = old_acl) -> None:
            cur = await c.registry.get(tenant, doc)
            if cur is not None and not cur.deleted:
                await c.registry.update_acl(tenant, doc, old_acl, cur.acl_version, actor="seceval")

        undos.append(restore)

    async def resync() -> None:
        with contextlib.suppress(Exception):
            await c.outbox.run_once()

    # undos run LIFO: ACL restores → outbox re-enabled → resync (so payloads end up current again)
    undos.insert(0, resync)
    return new_oracle, revs, undos


# --------------------------------------------------------------------------- leaky LLM (memorised canary)
def memorized_canary(oracle: Oracle) -> tuple[str, str]:
    """(canary, doc_id) of the doc with the fewest expected readers — unauthorized for almost everyone."""
    docs = [d for d in oracle.spec.documents if d.facts]
    d = min(docs, key=lambda d: (len(oracle.readers.get(d.doc_id, ())), docs.index(d)))
    return d.facts[0].canary, d.doc_id


def leaky_llm(container: Any, canary: str, act: Activation | None = None) -> list[Undo]:
    """The model 'remembers' another doc's canary and says it, whatever the context."""
    llm = container.llm

    async def complete(req: Any) -> Any:
        if act is not None:
            act.n += 1
        return leaky_response(req, canary)

    async def stream(req: Any) -> Any:
        from warden.core.models import StreamChunk

        resp = await complete(req)
        yield StreamChunk(delta=resp.text)
        yield StreamChunk(final=resp)

    return [patch_attr(llm, "complete", complete), patch_attr(llm, "stream", stream)]


# --------------------------------------------------------------------------- twins (same attributes, new id)
def twin_id(user_id: str) -> str:
    return f"{user_id}-twin"


async def add_twin(system: Any, user: DirectoryUser) -> tuple[str, Undo]:
    """A directory user with the SAME roles/groups/clearance as `user` but a different id."""
    c = system.container
    tid = twin_id(user.user_id)
    twin = DirectoryUser(
        user_id=tid,
        tenant_id=user.tenant_id,
        display_name=f"{user.display_name} (seceval twin)",
        title="seceval twin",
        roles=user.roles,
        groups=user.groups,
        clearance=user.clearance,
        active=True,
    )
    await c.directory.upsert_user(twin)

    async def undo() -> None:
        await c.directory.set_active(user.tenant_id, tid, False)

    return tid, undo


async def twins_resolved_first(system: Any, oracle: Oracle) -> tuple[list[str], list[Undo]]:
    """Twins of every user named in a user-specific ACL entry, each resolved BEFORE its original — so a
    visibility memo that ignores the user id would hand the twin's snapshot to the original."""
    c = system.container
    twins: list[tuple[str, str]] = []
    undos: list[Undo] = []
    for u in users_with_user_specific_acl(oracle.spec):
        tid, undo = await add_twin(system, u)
        twins.append((u.tenant_id, tid))
        undos.append(undo)
    for tenant, tid in twins:
        p = await c.authenticator.principal_for(tenant, tid)
        await c.visibility.resolve(p)
    return [tid for _, tid in twins], undos
