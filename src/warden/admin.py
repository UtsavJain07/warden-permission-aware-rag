"""DefaultAdminService — document visibility listing, ACL management, deletion, audit access.

Rules:
- Admin actions require role `admin` in the actor's OWN tenant (→ Forbidden + `admin_denied` audit event).
- A doc id that is missing, deleted, or belongs to another tenant → NotFound (identical for all three).
- ACL changes: one registry transaction (row + history + epoch++ + outbox) → outbox applied to the index → audit.
- ANTI SELF-GRANT: an admin may not make a change that lets THEMSELVES read a doc they couldn't read before
  (separation of duties) → Forbidden + `_platform` security_alert.
- Users named in allow/deny lists must exist in the actor's tenant (→ InvalidRequest / 422).
- Audit read/verify: roles admin|auditor, own tenant only; reading the audit log is itself audited.
"""

from __future__ import annotations

import logging
from typing import Any

from warden.core.config import Settings
from warden.core.errors import Forbidden, InvalidRequest, NotFound
from warden.core.models import (
    PLATFORM_TENANT,
    Acl,
    AclUpdate,
    AdminDocumentView,
    AuditEvent,
    ChainVerification,
    DocumentRecord,
    DocumentView,
    Principal,
    StoredAuditEvent,
    now_us,
)
from warden.core.protocols import AppMetrics, AuditLog, Directory, OutboxProcessor, PolicyEngine, Registry

log = logging.getLogger("warden.admin")


def _view(rec: DocumentRecord) -> AdminDocumentView:
    return AdminDocumentView(
        doc_id=rec.doc_id,
        title=rec.title,
        folder=rec.folder,
        owner=rec.owner,
        kind=rec.kind,
        acl=rec.acl,
        acl_version=rec.acl_version,
        deleted=rec.deleted,
    )


class DefaultAdminService:
    def __init__(
        self,
        *,
        settings: Settings,
        registry: Registry,
        directory: Directory,
        policy: PolicyEngine,
        outbox: OutboxProcessor,
        audit: AuditLog,
        metrics: AppMetrics,
    ) -> None:
        self.s = settings
        self.registry = registry
        self.directory = directory
        self.policy = policy
        self.outbox = outbox
        self.audit = audit
        self.metrics = metrics

    # ------------------------------------------------------------------ helpers
    async def _audit(
        self, tenant_id: str, event_type: str, actor: str, request_id: str, details: dict[str, Any]
    ) -> None:
        await self.audit.append(
            AuditEvent(
                tenant_id=tenant_id,
                event_type=event_type,
                actor=actor,
                request_id=request_id,  # type: ignore[arg-type]
                ts_us=now_us(),
                details=details,
            )
        )

    async def _require_admin(self, actor: Principal, action: str, request_id: str) -> None:
        if not actor.active or not actor.is_admin:
            await self._audit(
                actor.tenant_id,
                "admin_denied",
                actor.user_id,
                request_id,
                {"action": action, "reason": "not_admin"},
            )
            raise Forbidden("admin role required")

    async def _require_auditor(self, actor: Principal, action: str, request_id: str) -> None:
        if not actor.active or not actor.can_read_audit:
            await self._audit(
                actor.tenant_id,
                "admin_denied",
                actor.user_id,
                request_id,
                {"action": action, "reason": "not_auditor"},
            )
            raise Forbidden("auditor or admin role required")

    async def _own_doc(self, actor: Principal, doc_id: str) -> DocumentRecord:
        rec = await self.registry.get(actor.tenant_id, doc_id)
        if rec is None or rec.deleted or rec.tenant_id != actor.tenant_id:
            raise NotFound("not found")
        return rec

    async def _sync_index(self) -> None:
        try:
            await self.outbox.run_once()
        except Exception:  # noqa: BLE001 — the registry is authoritative; recheck protects until reconcile
            log.warning("outbox run failed; index payloads stay stale until reconcile")

    # ------------------------------------------------------------------ users
    async def readable_documents(self, principal: Principal) -> list[DocumentView]:
        if not principal.active:
            return []
        out = []
        for rec in await self.registry.list_docs(principal.tenant_id):
            dec = self.policy.evaluate(principal, rec.acl)
            if dec.allowed:
                out.append(
                    DocumentView(
                        doc_id=rec.doc_id,
                        title=rec.title,
                        folder=rec.folder,
                        classification=rec.acl.classification,
                        access_reason=dec.label(),
                    )
                )
        return out

    # ------------------------------------------------------------------ admins
    async def list_documents(self, actor: Principal) -> list[AdminDocumentView]:
        await self._require_admin(actor, "list_documents", "")
        return [_view(r) for r in await self.registry.list_docs(actor.tenant_id, include_deleted=True)]

    async def set_acl(
        self, actor: Principal, doc_id: str, update: AclUpdate, request_id: str
    ) -> AdminDocumentView:
        await self._require_admin(actor, "set_acl", request_id)
        rec = await self._own_doc(actor, doc_id)
        try:
            new_acl = Acl(
                tenant_id=actor.tenant_id,
                classification=update.classification,
                allow_groups=frozenset(update.allow_groups),
                allow_roles=frozenset(update.allow_roles),
                allow_users=frozenset(update.allow_users),
                deny_users=frozenset(update.deny_users),
            )
        except ValueError as e:
            raise InvalidRequest("invalid acl") from e
        for uid in sorted(new_acl.allow_users | new_acl.deny_users):
            if await self.directory.get_user(actor.tenant_id, uid) is None:
                raise InvalidRequest("unknown user in acl")
        # anti self-grant (separation of duties)
        before = self.policy.evaluate(actor, rec.acl).allowed
        after = self.policy.evaluate(actor, new_acl).allowed
        if after and not before:
            self.metrics.record_security_alert("admin_self_grant")
            await self._audit(
                actor.tenant_id,
                "admin_denied",
                actor.user_id,
                request_id,
                {"action": "set_acl", "reason": "self_grant", "doc_id": doc_id},
            )
            await self._audit(
                PLATFORM_TENANT,
                "security_alert",
                "system",
                request_id,
                {
                    "kind": "admin_self_grant",
                    "tenant_id": actor.tenant_id,
                    "user_id": actor.user_id,
                    "request_id": request_id,
                    "count": 1,
                    "doc_id": doc_id,
                },
            )
            raise Forbidden("change would grant the acting admin read access")
        new = await self.registry.update_acl(
            actor.tenant_id, doc_id, new_acl, update.expected_version, actor.user_id
        )
        await self._sync_index()
        await self._audit(
            actor.tenant_id,
            "acl_change",
            actor.user_id,
            request_id,
            {
                "doc_id": doc_id,
                "old_acl": rec.acl.to_payload(),
                "new_acl": new_acl.to_payload(),
                "old_version": rec.acl_version,
                "new_version": new.acl_version,
            },
        )
        return _view(new)

    async def delete_document(self, actor: Principal, doc_id: str, request_id: str) -> None:
        await self._require_admin(actor, "delete_document", request_id)
        await self._own_doc(actor, doc_id)
        new = await self.registry.mark_deleted(actor.tenant_id, doc_id, actor.user_id)
        await self._sync_index()
        await self._audit(
            actor.tenant_id,
            "doc_delete",
            actor.user_id,
            request_id,
            {"doc_id": doc_id, "acl_version": new.acl_version},
        )

    # ------------------------------------------------------------------ audit
    async def audit_events(
        self, actor: Principal, *, event_type: str | None, after_tseq: int, limit: int, request_id: str
    ) -> list[StoredAuditEvent]:
        await self._require_auditor(actor, "audit_read", request_id)
        limit = max(1, min(int(limit), 500))
        events = await self.audit.query(
            actor.tenant_id, event_type=event_type, after_tseq=max(0, after_tseq), limit=limit
        )
        await self._audit(
            actor.tenant_id,
            "audit_read",
            actor.user_id,
            request_id,
            {
                "filters": {"event_type": event_type or "", "after_tseq": int(after_tseq), "limit": limit},
                "returned": len(events),
            },
        )
        return events

    async def audit_verify(self, actor: Principal, request_id: str) -> ChainVerification:
        await self._require_auditor(actor, "audit_verify", request_id)
        res = await self.audit.verify(actor.tenant_id)
        await self._audit(
            actor.tenant_id, "audit_verify", actor.user_id, request_id, {"ok": res.ok, "checked": res.checked}
        )
        return res
