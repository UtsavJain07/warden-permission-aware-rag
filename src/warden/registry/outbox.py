"""Transactional-outbox processor: propagates registry ACL changes / deletes to the vector index.

The registry writes an outbox row in the SAME transaction as every ACL change or delete. This processor applies
them to the index (no re-embedding):
  - op=set_acl    → payload from the registry's CURRENT acl/version (never from the outbox row, so out-of-order
                    or duplicate items converge to the latest state). A doc that is gone / deleted by now is
                    deleted from the index instead.
  - op=delete_doc → delete every point of (tenant, doc).
Failures are recorded with `fail_outbox` (attempt counter + a sanitized error class) and retried on the next run.
Until an item is applied the index payload is stale, but the secure retriever's authoritative recheck already
enforces the new ACL, so the eventual-consistency window cannot leak.

`reconcile(tenant)` is the safety net for lost outbox rows / manual tampering: it compares the acl_versions found
in index payloads with the registry and re-syncs drift.
"""

from __future__ import annotations

import logging
from typing import Any

from warden.core.errors import WardenError
from warden.core.models import OutboxItem
from warden.core.protocols import AppMetrics, Registry, VectorIndex

log = logging.getLogger(__name__)

_PENDING_GAUGE_LIMIT = 10_000


def _safe_error(e: BaseException) -> str:
    """Error text stored in the outbox row: our own (public-safe) messages, otherwise only the class name."""
    if isinstance(e, WardenError):
        return f"{type(e).__name__}: {e}"[:200]
    return type(e).__name__


class DefaultOutboxProcessor:
    """Implements `core.protocols.OutboxProcessor`."""

    def __init__(self, registry: Registry, index: VectorIndex, metrics: AppMetrics | None = None) -> None:
        self.registry = registry
        self.index = index
        self.metrics = metrics

    async def _apply(self, item: OutboxItem) -> None:
        rec = await self.registry.get(item.tenant_id, item.doc_id)
        if item.op == "delete_doc" or rec is None or rec.deleted:
            await self.index.delete_doc(item.tenant_id, item.doc_id)
            return
        await self.index.set_acl_payload(item.tenant_id, item.doc_id, rec.acl, rec.acl_version)

    async def run_once(self, limit: int = 100) -> int:
        done = 0
        for item in await self.registry.pending_outbox(limit):
            try:
                await self._apply(item)
            except Exception as e:  # noqa: BLE001 — record and retry on the next run
                log.warning(
                    "outbox item %d (%s) failed: %s (attempt %d)",
                    item.outbox_id,
                    item.op,
                    type(e).__name__,
                    item.attempts + 1,
                )
                try:
                    await self.registry.fail_outbox(item.outbox_id, _safe_error(e))
                except Exception as e2:  # noqa: BLE001
                    log.warning("outbox fail_outbox failed: %s", type(e2).__name__)
                continue
            await self.registry.complete_outbox(item.outbox_id)
            done += 1
        await self._report_pending()
        return done

    async def _report_pending(self) -> None:
        if self.metrics is None:
            return
        try:
            self.metrics.set_outbox_pending(len(await self.registry.pending_outbox(_PENDING_GAUGE_LIMIT)))
        except Exception as e:  # noqa: BLE001 — metrics must never break the sync
            log.debug("outbox pending gauge failed: %s", type(e).__name__)

    async def reconcile(self, tenant_id: str) -> dict[str, Any]:
        """Re-sync index payloads with the registry for ONE tenant.

        Report keys: tenant_id; checked (docs found in the index); drifted (alive docs whose payload acl_versions
        != {registry version}) → payload re-set; orphaned (points of docs that are deleted/unknown in the registry)
        → deleted; missing (alive registry docs with no points — needs re-ingest, cannot be fixed here);
        fixed (successful repairs); errors (failed repairs).
        """
        index_versions = await self.index.doc_acl_versions(tenant_id)
        records = {r.doc_id: r for r in await self.registry.list_docs(tenant_id, include_deleted=True)}
        drifted: list[str] = []
        orphaned: list[str] = []
        missing: list[str] = []
        fixed = errors = 0
        for doc_id in sorted(index_versions):
            rec = records.get(doc_id)
            try:
                if rec is None or rec.deleted:
                    orphaned.append(doc_id)
                    await self.index.delete_doc(tenant_id, doc_id)
                    fixed += 1
                elif index_versions[doc_id] != {rec.acl_version}:
                    drifted.append(doc_id)
                    await self.index.set_acl_payload(tenant_id, doc_id, rec.acl, rec.acl_version)
                    fixed += 1
            except Exception as e:  # noqa: BLE001 — keep going; report the failure count
                errors += 1
                log.warning("reconcile repair failed: %s", type(e).__name__)
        for doc_id, rec in sorted(records.items()):
            if not rec.deleted and doc_id not in index_versions:
                missing.append(doc_id)
        if self.metrics is not None:
            try:
                self.metrics.set_acl_drift(errors + len(missing))  # drift that is still unresolved
            except Exception as e:  # noqa: BLE001
                log.debug("acl drift gauge failed: %s", type(e).__name__)
        return {
            "tenant_id": tenant_id,
            "checked": len(index_versions),
            "drifted": drifted,
            "orphaned": orphaned,
            "missing": missing,
            "fixed": fixed,
            "errors": errors,
        }
