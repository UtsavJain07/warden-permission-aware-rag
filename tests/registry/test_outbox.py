"""DefaultOutboxProcessor: run_once (apply / retry) and reconcile (drift repair), over both registries."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from warden.core.errors import RetrievalError
from warden.core.hashing import point_id
from warden.core.models import Chunk
from warden.core.protocols import Registry
from warden.registry.outbox import DefaultOutboxProcessor
from warden.registry.sqlite_registry import SqliteRegistry
from warden.testing.fakes import InMemoryVectorIndex, NoopMetrics
from warden.testing.world import FakeWorld

from .helpers import copy_records, make_acl, make_record

TENANTS = ("acme", "globex", "initech")
RUNBOOK = "acme-eng-runbook"
HANDBOOK = "acme-handbook"


class FlakyIndex:
    """Wraps a VectorIndex; the next `fail_times` writes raise `exc`."""

    def __init__(self, inner: InMemoryVectorIndex, exc: Exception, fail_times: int = 1) -> None:
        self.inner, self.exc, self.fail_left = inner, exc, fail_times

    def _maybe_fail(self) -> None:
        if self.fail_left > 0:
            self.fail_left -= 1
            raise self.exc

    async def set_acl_payload(self, *a: Any) -> int:
        self._maybe_fail()
        return await self.inner.set_acl_payload(*a)

    async def delete_doc(self, *a: Any) -> int:
        self._maybe_fail()
        return await self.inner.delete_doc(*a)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


@pytest.fixture(params=["memory", "sqlite"])
async def reg(request: pytest.FixtureRequest, world: FakeWorld, tmp_path: Path) -> AsyncIterator[Registry]:
    if request.param == "memory":
        yield world.registry
        return
    sql = SqliteRegistry(tmp_path / "outbox.sqlite")
    await copy_records(world.registry, sql, TENANTS)
    yield sql
    await sql.aclose()


def _payloads(index: InMemoryVectorIndex, tenant: str, doc: str) -> list[dict[str, Any]]:
    col = index.points[index.collection_for(tenant)]
    return [p for _v, p in col.values() if p["tenant_id"] == tenant and p["doc_id"] == doc]


async def test_run_once_applies_current_registry_state(reg: Registry, world: FakeWorld) -> None:
    v1 = await reg.get("acme", RUNBOOK)
    hr = make_acl("acme", 1, groups=("hr",))
    fin = make_acl("acme", 2, groups=("fin",), deny=("acme.alice",))
    await reg.update_acl("acme", RUNBOOK, hr, v1.acl_version, actor="acme.adam")
    await reg.update_acl("acme", RUNBOOK, fin, v1.acl_version + 1, actor="acme.adam")
    assert len(await reg.pending_outbox()) == 2
    assert {p["acl_version"] for p in _payloads(world.index, "acme", RUNBOOK)} == {1}  # stale until run

    proc = DefaultOutboxProcessor(reg, world.index)
    assert await proc.run_once() == 2
    assert await reg.pending_outbox() == []
    for p in _payloads(world.index, "acme", RUNBOOK):
        assert p["acl_version"] == 3  # both items converge to the CURRENT registry state
        assert {k: p[k] for k in fin.to_payload()} == fin.to_payload()
    # other docs untouched
    assert {p["acl_version"] for p in _payloads(world.index, "acme", HANDBOOK)} == {1}


async def test_run_once_deletes_points(reg: Registry, world: FakeWorld) -> None:
    n0 = await world.index.count("acme")
    await reg.mark_deleted("acme", HANDBOOK, actor="acme.adam")
    assert await DefaultOutboxProcessor(reg, world.index).run_once() == 1
    assert _payloads(world.index, "acme", HANDBOOK) == []
    assert await world.index.count("acme") == n0 - 1


async def test_set_acl_item_for_a_since_deleted_doc_deletes(reg: Registry, world: FakeWorld) -> None:
    v = (await reg.get("acme", RUNBOOK)).acl_version
    await reg.update_acl("acme", RUNBOOK, make_acl("acme", 0, groups=("*",)), v, actor="acme.adam")
    await reg.mark_deleted("acme", RUNBOOK, actor="acme.adam")
    assert await DefaultOutboxProcessor(reg, world.index).run_once() == 2
    assert _payloads(world.index, "acme", RUNBOOK) == []


async def test_failures_are_recorded_and_retried(reg: Registry, world: FakeWorld) -> None:
    v = (await reg.get("acme", RUNBOOK)).acl_version
    await reg.update_acl("acme", RUNBOOK, make_acl("acme", 1, groups=("hr",)), v, actor="acme.adam")
    flaky = FlakyIndex(world.index, RetrievalError("index unavailable"))
    metrics = NoopMetrics()
    proc = DefaultOutboxProcessor(reg, flaky, metrics=metrics)

    assert await proc.run_once() == 0
    [item] = await reg.pending_outbox()
    assert item.attempts == 1 and item.last_error == "RetrievalError: index unavailable"
    assert {p["acl_version"] for p in _payloads(world.index, "acme", RUNBOOK)} == {1}
    assert metrics.calls[-1] == ("set_outbox_pending", (1,))

    assert await proc.run_once() == 1
    assert await reg.pending_outbox() == []
    assert {p["acl_version"] for p in _payloads(world.index, "acme", RUNBOOK)} == {v + 1}
    assert metrics.calls[-1] == ("set_outbox_pending", (0,))


async def test_foreign_exception_text_is_not_stored(reg: Registry, world: FakeWorld) -> None:
    await reg.mark_deleted("acme", HANDBOOK, actor="acme.adam")
    exc = RuntimeError("Collection `warden_pooled` filter {'tenant_id': 'globex'} doc globex-secret")
    assert await DefaultOutboxProcessor(reg, FlakyIndex(world.index, exc)).run_once() == 0
    [item] = await reg.pending_outbox()
    assert item.last_error == "RuntimeError"


async def test_one_failing_item_does_not_block_the_others(reg: Registry, world: FakeWorld) -> None:
    await reg.mark_deleted("acme", HANDBOOK, actor="acme.adam")
    await reg.mark_deleted("acme", RUNBOOK, actor="acme.adam")
    proc = DefaultOutboxProcessor(reg, FlakyIndex(world.index, RetrievalError("index unavailable")))
    assert await proc.run_once() == 1
    [left] = await reg.pending_outbox()
    assert left.doc_id == HANDBOOK and left.attempts == 1
    assert _payloads(world.index, "acme", RUNBOOK) == []


async def test_run_once_respects_limit(reg: Registry, world: FakeWorld) -> None:
    for d in (HANDBOOK, RUNBOOK, "acme-hr-salary-bands"):
        await reg.mark_deleted("acme", d, actor="acme.adam")
    proc = DefaultOutboxProcessor(reg, world.index)
    assert await proc.run_once(limit=2) == 2
    assert len(await reg.pending_outbox()) == 1
    assert await proc.run_once(limit=2) == 1


async def test_reconcile_clean_index_reports_no_drift(reg: Registry, world: FakeWorld) -> None:
    rep = await DefaultOutboxProcessor(reg, world.index).reconcile("acme")
    assert rep == {
        "tenant_id": "acme",
        "checked": 4,
        "drifted": [],
        "orphaned": [],
        "missing": [],
        "fixed": 0,
        "errors": 0,
    }


async def test_reconcile_repairs_version_drift(reg: Registry, world: FakeWorld) -> None:
    # 1) a registry change whose outbox row was never applied; 2) a tampered payload version
    v = (await reg.get("acme", RUNBOOK)).acl_version
    new = make_acl("acme", 1, groups=("hr",))
    await reg.update_acl("acme", RUNBOOK, new, v, actor="acme.adam")
    for p in _payloads(world.index, "acme", HANDBOOK):
        p["acl_version"] = 99
        p["allow_groups"] = ["everyone-oops"]
    metrics = NoopMetrics()
    proc = DefaultOutboxProcessor(reg, world.index, metrics=metrics)
    rep = await proc.reconcile("acme")
    assert rep["drifted"] == [RUNBOOK, HANDBOOK] and rep["fixed"] == 2 and rep["errors"] == 0
    hb = await reg.get("acme", HANDBOOK)
    for p in _payloads(world.index, "acme", HANDBOOK):
        assert p["acl_version"] == hb.acl_version and p["allow_groups"] == ["*"]
    for p in _payloads(world.index, "acme", RUNBOOK):
        assert p["acl_version"] == v + 1 and p["allow_groups"] == ["hr"]
    assert ("set_acl_drift", (0,)) in metrics.calls
    rep2 = await proc.reconcile("acme")
    assert rep2["drifted"] == [] and rep2["fixed"] == 0


async def test_reconcile_deletes_orphans(reg: Registry, world: FakeWorld) -> None:
    await reg.mark_deleted("acme", HANDBOOK, actor="acme.adam")  # outbox not run
    ghost_acl = make_acl("acme", 0, groups=("*",))
    ghost = Chunk(
        chunk_id=point_id("acme", "acme-ghost", 0),
        tenant_id="acme",
        doc_id="acme-ghost",
        title="Ghost",
        folder="x",
        text="unknown to the registry",
        position=0,
        n_tokens=4,
        acl=ghost_acl,
    )
    await world.index.upsert_chunks("acme", [ghost], np.ones((1, 384), dtype=np.float32) / np.sqrt(384))
    rep = await DefaultOutboxProcessor(reg, world.index).reconcile("acme")
    assert rep["orphaned"] == ["acme-ghost", HANDBOOK] and rep["fixed"] == 2
    assert (
        _payloads(world.index, "acme", HANDBOOK) == [] and _payloads(world.index, "acme", "acme-ghost") == []
    )


async def test_reconcile_reports_missing_docs(reg: Registry, world: FakeWorld) -> None:
    await reg.upsert_documents([make_record("acme", "acme-not-indexed")], actor="system")
    metrics = NoopMetrics()
    rep = await DefaultOutboxProcessor(reg, world.index, metrics=metrics).reconcile("acme")
    assert rep["missing"] == ["acme-not-indexed"] and rep["fixed"] == 0
    assert ("set_acl_drift", (1,)) in metrics.calls


async def test_reconcile_counts_failed_repairs(reg: Registry, world: FakeWorld) -> None:
    v = (await reg.get("acme", RUNBOOK)).acl_version
    await reg.update_acl("acme", RUNBOOK, make_acl("acme", 1, groups=("hr",)), v, actor="acme.adam")
    flaky = FlakyIndex(world.index, RetrievalError("index unavailable"))
    rep = await DefaultOutboxProcessor(reg, flaky).reconcile("acme")
    assert rep["drifted"] == [RUNBOOK] and rep["fixed"] == 0 and rep["errors"] == 1


async def test_reconcile_is_scoped_to_one_tenant(reg: Registry, world: FakeWorld) -> None:
    for p in _payloads(world.index, "globex", "globex-handbook"):
        p["acl_version"] = 42
    rep = await DefaultOutboxProcessor(reg, world.index).reconcile("acme")
    assert rep["drifted"] == []
    assert {p["acl_version"] for p in _payloads(world.index, "globex", "globex-handbook")} == {42}
    rep_g = await DefaultOutboxProcessor(reg, world.index).reconcile("globex")
    assert rep_g["drifted"] == ["globex-handbook"]
