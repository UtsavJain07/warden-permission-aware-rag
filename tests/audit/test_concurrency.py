"""Concurrent appends: one instance under asyncio.gather, two instances (threads), two processes."""

from __future__ import annotations

import asyncio
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tests.audit._mp_worker import append_many
from tests.audit.helpers import ev, rows
from warden.audit.sqlite_audit import SqliteAuditLog
from warden.core.config import Settings
from warden.core.models import PLATFORM_TENANT

ROOT = Path(__file__).resolve().parents[2]
TENANTS = ("acme", "globex", PLATFORM_TENANT)


async def _assert_chains(log: SqliteAuditLog, expected: dict[str, int]) -> None:
    for t, n in expected.items():
        v = await log.verify(t)
        assert (v.ok, v.checked, v.head_tseq) == (True, n, n), (t, v.reason, v.first_broken_tseq)
        assert [r[0] for r in rows(log.path, t)] == list(range(1, n + 1))


async def test_gather_200_appends_across_3_tenants(audit: SqliteAuditLog) -> None:
    stored = await asyncio.gather(
        *(audit.append(ev(tenant=TENANTS[i % 3], details={"i": i})) for i in range(200))
    )
    assert len({s.seq for s in stored}) == 200
    for t in TENANTS:
        assert sorted(s.tseq for s in stored if s.tenant_id == t) == list(
            range(1, sum(1 for s in stored if s.tenant_id == t) + 1)
        )
    await _assert_chains(audit, {"acme": 67, "globex": 67, PLATFORM_TENANT: 66})
    await audit.checkpoint()
    await _assert_chains(audit, {"acme": 67, "globex": 67, PLATFORM_TENANT: 66})


async def test_two_instances_share_one_file(audit_settings: Settings) -> None:
    a = SqliteAuditLog(audit_settings, checkpoint_on_close=False)
    b = SqliteAuditLog(audit_settings, checkpoint_on_close=False)
    await asyncio.gather(a.init(), b.init())
    try:
        await asyncio.gather(
            *(a.append(ev(tenant=TENANTS[i % 2], actor="a")) for i in range(100)),
            *(b.append(ev(tenant=TENANTS[i % 2], actor="b")) for i in range(100)),
        )
        await _assert_chains(a, {"acme": 100, "globex": 100})
    finally:
        await a.aclose()
        await b.aclose()


def test_two_processes_share_one_file(audit_settings: Settings) -> None:
    db, ckpt = str(audit_settings.audit.path), str(audit_settings.audit.checkpoint_path)
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as pool:
        futs = [pool.submit(append_many, str(ROOT / "config"), db, ckpt, w, 60) for w in range(2)]
        assert [f.result(timeout=120) for f in futs] == [60, 60]

    async def check() -> None:
        log = SqliteAuditLog(audit_settings, checkpoint_on_close=False)
        try:
            await _assert_chains(log, {"acme": 60, "globex": 60})
            actors = {e.actor for e in await log.query("acme", limit=1000)}
            assert actors == {"w0", "w1"}
        finally:
            await log.aclose()

    asyncio.run(check())
