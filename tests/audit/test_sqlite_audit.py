"""SqliteAuditLog behaviour: append/chain format, NFC, floats, per-tenant chains, query, export, lifecycle."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest
from pydantic import SecretStr

from tests.audit.helpers import TEST_AUDIT_KEY as KEY
from tests.audit.helpers import ev, raw, tamper
from warden.audit.chain import build_body, event_fields, genesis_hash, sign_checkpoint, verify_export
from warden.audit.sqlite_audit import SqliteAuditLog
from warden.core.config import Settings
from warden.core.errors import AuditError, ConfigError
from warden.core.hashing import GENESIS_HASH
from warden.core.models import PLATFORM_TENANT, StoredAuditEvent
from warden.core.protocols import AuditLog
from warden.core.textutil import hmac_hex


def test_satisfies_protocol(audit_settings: Settings) -> None:
    assert isinstance(SqliteAuditLog(audit_settings), AuditLog)


async def test_append_builds_the_documented_chain(audit: SqliteAuditLog) -> None:
    events = [ev(details={"i": i}) for i in range(4)]
    stored = [await audit.append(e) for e in events]
    prev = genesis_hash("acme")
    for i, (e, s) in enumerate(zip(events, stored, strict=True), start=1):
        assert isinstance(s, StoredAuditEvent)
        assert (s.tseq, s.seq, s.prev_hash) == (i, i, prev)
        assert s.body == build_body(event_fields(e), i)
        assert s.hash == hmac_hex(KEY, prev, s.body)
        assert (s.tenant_id, s.event_type, s.actor, s.ts_us, s.details) == (
            e.tenant_id,
            e.event_type,
            e.actor,
            e.ts_us,
            e.details,
        )
        prev = s.hash
    assert await audit.query("acme") == stored
    v = await audit.verify("acme")
    assert (v.ok, v.checked, v.head_tseq, v.head_hash, v.reason) == (True, 4, 4, prev, "")


async def test_columns_mirror_body(audit: SqliteAuditLog) -> None:
    s = await audit.append(
        ev(actor="bob", request_id="rq-77", event_type="login", details={"method": "demo"})
    )
    c = raw(audit.path)
    row = c.execute(
        "SELECT tenant_id, tseq, ts_us, event_type, actor, request_id, body, prev_hash, hash FROM audit_events"
    ).fetchone()
    c.close()
    assert row == ("acme", 1, s.ts_us, "login", "bob", "rq-77", s.body, s.prev_hash, s.hash)


async def test_strings_are_nfc_normalized(audit: SqliteAuditLog) -> None:
    nfd = unicodedata.normalize("NFD", "josé")
    s = await audit.append(ev(actor=nfd, details={"note": nfd, nfd: [nfd]}))
    assert s.actor == "josé" and s.details == {"note": "josé", "josé": ["josé"]}
    assert nfd not in s.body
    # querying with either form finds it
    assert len(await audit.query("acme", actor=nfd)) == 1
    assert len(await audit.query("acme", actor="josé")) == 1
    assert (await audit.verify("acme")).ok


@pytest.mark.parametrize(
    "details",
    [{"score": 0.91}, {"scores": [1, 2.5]}, {"nested": {"x": float("nan")}}, {"inf": float("inf")}],
)
async def test_floats_rejected_and_nothing_written(audit: SqliteAuditLog, details: dict) -> None:
    await audit.append(ev())
    with pytest.raises(AuditError):
        await audit.append(ev(details=details))
    assert len(await audit.query("acme")) == 1
    nxt = await audit.append(ev())
    assert nxt.tseq == 2  # the chain didn't skip
    assert (await audit.verify("acme")).ok


async def test_per_tenant_chains_are_independent(audit: SqliteAuditLog) -> None:
    order = ["acme", "globex", "acme", PLATFORM_TENANT, "initech", "globex", "acme"]
    stored = [await audit.append(ev(tenant=t)) for t in order]
    assert [s.seq for s in stored] == list(range(1, 8))
    for t in ("acme", "globex", "initech", PLATFORM_TENANT):
        mine = [s for s in stored if s.tenant_id == t]
        assert [s.tseq for s in mine] == list(range(1, len(mine) + 1))
        assert mine[0].prev_hash == genesis_hash(t)
        v = await audit.verify(t)
        assert v.ok and v.checked == len(mine)
    assert sorted(await audit.tenants()) == sorted({*order})


async def test_verify_unknown_tenant_is_empty_ok(audit: SqliteAuditLog) -> None:
    await audit.append(ev())
    v = await audit.verify("nobody")
    assert (v.ok, v.checked, v.head_tseq, v.head_hash) == (True, 0, 0, GENESIS_HASH)


async def test_query_filters_and_pagination(audit: SqliteAuditLog) -> None:
    await audit.append(ev(event_type="login", actor="alice", details={"method": "demo"}))
    await audit.append(ev(details={"context_doc_ids": ["hr-1", "eng-2"], "cited_doc_ids": ["hr-1"]}))
    await audit.append(ev(actor="bob", details={"context_doc_ids": ["hr-10"], "cited_doc_ids": []}))
    await audit.append(
        ev(event_type="acl_change", actor="admin", details={"doc_id": "hr-1", "old_version": 1})
    )
    await audit.append(
        ev(event_type="doc_delete", actor="admin", details={"doc_id": "eng-2", "acl_version": 3})
    )
    await audit.append(ev(tenant="globex", details={"context_doc_ids": ["hr-1"]}))

    assert [e.tseq for e in await audit.query("acme", event_type="query")] == [2, 3]
    assert [e.tseq for e in await audit.query("acme", actor="admin")] == [4, 5]
    # exact doc-id match at any depth: "hr-1" never matches "hr-10"
    assert [e.tseq for e in await audit.query("acme", doc_id="hr-1")] == [2, 4]
    assert [e.tseq for e in await audit.query("acme", doc_id="hr-10")] == [3]
    assert [e.tseq for e in await audit.query("acme", doc_id="hr")] == []
    assert [e.tseq for e in await audit.query("acme", doc_id="eng-2", actor="admin")] == [5]
    # tenant isolation: globex's mention of hr-1 never shows up for acme and vice versa
    assert [e.tenant_id for e in await audit.query("globex", doc_id="hr-1")] == ["globex"]
    assert await audit.query("initech") == []

    pages, after = [], 0
    while True:
        page = await audit.query("acme", after_tseq=after, limit=2)
        if not page:
            break
        pages.append([e.tseq for e in page])
        after = page[-1].tseq
    assert pages == [[1, 2], [3, 4], [5]]
    assert await audit.query("acme", limit=0) == []
    assert len(await audit.query("acme", limit=10**9)) == 5  # capped, not an error


async def test_export_chain_verifies_offline(audit: SqliteAuditLog) -> None:
    for t in ("acme", "globex", "acme"):
        await audit.append(ev(tenant=t))
    cp = await audit.checkpoint()
    rows = await audit.export_chain("acme")
    assert [r["tseq"] for r in rows] == [1, 2]
    assert set(rows[0]) == {
        "seq",
        "tenant_id",
        "tseq",
        "ts_us",
        "event_type",
        "actor",
        "request_id",
        "body",
        "prev_hash",
        "hash",
    }
    ckpt_text = audit.checkpoint_path.read_text()
    assert verify_export("acme", rows, KEY, checkpoints_text=ckpt_text).ok
    assert cp["heads"]["acme"]["tseq"] == 2
    truncated = verify_export("acme", rows[:1], KEY, checkpoints_text=ckpt_text)
    assert (truncated.reason, truncated.first_broken_tseq) == ("truncated_vs_checkpoint", 2)
    assert verify_export("acme", rows, "wrong-key-" + "q" * 30).reason == "hash_mismatch"


async def test_checkpoint_format_and_signature(audit: SqliteAuditLog) -> None:
    await audit.append(ev(tenant="acme"))
    s2 = await audit.append(ev(tenant="acme"))
    g = await audit.append(ev(tenant="globex"))
    cp = await audit.checkpoint()
    assert cp["heads"] == {"acme": {"tseq": 2, "hash": s2.hash}, "globex": {"tseq": 1, "hash": g.hash}}
    assert cp["sig"] == sign_checkpoint(KEY, cp["at_us"], cp["heads"])
    lines = audit.checkpoint_path.read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0]) == cp
    assert set(cp) == {"at_us", "heads", "sig"} and isinstance(cp["at_us"], int)
    await audit.append(ev(tenant="acme"))
    await audit.checkpoint()
    assert len(audit.checkpoint_path.read_text().splitlines()) == 2
    assert (await audit.verify("acme")).ok and (await audit.verify("globex")).ok


async def test_checkpoint_every_and_on_close(audit_settings: Settings) -> None:
    log = SqliteAuditLog(audit_settings, checkpoint_every=3)
    for _ in range(7):
        await log.append(ev())
    assert len(log.checkpoint_path.read_text().splitlines()) == 2  # after appends 3 and 6
    await log.aclose()  # 1 append since the last checkpoint → one more on close
    lines = log.checkpoint_path.read_text().splitlines()
    assert len(lines) == 3 and json.loads(lines[-1])["heads"]["acme"]["tseq"] == 7
    again = SqliteAuditLog(audit_settings)
    assert (await again.verify("acme")).ok
    await again.aclose()  # no appends → no checkpoint
    assert len(log.checkpoint_path.read_text().splitlines()) == 3


async def test_reopen_continues_the_chain(audit_settings: Settings) -> None:
    a = SqliteAuditLog(audit_settings, checkpoint_on_close=False)
    for _ in range(3):
        await a.append(ev())
    await a.aclose()
    b = SqliteAuditLog(audit_settings, checkpoint_on_close=False)  # lazy init on first use
    s = await b.append(ev())
    assert s.tseq == 4
    assert (await b.verify("acme")).ok
    await b.init()  # idempotent
    await b.aclose()
    await b.aclose()


async def test_healthy_and_closed(audit: SqliteAuditLog) -> None:
    assert await audit.healthy()
    await audit.aclose()
    assert not await audit.healthy()
    with pytest.raises(AuditError):
        await audit.append(ev())


async def test_unhealthy_when_triggers_dropped(audit: SqliteAuditLog) -> None:
    await audit.append(ev())
    tamper(audit.path)  # drops the triggers
    assert not await audit.healthy()


async def test_init_recreates_dropped_triggers(audit_settings: Settings) -> None:
    a = SqliteAuditLog(audit_settings, checkpoint_on_close=False)
    await a.append(ev())
    await a.aclose()
    tamper(a.path)
    b = SqliteAuditLog(audit_settings, checkpoint_on_close=False)
    await b.init()
    assert await b.healthy()
    await b.aclose()


async def test_missing_audit_key(settings: Settings) -> None:
    s = settings.model_copy(update={"audit_key": None})
    with pytest.raises(ConfigError):
        await SqliteAuditLog(s).init()
    short = settings.model_copy(update={"audit_key": SecretStr("short")})
    with pytest.raises(AuditError):  # append maps everything to AuditError (→ 503, fail closed)
        await SqliteAuditLog(short).append(ev())


async def test_storage_failure_is_audit_error_without_details(
    audit_settings: Settings, tmp_path: Path
) -> None:
    bad = tmp_path / "is_a_dir"
    bad.mkdir()
    log = SqliteAuditLog(audit_settings, path=bad, checkpoint_on_close=False)
    with pytest.raises(AuditError) as ei:
        await log.append(ev(details={"query_hmac": "deadbeef"}))
    msg = str(ei.value)
    assert str(bad) not in msg and KEY not in msg and "deadbeef" not in msg
    assert not await log.healthy()
    await log.aclose()


async def test_closed_log_rejects_everything(audit: SqliteAuditLog) -> None:
    await audit.aclose()
    for coro in (audit.verify("acme"), audit.query("acme"), audit.checkpoint(), audit.export_chain("acme")):
        with pytest.raises(AuditError):
            await coro
