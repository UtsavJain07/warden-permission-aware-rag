"""Tamper evidence: edits, gaps, forged rows, truncation/rollback/rewrite vs checkpoints, and the triggers."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

import pytest

from tests.audit.helpers import TEST_AUDIT_KEY as KEY
from tests.audit.helpers import copy_db, ev, raw, rows, tamper
from warden.audit.chain import build_body, chain_hash, event_fields
from warden.audit.sqlite_audit import SqliteAuditLog, open_connection
from warden.core.config import Settings
from warden.core.errors import AuditError


async def _filled(audit: SqliteAuditLog, n: int = 5, tenants: tuple[str, ...] = ("acme", "globex")) -> None:
    for _ in range(n):
        for t in tenants:
            await audit.append(ev(tenant=t))


async def _verify_copy(settings: Settings, db: Path, tenant: str = "acme", ckpt: Path | None = None):
    log = SqliteAuditLog(settings, path=db, checkpoint_path=ckpt, checkpoint_on_close=False)
    try:
        return await log.verify(tenant)
    finally:
        await log.aclose()


def _restore(old: Path, live: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        Path(str(live) + suffix).unlink(missing_ok=True)
    shutil.copy(old, live)


# --------------------------------------------------------------------------- edits on a copy
async def test_body_edit_on_copy_reports_first_broken_tseq(
    audit: SqliteAuditLog, audit_settings: Settings, tmp_path: Path
) -> None:
    await _filled(audit)
    cp = copy_db(audit.path, tmp_path / "copy.sqlite")
    tamper(
        cp,
        "UPDATE audit_events SET body = replace(body, 'alice', 'mallory') WHERE tenant_id='acme' AND tseq=3",
    )
    v = await _verify_copy(audit_settings, cp)
    assert (v.ok, v.first_broken_tseq, v.reason, v.checked) == (False, 3, "hash_mismatch", 3)
    assert v.head_tseq == 5
    assert (await _verify_copy(audit_settings, cp, "globex")).ok  # other tenant unaffected
    assert (await audit.verify("acme")).ok  # original untouched


@pytest.mark.parametrize(
    ("sql", "reason"),
    [
        ("UPDATE audit_events SET actor='mallory' WHERE tenant_id='acme' AND tseq=2", "body_mismatch"),
        ("UPDATE audit_events SET event_type='login' WHERE tenant_id='acme' AND tseq=2", "body_mismatch"),
        ("UPDATE audit_events SET ts_us=ts_us+1 WHERE tenant_id='acme' AND tseq=2", "body_mismatch"),
        ("UPDATE audit_events SET request_id='x' WHERE tenant_id='acme' AND tseq=2", "body_mismatch"),
        ("UPDATE audit_events SET prev_hash=hash WHERE tenant_id='acme' AND tseq=2", "prev_link"),
        (
            "UPDATE audit_events SET hash='" + "0" * 64 + "' WHERE tenant_id='acme' AND tseq=2",
            "hash_mismatch",
        ),
        ("DELETE FROM audit_events WHERE tenant_id='acme' AND tseq=2", "gap"),
        ("UPDATE audit_events SET tenant_id='globex', tseq=99 WHERE tenant_id='acme' AND tseq=2", "gap"),
    ],
)
async def test_column_edits_detected(audit: SqliteAuditLog, sql: str, reason: str) -> None:
    await _filled(audit)
    tamper(audit.path, sql)
    v = await audit.verify("acme")
    assert (v.ok, v.first_broken_tseq, v.reason) == (False, 2, reason)


async def test_swapped_bodies_detected(audit: SqliteAuditLog) -> None:
    await _filled(audit, tenants=("acme",))
    r = rows(audit.path, "acme")
    tamper(
        audit.path,
        ("UPDATE audit_events SET body=? WHERE tenant_id='acme' AND tseq=2", (r[2][3],)),
        ("UPDATE audit_events SET body=? WHERE tenant_id='acme' AND tseq=3", (r[1][3],)),
    )
    v = await audit.verify("acme")
    assert (v.first_broken_tseq, v.reason) == (2, "hash_mismatch")


async def test_forged_tail_row_without_key_detected(audit: SqliteAuditLog) -> None:
    await _filled(audit, tenants=("acme",))
    tseq, _, prev, _ = rows(audit.path, "acme")[-1]
    f = event_fields(ev(actor="mallory", event_type="acl_change", details={"doc_id": "exec-1"}))
    body = build_body(f, tseq + 1)
    fake_hash = hashlib.sha256((prev + body).encode()).hexdigest()  # best an attacker without the key can do
    tamper(
        audit.path,
        (
            "INSERT INTO audit_events (tenant_id, tseq, ts_us, event_type, actor, request_id, body, prev_hash, hash)"
            " VALUES ('acme', ?, ?, 'acl_change', 'mallory', ?, ?, ?, ?)",
            (tseq + 1, f["ts_us"], f["request_id"], body, prev, fake_hash),
        ),
    )
    v = await audit.verify("acme")
    assert (v.first_broken_tseq, v.reason) == (tseq + 1, "hash_mismatch")


async def test_chain_recomputed_with_wrong_key_detected(audit: SqliteAuditLog) -> None:
    await _filled(audit, n=3, tenants=("acme",))
    other = "attacker-guess-" + "k" * 30
    prev = None
    edits = []
    for tseq, p, _, body in rows(audit.path, "acme"):
        prev = p if prev is None else prev
        h = chain_hash(other, prev, body)
        edits.append(
            ("UPDATE audit_events SET prev_hash=?, hash=? WHERE tenant_id='acme' AND tseq=?", (prev, h, tseq))
        )
        prev = h
    tamper(audit.path, *edits)
    v = await audit.verify("acme")
    assert (v.first_broken_tseq, v.reason) == (1, "hash_mismatch")


# --------------------------------------------------------------------------- truncation / rollback / rewrite
async def test_tail_truncation_detected_only_with_checkpoint(
    audit: SqliteAuditLog, audit_settings: Settings
) -> None:
    await _filled(audit)
    no_ckpt = audit.path.parent / "no_ckpt.sqlite"
    copy_db(audit.path, no_ckpt)
    await audit.checkpoint()
    tamper(audit.path, "DELETE FROM audit_events WHERE tenant_id='acme' AND tseq >= 4")
    v = await audit.verify("acme")
    assert (v.ok, v.reason, v.first_broken_tseq, v.head_tseq) == (False, "truncated_vs_checkpoint", 4, 3)
    assert (await audit.verify("globex")).ok
    # documented limitation: the same truncation WITHOUT any checkpoint is a valid prefix
    tamper(no_ckpt, "DELETE FROM audit_events WHERE tenant_id='acme' AND tseq >= 4")
    blank = audit.path.parent / "none.jsonl"
    assert (await _verify_copy(audit_settings, no_ckpt, ckpt=blank)).ok


async def test_whole_tenant_chain_deleted_detected(audit: SqliteAuditLog) -> None:
    await _filled(audit)
    await audit.checkpoint()
    tamper(audit.path, "DELETE FROM audit_events WHERE tenant_id='globex'")
    v = await audit.verify("globex")
    assert (v.ok, v.reason, v.first_broken_tseq, v.checked) == (False, "truncated_vs_checkpoint", 1, 0)


async def test_rollback_to_older_copy_detected(audit: SqliteAuditLog, audit_settings: Settings) -> None:
    await _filled(audit, n=3)
    old = copy_db(audit.path, audit.path.parent / "old.sqlite")
    await _filled(audit, n=2)
    await audit.checkpoint()
    await audit.aclose()
    _restore(old, audit.path)
    v = await _verify_copy(audit_settings, audit.path)
    assert (v.reason, v.first_broken_tseq) == ("truncated_vs_checkpoint", 4)


async def test_rewritten_chain_detected(
    audit: SqliteAuditLog, audit_settings: Settings, tmp_path: Path
) -> None:
    await _filled(audit, n=4, tenants=("acme",))
    await audit.checkpoint()
    # a brand-new DB with the same number of events (e.g. someone with the key replaying a cleaned history)
    fresh = SqliteAuditLog(
        audit_settings,
        path=tmp_path / "fresh.sqlite",
        checkpoint_path=audit.checkpoint_path,
        checkpoint_on_close=False,
    )
    for _ in range(4):
        await fresh.append(ev(actor="someone-else"))
    v = await fresh.verify("acme")
    assert (v.ok, v.reason, v.first_broken_tseq) == (False, "truncated_vs_checkpoint", 4)
    await fresh.aclose()


async def test_checkpoint_refuses_to_launder_truncation(audit: SqliteAuditLog) -> None:
    await _filled(audit)
    await audit.checkpoint()
    before = audit.checkpoint_path.read_text()
    tamper(audit.path, "DELETE FROM audit_events WHERE tenant_id='acme' AND tseq = 5")
    with pytest.raises(AuditError):
        await audit.checkpoint()
    assert audit.checkpoint_path.read_text() == before
    # appending after the truncation reuses tseq 5 with a different hash → still detected
    await audit.append(ev())
    v = await audit.verify("acme")
    assert (v.reason, v.first_broken_tseq) == ("truncated_vs_checkpoint", 5)


@pytest.mark.parametrize(
    "edit",
    [
        lambda cp: {**cp, "heads": {**cp["heads"], "acme": {**cp["heads"]["acme"], "tseq": 3}}},
        lambda cp: {**cp, "sig": "0" * 64},
        lambda cp: "garbage",
    ],
)
async def test_tampered_checkpoint_file_detected(audit: SqliteAuditLog, edit) -> None:
    await _filled(audit)
    cp = await audit.checkpoint()
    new = edit(cp)
    audit.checkpoint_path.write_text((new if isinstance(new, str) else json.dumps(new)) + "\n")
    v = await audit.verify("acme")
    assert (v.ok, v.reason, v.first_broken_tseq) == (False, "checkpoint_invalid", None)
    with pytest.raises(AuditError):
        await audit.checkpoint()


async def test_chain_errors_take_priority_over_checkpoint_errors(audit: SqliteAuditLog) -> None:
    await _filled(audit)
    await audit.checkpoint()
    audit.checkpoint_path.write_text("garbage\n")
    tamper(audit.path, "UPDATE audit_events SET actor='x' WHERE tenant_id='acme' AND tseq=1")
    v = await audit.verify("acme")
    assert (v.reason, v.first_broken_tseq) == ("body_mismatch", 1)


# --------------------------------------------------------------------------- triggers (live DB, our pragmas)
def _insert(
    conn: sqlite3.Connection,
    tseq: int,
    prev: str,
    body: str,
    *,
    tenant: str = "acme",
    verb: str = "INSERT",
    seq: int | None = None,
    suffix: str = "",
) -> None:
    """Insert a row whose mirrored columns are taken from the body (column tseq/tenant may differ)."""
    f = json.loads(body)
    cols = "tenant_id, tseq, ts_us, event_type, actor, request_id, body, prev_hash, hash"
    h = chain_hash(KEY, prev, body)
    vals: tuple = (tenant, tseq, f["ts_us"], f["event_type"], f["actor"], f["request_id"], body, prev, h)
    if seq is not None:
        cols, vals = "seq, " + cols, (seq, *vals)
    marks = ", ".join("?" * len(vals))
    conn.execute(f"{verb} INTO audit_events ({cols}) VALUES ({marks}) {suffix}", vals)


async def test_update_and_delete_blocked(audit: SqliteAuditLog) -> None:
    await _filled(audit, n=2)
    c = open_connection(audit.path)
    try:
        for sql in (
            "UPDATE audit_events SET actor='mallory' WHERE tseq=1",
            "UPDATE audit_events SET body=body",
            "DELETE FROM audit_events WHERE tseq=2",
            "DELETE FROM audit_events",
        ):
            with pytest.raises(sqlite3.DatabaseError, match="append-only"):
                c.execute(sql)
    finally:
        c.close()
    assert (await audit.verify("acme")).ok and len(await audit.query("acme")) == 2


async def test_out_of_order_inserts_blocked(audit: SqliteAuditLog) -> None:
    await _filled(audit, n=3, tenants=("acme",))
    tail_tseq, _, tail_hash, _ = rows(audit.path, "acme")[-1]
    c = open_connection(audit.path)
    f = event_fields(ev())
    try:
        cases = [
            (tail_tseq + 2, tail_hash, build_body(f, tail_tseq + 2)),  # skips a tseq
            (tail_tseq, tail_hash, build_body(f, tail_tseq)),  # duplicate tseq
            (tail_tseq + 1, "0" * 64, build_body(f, tail_tseq + 1)),  # wrong prev link
            (tail_tseq + 1, tail_hash, build_body(f, tail_tseq + 7)),  # body tseq ≠ column
        ]
        for tseq, prev, body in cases:
            with pytest.raises(sqlite3.DatabaseError, match="audit chain violation"):
                _insert(c, tseq, prev, body)
        # a new tenant must start at tseq 1 with its own genesis (not another tenant's)
        g = event_fields(ev(tenant="globex"))
        with pytest.raises(sqlite3.DatabaseError, match="audit chain violation"):
            _insert(c, 1, rows(audit.path, "acme")[0][1], build_body(g, 1), tenant="globex")
        # a correct next link IS accepted (the trigger is not just "deny all")
        _insert(c, tail_tseq + 1, tail_hash, build_body(f, tail_tseq + 1))
    finally:
        c.close()
    assert (await audit.verify("acme")).ok
    assert (await audit.verify("acme")).head_tseq == tail_tseq + 1


async def test_column_body_mismatch_insert_blocked(audit: SqliteAuditLog) -> None:
    await audit.append(ev())
    tseq, _, h, _ = rows(audit.path, "acme")[-1]
    f = event_fields(ev(actor="alice"))
    body = build_body(f, tseq + 1)
    c = open_connection(audit.path)
    try:
        with pytest.raises(sqlite3.DatabaseError, match="audit chain violation"):
            c.execute(
                "INSERT INTO audit_events (tenant_id, tseq, ts_us, event_type, actor, request_id, body, prev_hash, hash)"
                " VALUES ('acme', ?, ?, ?, 'mallory', ?, ?, ?, ?)",
                (tseq + 1, f["ts_us"], f["event_type"], f["request_id"], body, h, chain_hash(KEY, h, body)),
            )
    finally:
        c.close()


async def test_insert_or_replace_blocked_by_recursive_triggers(audit: SqliteAuditLog, tmp_path: Path) -> None:
    await _filled(audit, n=3, tenants=("acme",))
    tail_tseq, _, tail_hash, _ = rows(audit.path, "acme")[-1]
    body = build_body(event_fields(ev()), tail_tseq + 1)
    # REPLACE a valid next link onto seq=1: passes the chain trigger, then conflicts on the PK and would
    # silently DELETE row 1 — the DELETE trigger fires only because recursive_triggers=ON.
    c = open_connection(audit.path)
    try:
        for verb in ("INSERT OR REPLACE", "REPLACE"):
            with pytest.raises(sqlite3.DatabaseError, match="append-only"):
                _insert(c, tail_tseq + 1, tail_hash, body, verb=verb, seq=1)
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):  # UPSERT → UPDATE trigger
            _insert(
                c, tail_tseq + 1, tail_hash, body, seq=1, suffix="ON CONFLICT(seq) DO UPDATE SET actor='m'"
            )
    finally:
        c.close()
    assert [r[0] for r in rows(audit.path, "acme")] == [1, 2, 3]
    # the pragma is load-bearing: on a copy with recursive_triggers OFF the same REPLACE deletes row 1
    cp = copy_db(audit.path, tmp_path / "rt_off.sqlite")
    c2 = open_connection(cp)
    c2.execute("PRAGMA recursive_triggers=OFF")
    _insert(c2, tail_tseq + 1, tail_hash, body, verb="INSERT OR REPLACE", seq=1)
    c2.close()
    assert [r[0] for r in rows(cp, "acme")] == [2, 3, 4]


async def test_raw_connection_without_app_function_cannot_insert(audit: SqliteAuditLog) -> None:
    await audit.append(ev())
    tseq, _, h, _ = rows(audit.path, "acme")[-1]
    c = raw(audit.path)
    try:
        with pytest.raises(sqlite3.OperationalError, match="warden_genesis"):
            _insert(c, tseq + 1, h, build_body(event_fields(ev()), tseq + 1))
    finally:
        c.close()
