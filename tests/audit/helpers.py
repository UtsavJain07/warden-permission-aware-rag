"""Audit test helpers. A FIXED dummy audit key is used (never the .env key) so failure output can't leak it."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from warden.core.models import AuditEvent

TEST_AUDIT_KEY = "unit-test-audit-key-not-a-secret-0123456789"
TRIGGERS = ("audit_events_no_update", "audit_events_no_delete", "audit_events_chain_link")

_TS = [1_700_000_000_000_000]


def ev(
    tenant: str = "acme",
    event_type: str = "query",
    actor: str = "alice",
    details: dict[str, Any] | None = None,
    request_id: str = "req-0001",
    ts_us: int | None = None,
) -> AuditEvent:
    _TS[0] += 1
    return AuditEvent(
        tenant_id=tenant,
        event_type=event_type,  # type: ignore[arg-type]
        actor=actor,
        request_id=request_id,
        ts_us=_TS[0] if ts_us is None else ts_us,
        details=details if details is not None else {"n": _TS[0] % 1000},
    )


def raw(path: Path) -> sqlite3.Connection:
    """A plain attacker-style connection: no app functions, default pragmas."""
    return sqlite3.connect(str(path), isolation_level=None)


def tamper(path: Path, *statements: str | tuple[str, tuple[Any, ...]]) -> None:
    """Drop the protective triggers (anyone with file access can) and run raw SQL edits."""
    c = raw(path)
    try:
        for name in TRIGGERS:
            c.execute(f"DROP TRIGGER IF EXISTS {name}")
        for st in statements:
            if isinstance(st, tuple):
                c.execute(st[0], st[1])
            else:
                c.execute(st)
    finally:
        c.close()


def copy_db(src: Path, dst: Path) -> Path:
    """Consistent copy (includes WAL content) via the sqlite3 backup API."""
    s, d = sqlite3.connect(str(src)), sqlite3.connect(str(dst))
    try:
        s.backup(d)
    finally:
        s.close()
        d.close()
    return dst


def rows(path: Path, tenant: str) -> list[tuple[Any, ...]]:
    c = raw(path)
    try:
        return c.execute(
            "SELECT tseq, prev_hash, hash, body FROM audit_events WHERE tenant_id = ? ORDER BY tseq",
            (tenant,),
        ).fetchall()
    finally:
        c.close()
