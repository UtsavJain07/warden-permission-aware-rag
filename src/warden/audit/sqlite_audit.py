"""Tamper-evident, append-only audit log on SQLite (AuditLog protocol).

Layers (each independent):
1. Triggers: no UPDATE, no DELETE (incl. the implicit delete of INSERT OR REPLACE, via recursive_triggers), and a
   BEFORE INSERT trigger that only accepts the next link of the tenant chain (tseq = max+1, prev_hash = previous
   hash | genesis, mirrored columns == body). Stops bugs and casual edits through our connections.
2. Per-tenant HMAC chain (key = WD_AUDIT_KEY): anyone with file access can drop the triggers, but can't produce
   valid hashes for edited/inserted rows without the key → `verify` pinpoints the first broken tseq.
3. Signed checkpoints (JSONL): a removed tail is still a valid chain prefix, so truncation / rollback / whole-chain
   replacement is only detectable against a signed head written earlier (`checkpoint()`).

All sqlite3 work runs on ONE dedicated thread (single-thread executor, one connection) — the async API never
blocks the event loop. Appends use BEGIN IMMEDIATE, so several processes may share the file safely.
Chain format: see `warden.audit.chain`.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import os
import sqlite3
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from warden.audit.chain import (
    ChainRow,
    CheckpointInvalid,
    build_body,
    chain_hash,
    event_fields,
    genesis_hash,
    make_checkpoint,
    parse_body,
    parse_checkpoints,
    verify_rows,
    witnesses_for,
)
from warden.core.config import Settings
from warden.core.errors import AuditError
from warden.core.models import AuditEvent, ChainVerification, StoredAuditEvent, now_us
from warden.core.textutil import nfc

log = logging.getLogger(__name__)
T = TypeVar("T")

SCHEMA_VERSION = 1
APPEND_ONLY_MSG = "audit log is append-only"
CHAIN_VIOLATION_MSG = "audit chain violation"
TRIGGER_NAMES = frozenset({"audit_events_no_update", "audit_events_no_delete", "audit_events_chain_link"})
MAX_QUERY_LIMIT = 1000

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS audit_events (
    seq        INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id  TEXT    NOT NULL,
    tseq       INTEGER NOT NULL CHECK (tseq >= 1),
    ts_us      INTEGER NOT NULL,
    event_type TEXT    NOT NULL,
    actor      TEXT    NOT NULL,
    request_id TEXT    NOT NULL,
    body       TEXT    NOT NULL,
    prev_hash  TEXT    NOT NULL,
    hash       TEXT    NOT NULL,
    UNIQUE (tenant_id, tseq)
);
CREATE INDEX IF NOT EXISTS ix_audit_events_type ON audit_events (tenant_id, event_type, tseq);
CREATE INDEX IF NOT EXISTS ix_audit_events_actor ON audit_events (tenant_id, actor, tseq);

CREATE TRIGGER IF NOT EXISTS audit_events_no_update BEFORE UPDATE ON audit_events
BEGIN
    SELECT RAISE(ABORT, 'audit log is append-only');
END;

CREATE TRIGGER IF NOT EXISTS audit_events_no_delete BEFORE DELETE ON audit_events
BEGIN
    SELECT RAISE(ABORT, 'audit log is append-only');
END;

CREATE TRIGGER IF NOT EXISTS audit_events_chain_link BEFORE INSERT ON audit_events
WHEN NEW.tseq IS NOT (SELECT COALESCE(MAX(tseq), 0) + 1 FROM audit_events WHERE tenant_id = NEW.tenant_id)
  OR NEW.prev_hash IS NOT (
        CASE WHEN NEW.tseq = 1 THEN warden_genesis(NEW.tenant_id)
             ELSE (SELECT hash FROM audit_events WHERE tenant_id = NEW.tenant_id AND tseq = NEW.tseq - 1)
        END)
  OR length(NEW.hash) IS NOT 64
  OR json_valid(NEW.body) IS NOT 1
  OR json_extract(NEW.body, '$.tseq') IS NOT NEW.tseq
  OR json_extract(NEW.body, '$.tenant_id') IS NOT NEW.tenant_id
  OR json_extract(NEW.body, '$.event_type') IS NOT NEW.event_type
  OR json_extract(NEW.body, '$.actor') IS NOT NEW.actor
  OR json_extract(NEW.body, '$.request_id') IS NOT NEW.request_id
  OR json_extract(NEW.body, '$.ts_us') IS NOT NEW.ts_us
BEGIN
    SELECT RAISE(ABORT, 'audit chain violation');
END;
"""

_COLS = "seq, tenant_id, tseq, ts_us, event_type, actor, request_id, body, prev_hash, hash"


def _ensure_wal(conn: sqlite3.Connection, attempts: int = 60) -> None:
    """Switch to WAL (persistent in the file). The switch needs an exclusive lock and returns SQLITE_BUSY at once
    — without the busy handler — while another connection opens the same fresh file, so retry briefly."""
    for i in range(attempts):
        try:
            if str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal":
                return
            conn.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as e:
            if "locked" not in str(e) and "busy" not in str(e) or i == attempts - 1:
                raise
            time.sleep(min(0.005 * (i + 1), 0.1))


def open_connection(path: Path | str) -> sqlite3.Connection:
    """A connection configured exactly as the audit log uses it (tests reuse this to probe the triggers)."""
    conn = sqlite3.connect(str(path), isolation_level=None, timeout=10.0)
    try:
        # The chain-link trigger calls this pure function; a connection without it can't INSERT at all.
        conn.create_function("warden_genesis", 1, genesis_hash, deterministic=True)
        # Explicit (compile-time defaults vary): our trigger calls an app-defined, pure function.
        conn.execute("PRAGMA trusted_schema=ON")
        _ensure_wal(conn)
        conn.execute("PRAGMA synchronous=FULL")
        # INSERT OR REPLACE deletes conflicting rows; only with this ON does that fire the DELETE trigger.
        conn.execute("PRAGMA recursive_triggers=ON")
    except BaseException:
        conn.close()
        raise
    return conn


def _row(r: tuple[Any, ...]) -> ChainRow:
    return ChainRow(*r)


class SqliteAuditLog:
    """`SqliteAuditLog(settings)`; call `await init()` (lazy on first use otherwise) and `await aclose()`.

    checkpoint_every: write a signed checkpoint after every N appends (0 = only explicit `checkpoint()` calls).
    checkpoint_on_close: write one on `aclose()` if this instance appended since its last checkpoint.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        path: Path | str | None = None,
        checkpoint_path: Path | str | None = None,
        checkpoint_every: int = 0,
        checkpoint_on_close: bool = True,
    ) -> None:
        self._settings = settings
        self._path = Path(path or settings.audit.path)
        self._ckpt_path = Path(checkpoint_path or settings.audit.checkpoint_path)
        self._checkpoint_every = max(0, int(checkpoint_every))
        self._checkpoint_on_close = checkpoint_on_close
        self._executor: ThreadPoolExecutor | None = None
        self._conn: sqlite3.Connection | None = None
        self._key: str | None = None
        self._init_lock = asyncio.Lock()
        self._closed = False
        self._appends_since_ckpt = 0

    @property
    def path(self) -> Path:
        return self._path

    @property
    def checkpoint_path(self) -> Path:
        return self._ckpt_path

    # ------------------------------------------------------------------ lifecycle
    async def init(self) -> None:
        """Open the DB, create table/indexes/triggers (idempotent). Missing WD_AUDIT_KEY → ConfigError."""
        async with self._init_lock:
            if self._closed:
                raise AuditError("audit log is closed")
            if self._conn is not None:
                return
            key = self._settings.require_audit_key()
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="warden-audit")
            await self._run(self._open_sync)
            self._key = key

    async def aclose(self) -> None:
        if self._closed:
            return
        if self._conn is not None and self._checkpoint_on_close and self._appends_since_ckpt:
            try:
                await self.checkpoint()
            except AuditError:
                log.warning("audit checkpoint on close refused/failed")
        self._closed = True
        if self._executor is not None:
            if self._conn is not None:
                with contextlib.suppress(Exception):
                    await self._run(self._close_sync)
            self._executor.shutdown(wait=False)
            self._executor = None

    async def healthy(self) -> bool:
        """DB reachable AND all three protective triggers present."""
        try:
            await self._ready()
            return await self._run(self._healthy_sync)
        except Exception:
            return False

    # ------------------------------------------------------------------ AuditLog
    async def append(self, event: AuditEvent) -> StoredAuditEvent:
        """Append to the event's tenant chain. Any failure → AuditError (callers fail closed)."""
        try:
            fields = event_fields(event)
        except AuditError:
            raise
        except Exception as e:
            raise AuditError("invalid audit event") from e
        try:
            await self._ready()
            row = await self._run(self._append_sync, fields)
        except AuditError:
            raise
        except Exception as e:
            log.error("audit append failed (%s)", type(e).__name__)
            raise AuditError("audit append failed") from e
        self._appends_since_ckpt += 1
        if self._checkpoint_every and self._appends_since_ckpt >= self._checkpoint_every:
            try:
                await self.checkpoint()
            except AuditError:
                log.warning("periodic audit checkpoint refused/failed")
        return self._stored(row, fields["details"])

    async def query(
        self,
        tenant_id: str,
        *,
        event_type: str | None = None,
        actor: str | None = None,
        doc_id: str | None = None,
        after_tseq: int = 0,
        limit: int = 100,
    ) -> list[StoredAuditEvent]:
        """One tenant's events in chain order (tseq > after_tseq), newest last; `limit` capped at 1000.

        doc_id matches events whose details contain that exact string as a value (at any depth, e.g. in
        `context_doc_ids`) or as an object key — exact match, so "hr-1" never matches "hr-10".
        """
        limit = max(0, min(int(limit), MAX_QUERY_LIMIT))
        if limit == 0:
            return []
        sql = [f"SELECT {_COLS} FROM audit_events WHERE tenant_id = ? AND tseq > ?"]
        params: list[Any] = [nfc(tenant_id), int(after_tseq)]
        if event_type is not None:
            sql.append("AND event_type = ?")
            params.append(nfc(event_type))
        if actor is not None:
            sql.append("AND actor = ?")
            params.append(nfc(actor))
        if doc_id is not None:
            sql.append(
                "AND EXISTS (SELECT 1 FROM json_tree(audit_events.body, '$.details') AS jt "
                "WHERE (jt.type = 'text' AND jt.atom = ?) OR jt.key = ?)"
            )
            params += [nfc(doc_id), nfc(doc_id)]
        sql.append("ORDER BY tseq ASC LIMIT ?")
        params.append(limit)
        try:
            await self._ready()
            rows = await self._run(self._fetch_sync, " ".join(sql), tuple(params))
            return [self._stored_from_body(r) for r in rows]
        except AuditError:
            raise
        except Exception as e:
            log.error("audit query failed (%s)", type(e).__name__)
            raise AuditError("audit query failed") from e

    async def verify(self, tenant_id: str) -> ChainVerification:
        """Recompute the tenant chain (links, HMACs, body ↔ columns) and check it against every signed checkpoint.

        reason: "" | gap | prev_link | hash_mismatch | body_mismatch | truncated_vs_checkpoint |
        checkpoint_invalid (the checkpoint file itself is malformed / badly signed; first_broken_tseq=None).
        """
        tenant = nfc(tenant_id)
        try:
            await self._ready()
            return await self._run(self._verify_sync, tenant)
        except AuditError:
            raise
        except Exception as e:
            log.error("audit verify failed (%s)", type(e).__name__)
            raise AuditError("audit verify failed") from e

    async def checkpoint(self) -> dict[str, Any]:
        """Append HMAC-signed heads of ALL tenant chains to the checkpoint file; return the line.

        Refuses (AuditError) to sign heads that regressed vs the latest checkpoint (a head row missing or with
        a different hash) or when the checkpoint file is invalid — signing then would launder a truncation.
        """
        try:
            await self._ready()
            cp = await self._run(self._checkpoint_sync)
        except AuditError:
            raise
        except Exception as e:
            log.error("audit checkpoint failed (%s)", type(e).__name__)
            raise AuditError("audit checkpoint failed") from e
        self._appends_since_ckpt = 0
        return cp

    # ------------------------------------------------------------------ extras (CLI / seceval friendly)
    async def export_chain(self, tenant_id: str) -> list[dict[str, Any]]:
        """Every stored column of one tenant chain, in tseq order (verify offline with chain.verify_export)."""
        try:
            await self._ready()
            rows = await self._run(
                self._fetch_sync,
                f"SELECT {_COLS} FROM audit_events WHERE tenant_id = ? ORDER BY tseq ASC",
                (nfc(tenant_id),),
            )
        except AuditError:
            raise
        except Exception as e:
            raise AuditError("audit export failed") from e
        return [r.to_dict() for r in rows]

    async def tenants(self) -> list[str]:
        """Tenant chains present in the log (operator use only — never expose across tenants)."""
        try:
            await self._ready()
            return await self._run(self._tenants_sync)
        except Exception as e:
            raise AuditError("audit read failed") from e

    # ------------------------------------------------------------------ internals (event loop side)
    async def _ready(self) -> None:
        if self._conn is None or self._key is None:
            await self.init()

    async def _run(self, fn: Callable[..., T], *args: Any) -> T:
        if self._executor is None:
            raise AuditError("audit log is closed")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, functools.partial(fn, *args))

    @staticmethod
    def _stored(row: ChainRow, details: dict[str, Any]) -> StoredAuditEvent:
        return StoredAuditEvent(
            tenant_id=row.tenant_id,
            event_type=row.event_type,  # type: ignore[arg-type]
            actor=row.actor,
            request_id=row.request_id,
            ts_us=row.ts_us,
            details=details,
            seq=row.seq,
            tseq=row.tseq,
            prev_hash=row.prev_hash,
            hash=row.hash,
            body=row.body,
        )

    def _stored_from_body(self, row: ChainRow) -> StoredAuditEvent:
        """Event fields come from the HMAC-covered body (columns are only an index)."""
        try:
            obj = parse_body(row.body)
            return StoredAuditEvent(
                tenant_id=obj["tenant_id"],
                event_type=obj["event_type"],
                actor=obj["actor"],
                request_id=obj["request_id"],
                ts_us=obj["ts_us"],
                details=obj["details"],
                seq=row.seq,
                tseq=row.tseq,
                prev_hash=row.prev_hash,
                hash=row.hash,
                body=row.body,
            )
        except Exception as e:
            raise AuditError("audit log contains an unreadable event; run verify") from e

    # ------------------------------------------------------------------ internals (audit thread only)
    def _conn_or_raise(self) -> sqlite3.Connection:
        if self._conn is None:
            raise AuditError("audit log is not open")
        return self._conn

    def _open_sync(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        conn = open_connection(self._path)
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            if str(mode).lower() != "wal":
                log.warning("audit db not in WAL mode (%s)", mode)
            conn.executescript(SCHEMA_SQL)
            if conn.execute("PRAGMA user_version").fetchone()[0] == 0:
                conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        except BaseException:
            conn.close()
            raise
        self._conn = conn

    def _close_sync(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _healthy_sync(self) -> bool:
        conn = self._conn_or_raise()
        conn.execute("SELECT 1").fetchone()
        names = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'trigger' AND tbl_name = 'audit_events'"
            )
        }
        return names >= TRIGGER_NAMES

    def _append_sync(self, fields: dict[str, Any]) -> ChainRow:
        conn = self._conn_or_raise()
        key = self._key
        if key is None:
            raise AuditError("audit log is not open")
        tenant = fields["tenant_id"]
        conn.execute("BEGIN IMMEDIATE")
        try:
            tail = conn.execute(
                "SELECT tseq, hash FROM audit_events WHERE tenant_id = ? ORDER BY tseq DESC LIMIT 1",
                (tenant,),
            ).fetchone()
            tseq, prev = (tail[0] + 1, tail[1]) if tail else (1, genesis_hash(tenant))
            body = build_body(fields, tseq)
            h = chain_hash(key, prev, body)
            cur = conn.execute(
                "INSERT INTO audit_events (tenant_id, tseq, ts_us, event_type, actor, request_id, body, "
                "prev_hash, hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    tenant,
                    tseq,
                    fields["ts_us"],
                    fields["event_type"],
                    fields["actor"],
                    fields["request_id"],
                    body,
                    prev,
                    h,
                ),
            )
            seq = int(cur.lastrowid or 0)
            conn.execute("COMMIT")
        except BaseException:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK")
            raise
        return ChainRow(
            seq=seq,
            tenant_id=tenant,
            tseq=tseq,
            ts_us=fields["ts_us"],
            event_type=fields["event_type"],
            actor=fields["actor"],
            request_id=fields["request_id"],
            body=body,
            prev_hash=prev,
            hash=h,
        )

    def _fetch_sync(self, sql: str, params: tuple[Any, ...]) -> list[ChainRow]:
        return [_row(r) for r in self._conn_or_raise().execute(sql, params)]

    def _tenants_sync(self) -> list[str]:
        conn = self._conn_or_raise()
        return [r[0] for r in conn.execute("SELECT DISTINCT tenant_id FROM audit_events ORDER BY tenant_id")]

    def _iter_chain(self, tenant: str) -> Iterator[ChainRow]:
        cur = self._conn_or_raise().execute(
            f"SELECT {_COLS} FROM audit_events WHERE tenant_id = ? ORDER BY tseq ASC", (tenant,)
        )
        for r in cur:
            yield _row(r)

    def _read_checkpoints_sync(self) -> list[dict[str, Any]]:
        key = self._key
        if key is None:
            raise AuditError("audit log is not open")
        try:
            text = self._ckpt_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        except UnicodeDecodeError as e:
            raise CheckpointInvalid("audit checkpoint file is malformed") from e
        return parse_checkpoints(text, key)

    def _verify_sync(self, tenant: str) -> ChainVerification:
        key = self._key
        if key is None:
            raise AuditError("audit log is not open")
        try:
            checkpoints = self._read_checkpoints_sync()
            ckpt_ok = True
        except CheckpointInvalid:
            checkpoints, ckpt_ok = [], False
        res = verify_rows(tenant, self._iter_chain(tenant), key, witnesses=witnesses_for(checkpoints, tenant))
        if res.ok and not ckpt_ok:
            return res.model_copy(update={"ok": False, "reason": "checkpoint_invalid"})
        return res

    def _checkpoint_sync(self) -> dict[str, Any]:
        conn = self._conn_or_raise()
        key = self._key
        if key is None:
            raise AuditError("audit log is not open")
        previous = self._read_checkpoints_sync()  # CheckpointInvalid → refuse
        conn.execute("BEGIN")  # one read snapshot for the heads AND the continuity check
        try:
            heads = {
                t: {"tseq": n, "hash": h}
                for t, n, h in conn.execute(
                    "SELECT e.tenant_id, e.tseq, e.hash FROM audit_events e JOIN "
                    "(SELECT tenant_id, MAX(tseq) AS m FROM audit_events GROUP BY tenant_id) x "
                    "ON e.tenant_id = x.tenant_id AND e.tseq = x.m"
                )
            }
            regressed = 0
            if previous:
                for t, head in previous[-1]["heads"].items():
                    r = conn.execute(
                        "SELECT hash FROM audit_events WHERE tenant_id = ? AND tseq = ?", (t, head["tseq"])
                    ).fetchone()
                    if r is None or r[0] != head["hash"]:
                        regressed += 1
        finally:
            conn.execute("COMMIT")
        if regressed:
            log.warning(
                "audit checkpoint refused: %d chain head(s) regressed vs the last checkpoint", regressed
            )
            raise AuditError("audit checkpoint refused: chain heads regressed since the last checkpoint")
        cp = make_checkpoint(key, now_us(), heads)
        self._ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(cp, sort_keys=True, separators=(",", ":")) + "\n"
        fd = os.open(self._ckpt_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, line.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        return cp
