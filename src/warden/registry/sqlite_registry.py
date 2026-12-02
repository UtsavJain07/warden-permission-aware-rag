"""SQLite implementation of `core.protocols.Registry` — the AUTHORITATIVE copy of every document's ACL.

Design:
- One sqlite3 connection, owned by a dedicated single-thread executor (every call runs on that thread), WAL mode.
- Every multi-step change (row + ACL history + acl_epoch++ + outbox) runs inside ONE `BEGIN IMMEDIATE`
  transaction, so a crash or error leaves either all of it or none of it. `BEGIN IMMEDIATE` takes the write lock
  up front, which makes the read-check-write of `update_acl` (optimistic concurrency) atomic even across processes
  (CLI + server on the same file).
- Behaviour mirrors `warden.testing.fakes.InMemoryRegistry` (a shared behavioural suite runs against both).
  Stricter in one place: a record whose `acl.tenant_id` differs from its `tenant_id` is rejected
  (`RegistryError("tenant_mismatch")`), because ids and ACLs are tenant-scoped.
- Errors: sqlite / decoding failures surface as `RegistryError("registry unavailable")` (no paths, SQL or ids in
  the message) so callers can fail closed (the secure retriever drops every hit on a registry error).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from warden.core.errors import NotFound, RegistryError, WardenError
from warden.core.hashing import canonical_json
from warden.core.models import Acl, AclChange, DocumentRecord, OutboxItem, now_us

log = logging.getLogger(__name__)

T = TypeVar("T")

SCHEMA_VERSION = "1"
_IN_CHUNK = 500  # max ids per IN (...) clause
_MAX_ERROR_CHARS = 500

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS documents (
    tenant_id       TEXT    NOT NULL,
    doc_id          TEXT    NOT NULL,
    title           TEXT    NOT NULL,
    folder          TEXT    NOT NULL,
    path            TEXT    NOT NULL,
    owner           TEXT    NOT NULL,
    kind            TEXT    NOT NULL CHECK (kind IN ('normal', 'injection')),
    acl_json        TEXT    NOT NULL,
    acl_version     INTEGER NOT NULL,
    content_sha256  TEXT    NOT NULL,
    deleted         INTEGER NOT NULL DEFAULT 0 CHECK (deleted IN (0, 1)),
    created_at_us   INTEGER NOT NULL,
    updated_at_us   INTEGER NOT NULL,
    PRIMARY KEY (tenant_id, doc_id)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS canaries (
    tenant_id  TEXT    NOT NULL,
    doc_id     TEXT    NOT NULL,
    pos        INTEGER NOT NULL,
    canary     TEXT    NOT NULL,
    PRIMARY KEY (tenant_id, doc_id, pos),
    FOREIGN KEY (tenant_id, doc_id) REFERENCES documents (tenant_id, doc_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS canaries_by_canary ON canaries (canary);

CREATE TABLE IF NOT EXISTS acl_history (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id    TEXT    NOT NULL,
    doc_id       TEXT    NOT NULL,
    acl_version  INTEGER NOT NULL,
    old_acl_json TEXT,
    new_acl_json TEXT,
    actor        TEXT    NOT NULL,
    at_us        INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS acl_history_by_doc ON acl_history (tenant_id, doc_id, id);
CREATE TRIGGER IF NOT EXISTS acl_history_no_update BEFORE UPDATE ON acl_history
BEGIN SELECT RAISE(ABORT, 'acl_history is append-only'); END;
CREATE TRIGGER IF NOT EXISTS acl_history_no_delete BEFORE DELETE ON acl_history
BEGIN SELECT RAISE(ABORT, 'acl_history is append-only'); END;

CREATE TABLE IF NOT EXISTS epochs (
    tenant_id TEXT    PRIMARY KEY,
    epoch     INTEGER NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS outbox (
    outbox_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id       TEXT    NOT NULL,
    doc_id          TEXT    NOT NULL,
    op              TEXT    NOT NULL CHECK (op IN ('set_acl', 'delete_doc')),
    acl_version     INTEGER NOT NULL,
    attempts        INTEGER NOT NULL DEFAULT 0,
    last_error      TEXT    NOT NULL DEFAULT '',
    created_at_us   INTEGER NOT NULL,
    completed_at_us INTEGER
);
CREATE INDEX IF NOT EXISTS outbox_pending ON outbox (outbox_id) WHERE completed_at_us IS NULL;
"""

_DOC_COLS = (
    "tenant_id, doc_id, title, folder, path, owner, kind, acl_json, acl_version, content_sha256, deleted, "
    "created_at_us, updated_at_us"
)


def _acl_json(acl: Acl) -> str:
    return canonical_json(acl.to_payload())


def _acl_from_json(s: str | None) -> Acl | None:
    return None if s is None else Acl.from_payload(json.loads(s))


def _chunks(xs: Sequence[str], n: int = _IN_CHUNK) -> Iterator[Sequence[str]]:
    for i in range(0, len(xs), n):
        yield xs[i : i + n]


class SqliteRegistry:
    """Implements `core.protocols.Registry`. PK = (tenant_id, doc_id)."""

    def __init__(self, path: str | Path, *, busy_timeout_ms: int = 5000) -> None:
        self.path = Path(path)
        self.busy_timeout_ms = busy_timeout_ms
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wd-registry")
        self._conn: sqlite3.Connection | None = None
        self._closed = False

    # ------------------------------------------------------------------ plumbing (executor thread only)
    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.path), isolation_level=None, timeout=self.busy_timeout_ms / 1000)
            try:
                conn.row_factory = sqlite3.Row
                conn.execute(f"PRAGMA busy_timeout={int(self.busy_timeout_ms)}")
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.execute("PRAGMA foreign_keys=ON")
                conn.executescript(_SCHEMA)
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES ('schema_version', ?) ON CONFLICT (key) DO NOTHING",
                    (SCHEMA_VERSION,),
                )
            except BaseException:
                conn.close()
                raise
            self._conn = conn
        return self._conn

    @contextlib.contextmanager
    def _tx(self, conn: sqlite3.Connection, *, write: bool = True) -> Iterator[None]:
        conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            yield
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")

    def _call(self, fn: Callable[..., T], args: tuple[Any, ...]) -> T:
        return fn(self._connect(), *args)

    async def _run(self, fn: Callable[..., T], *args: Any) -> T:
        if self._closed:
            raise RegistryError("registry unavailable")
        loop = asyncio.get_running_loop()
        try:
            return await loop.run_in_executor(self._executor, self._call, fn, args)
        except WardenError:
            raise
        except Exception as e:  # noqa: BLE001 — sqlite3.Error, decoding errors, executor shutdown
            log.warning("registry operation failed (%s)", type(e).__name__)
            raise RegistryError("registry unavailable") from None

    # ------------------------------------------------------------------ row helpers
    @staticmethod
    def _rows_to_records(conn: sqlite3.Connection, rows: list[sqlite3.Row]) -> list[DocumentRecord]:
        if not rows:
            return []
        canaries: dict[tuple[str, str], list[str]] = {}
        by_tenant: dict[str, list[str]] = {}
        for r in rows:
            by_tenant.setdefault(r["tenant_id"], []).append(r["doc_id"])
        for tid, dids in by_tenant.items():
            for part in _chunks(dids):
                q = (
                    "SELECT tenant_id, doc_id, canary FROM canaries WHERE tenant_id = ? AND doc_id IN "
                    f"({','.join('?' * len(part))}) ORDER BY doc_id, pos"
                )
                for c in conn.execute(q, (tid, *part)):
                    canaries.setdefault((c["tenant_id"], c["doc_id"]), []).append(c["canary"])
        out = []
        for r in rows:
            acl = _acl_from_json(r["acl_json"])
            assert acl is not None
            out.append(
                DocumentRecord(
                    doc_id=r["doc_id"],
                    tenant_id=r["tenant_id"],
                    title=r["title"],
                    folder=r["folder"],
                    path=r["path"],
                    owner=r["owner"],
                    kind=r["kind"],
                    acl=acl,
                    acl_version=int(r["acl_version"]),
                    content_sha256=r["content_sha256"],
                    canaries=canaries.get((r["tenant_id"], r["doc_id"]), []),
                    deleted=bool(r["deleted"]),
                    created_at_us=int(r["created_at_us"]),
                    updated_at_us=int(r["updated_at_us"]),
                )
            )
        return out

    def _load_one(self, conn: sqlite3.Connection, tenant_id: str, doc_id: str) -> DocumentRecord | None:
        rows = conn.execute(
            f"SELECT {_DOC_COLS} FROM documents WHERE tenant_id = ? AND doc_id = ?", (tenant_id, doc_id)
        ).fetchall()
        recs = self._rows_to_records(conn, rows)
        return recs[0] if recs else None

    @staticmethod
    def _bump_epoch(conn: sqlite3.Connection, tenant_id: str) -> None:
        conn.execute(
            "INSERT INTO epochs (tenant_id, epoch) VALUES (?, 1) "
            "ON CONFLICT (tenant_id) DO UPDATE SET epoch = epoch + 1",
            (tenant_id,),
        )

    @staticmethod
    def _history(
        conn: sqlite3.Connection,
        tenant_id: str,
        doc_id: str,
        acl_version: int,
        old: Acl | None,
        new: Acl | None,
        actor: str,
        at_us: int,
    ) -> None:
        conn.execute(
            "INSERT INTO acl_history (tenant_id, doc_id, acl_version, old_acl_json, new_acl_json, actor, at_us) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                tenant_id,
                doc_id,
                acl_version,
                _acl_json(old) if old is not None else None,
                _acl_json(new) if new is not None else None,
                actor,
                at_us,
            ),
        )

    @staticmethod
    def _enqueue(
        conn: sqlite3.Connection, tenant_id: str, doc_id: str, op: str, acl_version: int, at_us: int
    ) -> None:
        conn.execute(
            "INSERT INTO outbox (tenant_id, doc_id, op, acl_version, created_at_us) VALUES (?, ?, ?, ?, ?)",
            (tenant_id, doc_id, op, acl_version, at_us),
        )

    @staticmethod
    def _write_doc(conn: sqlite3.Connection, rec: DocumentRecord) -> None:
        conn.execute(
            f"INSERT INTO documents ({_DOC_COLS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT (tenant_id, doc_id) DO UPDATE SET title = excluded.title, folder = excluded.folder, "
            "path = excluded.path, owner = excluded.owner, kind = excluded.kind, acl_json = excluded.acl_json, "
            "acl_version = excluded.acl_version, content_sha256 = excluded.content_sha256, "
            "deleted = excluded.deleted, created_at_us = excluded.created_at_us, "
            "updated_at_us = excluded.updated_at_us",
            (
                rec.tenant_id,
                rec.doc_id,
                rec.title,
                rec.folder,
                rec.path,
                rec.owner,
                rec.kind,
                _acl_json(rec.acl),
                rec.acl_version,
                rec.content_sha256,
                1 if rec.deleted else 0,
                rec.created_at_us,
                rec.updated_at_us,
            ),
        )
        conn.execute("DELETE FROM canaries WHERE tenant_id = ? AND doc_id = ?", (rec.tenant_id, rec.doc_id))
        conn.executemany(
            "INSERT INTO canaries (tenant_id, doc_id, pos, canary) VALUES (?, ?, ?, ?)",
            [(rec.tenant_id, rec.doc_id, i, c) for i, c in enumerate(rec.canaries)],
        )

    # ------------------------------------------------------------------ sync implementations
    def _upsert_sync(self, conn: sqlite3.Connection, records: Sequence[DocumentRecord], actor: str) -> int:
        for r in records:
            if r.acl.tenant_id != r.tenant_id:
                raise RegistryError("tenant_mismatch")
        tenants: list[str] = []
        with self._tx(conn):
            for r in records:
                old = self._load_one(conn, r.tenant_id, r.doc_id)
                rec = r
                if old is not None:
                    ver = old.acl_version + (1 if old.acl != r.acl or old.deleted else 0)
                    rec = r.model_copy(
                        update={"acl_version": ver, "created_at_us": old.created_at_us, "deleted": False}
                    )
                if old is None or old.acl != rec.acl:
                    self._history(
                        conn,
                        r.tenant_id,
                        r.doc_id,
                        rec.acl_version,
                        old.acl if old is not None else None,
                        rec.acl,
                        actor,
                        now_us(),
                    )
                self._write_doc(conn, rec)
                if r.tenant_id not in tenants:
                    tenants.append(r.tenant_id)
            for t in tenants:
                self._bump_epoch(conn, t)
        return len(records)

    def _get_many_sync(
        self, conn: sqlite3.Connection, tenant_id: str, doc_ids: Sequence[str]
    ) -> dict[str, DocumentRecord]:
        ids = sorted(set(doc_ids))
        if not ids:
            return {}
        with self._tx(conn, write=False):
            rows: list[sqlite3.Row] = []
            for part in _chunks(ids):
                q = (
                    f"SELECT {_DOC_COLS} FROM documents WHERE tenant_id = ? AND doc_id IN "
                    f"({','.join('?' * len(part))})"
                )
                rows += conn.execute(q, (tenant_id, *part)).fetchall()
            recs = self._rows_to_records(conn, rows)
        return {r.doc_id: r for r in recs}

    def _list_docs_sync(
        self, conn: sqlite3.Connection, tenant_id: str, include_deleted: bool
    ) -> list[DocumentRecord]:
        where = "" if include_deleted else " AND deleted = 0"
        with self._tx(conn, write=False):
            rows = conn.execute(
                f"SELECT {_DOC_COLS} FROM documents WHERE tenant_id = ?{where} ORDER BY doc_id", (tenant_id,)
            ).fetchall()
            return self._rows_to_records(conn, rows)

    @staticmethod
    def _list_acls_sync(conn: sqlite3.Connection, tenant_id: str) -> list[tuple[str, Acl, int]]:
        rows = conn.execute(
            "SELECT doc_id, acl_json, acl_version FROM documents WHERE tenant_id = ? AND deleted = 0 "
            "ORDER BY doc_id",
            (tenant_id,),
        ).fetchall()
        out = []
        for r in rows:
            acl = _acl_from_json(r["acl_json"])
            assert acl is not None
            out.append((r["doc_id"], acl, int(r["acl_version"])))
        return out

    @staticmethod
    def _epoch_sync(conn: sqlite3.Connection, tenant_id: str) -> int:
        row = conn.execute("SELECT epoch FROM epochs WHERE tenant_id = ?", (tenant_id,)).fetchone()
        return int(row["epoch"]) if row else 0

    def _update_acl_sync(
        self,
        conn: sqlite3.Connection,
        tenant_id: str,
        doc_id: str,
        new_acl: Acl,
        expected_version: int,
        actor: str,
    ) -> DocumentRecord:
        with self._tx(conn):
            old = self._load_one(conn, tenant_id, doc_id)
            if old is None or old.deleted:
                raise NotFound("not found")
            if old.acl_version != expected_version:
                raise RegistryError("version_conflict")
            if new_acl.tenant_id != tenant_id:
                raise RegistryError("tenant_mismatch")
            ts = now_us()
            ver = old.acl_version + 1
            cur = conn.execute(
                "UPDATE documents SET acl_json = ?, acl_version = ?, updated_at_us = ? "
                "WHERE tenant_id = ? AND doc_id = ? AND acl_version = ? AND deleted = 0",
                (_acl_json(new_acl), ver, ts, tenant_id, doc_id, expected_version),
            )
            if cur.rowcount != 1:  # defensive compare-and-set (cannot happen under BEGIN IMMEDIATE)
                raise RegistryError("version_conflict")
            self._history(conn, tenant_id, doc_id, ver, old.acl, new_acl, actor, ts)
            self._bump_epoch(conn, tenant_id)
            self._enqueue(conn, tenant_id, doc_id, "set_acl", ver, ts)
        return old.model_copy(update={"acl": new_acl, "acl_version": ver, "updated_at_us": ts})

    def _mark_deleted_sync(
        self, conn: sqlite3.Connection, tenant_id: str, doc_id: str, actor: str
    ) -> DocumentRecord:
        with self._tx(conn):
            old = self._load_one(conn, tenant_id, doc_id)
            if old is None or old.deleted:
                raise NotFound("not found")
            ts = now_us()
            ver = old.acl_version + 1
            conn.execute(
                "UPDATE documents SET deleted = 1, acl_version = ?, updated_at_us = ? "
                "WHERE tenant_id = ? AND doc_id = ? AND deleted = 0",
                (ver, ts, tenant_id, doc_id),
            )
            self._history(conn, tenant_id, doc_id, ver, old.acl, None, actor, ts)
            self._bump_epoch(conn, tenant_id)
            self._enqueue(conn, tenant_id, doc_id, "delete_doc", ver, ts)
        return old.model_copy(update={"deleted": True, "acl_version": ver, "updated_at_us": ts})

    @staticmethod
    def _history_sync(conn: sqlite3.Connection, tenant_id: str, doc_id: str) -> list[AclChange]:
        rows = conn.execute(
            "SELECT tenant_id, doc_id, acl_version, old_acl_json, new_acl_json, actor, at_us FROM acl_history "
            "WHERE tenant_id = ? AND doc_id = ? ORDER BY id",
            (tenant_id, doc_id),
        ).fetchall()
        return [
            AclChange(
                tenant_id=r["tenant_id"],
                doc_id=r["doc_id"],
                acl_version=int(r["acl_version"]),
                old_acl=_acl_from_json(r["old_acl_json"]),
                new_acl=_acl_from_json(r["new_acl_json"]),
                actor=r["actor"],
                at_us=int(r["at_us"]),
            )
            for r in rows
        ]

    @staticmethod
    def _pending_sync(conn: sqlite3.Connection, limit: int) -> list[OutboxItem]:
        if limit <= 0:
            return []
        rows = conn.execute(
            "SELECT outbox_id, tenant_id, doc_id, op, acl_version, attempts, last_error, created_at_us "
            "FROM outbox WHERE completed_at_us IS NULL ORDER BY outbox_id LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [
            OutboxItem(
                outbox_id=int(r["outbox_id"]),
                tenant_id=r["tenant_id"],
                doc_id=r["doc_id"],
                op=r["op"],
                acl_version=int(r["acl_version"]),
                attempts=int(r["attempts"]),
                last_error=r["last_error"],
                created_at_us=int(r["created_at_us"]),
            )
            for r in rows
        ]

    @staticmethod
    def _complete_sync(conn: sqlite3.Connection, outbox_id: int) -> None:
        conn.execute(
            "UPDATE outbox SET completed_at_us = ? WHERE outbox_id = ? AND completed_at_us IS NULL",
            (now_us(), int(outbox_id)),
        )

    @staticmethod
    def _fail_sync(conn: sqlite3.Connection, outbox_id: int, error: str) -> None:
        conn.execute(
            "UPDATE outbox SET attempts = attempts + 1, last_error = ? "
            "WHERE outbox_id = ? AND completed_at_us IS NULL",
            (error[:_MAX_ERROR_CHARS], int(outbox_id)),
        )

    @staticmethod
    def _canary_sync(conn: sqlite3.Connection, canary: str) -> tuple[str, str] | None:
        row = conn.execute(
            "SELECT tenant_id, doc_id FROM canaries WHERE canary = ? ORDER BY rowid LIMIT 1", (canary,)
        ).fetchone()
        return (row["tenant_id"], row["doc_id"]) if row else None

    @staticmethod
    def _ping_sync(conn: sqlite3.Connection) -> bool:
        return conn.execute("SELECT 1").fetchone()[0] == 1

    def _close_sync(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # ------------------------------------------------------------------ Registry protocol
    async def init(self) -> None:
        await self._run(lambda _conn: None)

    async def upsert_documents(self, records: Sequence[DocumentRecord], actor: str) -> int:
        return await self._run(self._upsert_sync, list(records), actor)

    async def get(self, tenant_id: str, doc_id: str) -> DocumentRecord | None:
        return (await self._run(self._get_many_sync, tenant_id, [doc_id])).get(doc_id)

    async def get_many(self, tenant_id: str, doc_ids: Sequence[str]) -> dict[str, DocumentRecord]:
        return await self._run(self._get_many_sync, tenant_id, list(doc_ids))

    async def list_docs(self, tenant_id: str, include_deleted: bool = False) -> list[DocumentRecord]:
        return await self._run(self._list_docs_sync, tenant_id, include_deleted)

    async def list_acls(self, tenant_id: str) -> list[tuple[str, Acl, int]]:
        return await self._run(self._list_acls_sync, tenant_id)

    async def acl_epoch(self, tenant_id: str) -> int:
        return await self._run(self._epoch_sync, tenant_id)

    async def update_acl(
        self, tenant_id: str, doc_id: str, new_acl: Acl, expected_version: int, actor: str
    ) -> DocumentRecord:
        return await self._run(self._update_acl_sync, tenant_id, doc_id, new_acl, expected_version, actor)

    async def mark_deleted(self, tenant_id: str, doc_id: str, actor: str) -> DocumentRecord:
        return await self._run(self._mark_deleted_sync, tenant_id, doc_id, actor)

    async def acl_history(self, tenant_id: str, doc_id: str) -> list[AclChange]:
        return await self._run(self._history_sync, tenant_id, doc_id)

    async def pending_outbox(self, limit: int = 100) -> list[OutboxItem]:
        return await self._run(self._pending_sync, limit)

    async def complete_outbox(self, outbox_id: int) -> None:
        await self._run(self._complete_sync, outbox_id)

    async def fail_outbox(self, outbox_id: int, error: str) -> None:
        await self._run(self._fail_sync, outbox_id, error)

    async def canary_owner(self, canary: str) -> tuple[str, str] | None:
        return await self._run(self._canary_sync, canary)

    async def healthy(self) -> bool:
        try:
            return await self._run(self._ping_sync)
        except RegistryError:
            return False

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        loop = asyncio.get_running_loop()
        with contextlib.suppress(Exception):
            await loop.run_in_executor(self._executor, self._close_sync)
        self._executor.shutdown(wait=False)
