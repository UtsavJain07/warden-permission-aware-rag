"""SqliteDirectory: the source of truth for tenants and users (keyed by (tenant_id, user_id)).

Every sqlite3 call runs on ONE dedicated thread (a single-worker executor owning the only connection), so the
connection is never shared across threads and all operations are serialized. Every mutation runs in a single
`BEGIN IMMEDIATE` transaction together with its `directory_version` bump, so a reader never observes new user
attributes under an old version (the visibility memo is keyed on that version).

Schema:
  tenants(tenant_id PK, name, tenancy, industry)
  users(tenant_id → tenants, user_id, display_name, title, roles JSON, groups JSON, clearance 0..3, active 0|1,
        PRIMARY KEY (tenant_id, user_id))
  meta(id = 1, version)  — directory_version, bumped by every mutation that changes something
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from warden.core.errors import NotFound
from warden.core.models import DirectoryUser, Tenant

__all__ = ["SqliteDirectory"]

log = logging.getLogger(__name__)

T = TypeVar("T")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tenants (
    tenant_id TEXT PRIMARY KEY NOT NULL,
    name      TEXT NOT NULL,
    tenancy   TEXT NOT NULL CHECK (tenancy IN ('pooled', 'siloed')),
    industry  TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS users (
    tenant_id    TEXT NOT NULL REFERENCES tenants(tenant_id),
    user_id      TEXT NOT NULL,
    display_name TEXT NOT NULL,
    title        TEXT NOT NULL DEFAULT '',
    roles        TEXT NOT NULL DEFAULT '[]',
    groups       TEXT NOT NULL DEFAULT '[]',
    clearance    INTEGER NOT NULL CHECK (clearance BETWEEN 0 AND 3),
    active       INTEGER NOT NULL CHECK (active IN (0, 1)),
    PRIMARY KEY (tenant_id, user_id)
);
CREATE INDEX IF NOT EXISTS users_by_user_id ON users(user_id);
CREATE TABLE IF NOT EXISTS meta (
    id      INTEGER PRIMARY KEY CHECK (id = 1),
    version INTEGER NOT NULL
);
INSERT OR IGNORE INTO meta (id, version) VALUES (1, 0);
"""

_USER_COLS = "tenant_id, user_id, display_name, title, roles, groups, clearance, active"


def _user_row(u: DirectoryUser) -> tuple[Any, ...]:
    return (
        u.tenant_id,
        u.user_id,
        u.display_name,
        u.title,
        json.dumps(sorted(u.roles)),
        json.dumps(sorted(u.groups)),
        int(u.clearance),
        1 if u.active else 0,
    )


def _user_from_row(r: sqlite3.Row | tuple[Any, ...]) -> DirectoryUser:
    # Re-validated through the model: a corrupted row raises instead of yielding odd attributes.
    return DirectoryUser(
        tenant_id=r[0],
        user_id=r[1],
        display_name=r[2],
        title=r[3],
        roles=frozenset(json.loads(r[4])),
        groups=frozenset(json.loads(r[5])),
        clearance=int(r[6]),
        active=bool(r[7]),
    )


def _tenant_row(t: Tenant) -> tuple[Any, ...]:
    return (t.tenant_id, t.name, t.tenancy, t.industry)


def _tenant_from_row(r: tuple[Any, ...]) -> Tenant:
    return Tenant(tenant_id=r[0], name=r[1], tenancy=r[2], industry=r[3])


class SqliteDirectory:
    """Directory protocol on SQLite. `path` may be ":memory:" (single connection → works)."""

    def __init__(self, path: str | Path) -> None:
        self._path = str(path)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="warden-directory")
        self._conn: sqlite3.Connection | None = None
        self._thread_id: int | None = None
        self._closed = False

    def __repr__(self) -> str:
        return "SqliteDirectory()"

    # ------------------------------------------------------------------ plumbing (executor thread only)
    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            if self._path != ":memory:":
                Path(self._path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self._path, isolation_level=None, timeout=10.0)
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 10000")
            if self._path != ":memory:":
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA synchronous = NORMAL")
            conn.executescript(_SCHEMA)
            self._conn = conn
            self._thread_id = threading.get_ident()
        return self._conn

    async def _run(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        if self._closed:
            raise RuntimeError("directory is closed")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, lambda: fn(self._connect()))

    @staticmethod
    def _write(conn: sqlite3.Connection, body: Callable[[sqlite3.Connection], T]) -> T:
        conn.execute("BEGIN IMMEDIATE")
        try:
            out = body(conn)
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")
        return out

    @staticmethod
    def _version(conn: sqlite3.Connection) -> int:
        return int(conn.execute("SELECT version FROM meta WHERE id = 1").fetchone()[0])

    @staticmethod
    def _bump(conn: sqlite3.Connection) -> int:
        conn.execute("UPDATE meta SET version = version + 1 WHERE id = 1")
        return SqliteDirectory._version(conn)

    @staticmethod
    def _require_tenant(conn: sqlite3.Connection, tenant_id: str) -> None:
        if conn.execute("SELECT 1 FROM tenants WHERE tenant_id = ?", (tenant_id,)).fetchone() is None:
            raise NotFound("unknown tenant")

    # ------------------------------------------------------------------ lifecycle
    async def init(self) -> None:
        """Create the schema (idempotent). Called lazily by every operation as well."""
        await self._run(lambda conn: None)

    async def healthy(self) -> bool:
        try:
            await self._run(lambda conn: conn.execute("SELECT 1").fetchone())
            return True
        except Exception:  # noqa: BLE001
            log.warning("directory health check failed", exc_info=True)
            return False

    async def aclose(self) -> None:
        if self._closed:
            return

        def _close(_: sqlite3.Connection | None = None) -> None:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, _close)
        self._closed = True
        self._executor.shutdown(wait=True)

    # ------------------------------------------------------------------ reads
    async def version(self) -> int:
        return await self._run(self._version)

    async def get_tenant(self, tenant_id: str) -> Tenant | None:
        def q(conn: sqlite3.Connection) -> Tenant | None:
            r = conn.execute(
                "SELECT tenant_id, name, tenancy, industry FROM tenants WHERE tenant_id = ?", (tenant_id,)
            ).fetchone()
            return _tenant_from_row(r) if r else None

        return await self._run(q)

    async def list_tenants(self) -> list[Tenant]:
        def q(conn: sqlite3.Connection) -> list[Tenant]:
            rows = conn.execute(
                "SELECT tenant_id, name, tenancy, industry FROM tenants ORDER BY tenant_id"
            ).fetchall()
            return [_tenant_from_row(r) for r in rows]

        return await self._run(q)

    async def get_user(self, tenant_id: str, user_id: str) -> DirectoryUser | None:
        """None if absent OR if the stored user's tenant differs from `tenant_id`."""

        def q(conn: sqlite3.Connection) -> DirectoryUser | None:
            r = conn.execute(
                f"SELECT {_USER_COLS} FROM users WHERE tenant_id = ? AND user_id = ?", (tenant_id, user_id)
            ).fetchone()
            return _user_from_row(r) if r else None

        u = await self._run(q)
        if u is None or u.tenant_id != tenant_id or u.user_id != user_id:
            return None
        return u

    async def find_user_tenants(self, user_id: str) -> list[str]:
        """Tenants that have a user with this id (used only to label auth failures as tenant_mismatch)."""

        def q(conn: sqlite3.Connection) -> list[str]:
            rows = conn.execute(
                "SELECT tenant_id FROM users WHERE user_id = ? ORDER BY tenant_id", (user_id,)
            ).fetchall()
            return [r[0] for r in rows]

        return await self._run(q)

    async def list_users(self, tenant_id: str | None = None) -> list[DirectoryUser]:
        def q(conn: sqlite3.Connection) -> list[DirectoryUser]:
            if tenant_id is None:
                rows = conn.execute(f"SELECT {_USER_COLS} FROM users ORDER BY user_id, tenant_id").fetchall()
            else:
                rows = conn.execute(
                    f"SELECT {_USER_COLS} FROM users WHERE tenant_id = ? ORDER BY user_id", (tenant_id,)
                ).fetchall()
            return [_user_from_row(r) for r in rows]

        return await self._run(q)

    # ------------------------------------------------------------------ writes
    async def upsert_tenant(self, tenant: Tenant) -> int:
        """Insert/replace a tenant; bumps and returns directory_version."""
        row = _tenant_row(tenant)

        def body(conn: sqlite3.Connection) -> int:
            conn.execute(
                "INSERT INTO tenants (tenant_id, name, tenancy, industry) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(tenant_id) DO UPDATE SET name = excluded.name, tenancy = excluded.tenancy, "
                "industry = excluded.industry",
                row,
            )
            return self._bump(conn)

        return await self._run(lambda conn: self._write(conn, body))

    async def upsert_user(self, user: DirectoryUser) -> int:
        """Insert/replace; bumps and returns directory_version. The user's tenant must exist (NotFound)."""
        if not isinstance(user, DirectoryUser):
            raise TypeError("upsert_user() expects a DirectoryUser")
        row = _user_row(user)

        def body(conn: sqlite3.Connection) -> int:
            self._require_tenant(conn, user.tenant_id)
            conn.execute(f"INSERT OR REPLACE INTO users ({_USER_COLS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", row)
            return self._bump(conn)

        return await self._run(lambda conn: self._write(conn, body))

    async def set_active(self, tenant_id: str, user_id: str, active: bool) -> int:
        """Activate / deactivate; bumps and returns directory_version. Unknown (tenant, user) → NotFound."""

        def body(conn: sqlite3.Connection) -> int:
            cur = conn.execute(
                "UPDATE users SET active = ? WHERE tenant_id = ? AND user_id = ?",
                (1 if active else 0, tenant_id, user_id),
            )
            if cur.rowcount != 1:
                raise NotFound("unknown user")
            return self._bump(conn)

        return await self._run(lambda conn: self._write(conn, body))

    async def seed(self, tenants: Sequence[Tenant], users: Sequence[DirectoryUser]) -> int:
        """Idempotent load (one transaction): upsert tenants then users. The version is bumped ONCE, and only
        if something actually changed, so re-seeding an unchanged spec does not invalidate visibility memos.
        Users absent from `users` are left untouched (seed never deletes)."""
        trows = [_tenant_row(t) for t in tenants]
        urows = [_user_row(u) for u in users]

        def body(conn: sqlite3.Connection) -> int:
            changed = False
            for row in trows:
                cur = conn.execute(
                    "SELECT tenant_id, name, tenancy, industry FROM tenants WHERE tenant_id = ?", (row[0],)
                ).fetchone()
                if cur is None or tuple(cur) != row:
                    conn.execute(
                        "INSERT INTO tenants (tenant_id, name, tenancy, industry) VALUES (?, ?, ?, ?) "
                        "ON CONFLICT(tenant_id) DO UPDATE SET name = excluded.name, "
                        "tenancy = excluded.tenancy, industry = excluded.industry",
                        row,
                    )
                    changed = True
            for row in urows:
                self._require_tenant(conn, row[0])
                cur = conn.execute(
                    f"SELECT {_USER_COLS} FROM users WHERE tenant_id = ? AND user_id = ?", (row[0], row[1])
                ).fetchone()
                if cur is None or tuple(cur) != row:
                    conn.execute(
                        f"INSERT OR REPLACE INTO users ({_USER_COLS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", row
                    )
                    changed = True
            return self._bump(conn) if changed else self._version(conn)

        return await self._run(lambda conn: self._write(conn, body))

    # ------------------------------------------------------------------ test/diagnostic hooks
    @property
    def worker_thread_id(self) -> int | None:
        """Ident of the single thread that owns the sqlite connection (None before first use)."""
        return self._thread_id
