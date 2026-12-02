"""SqliteRegistry-specific behaviour: durability, atomicity (ONE transaction), concurrency, leak-free errors."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest

from warden.core.errors import NotFound, RegistryError
from warden.registry.sqlite_registry import SqliteRegistry

from .helpers import make_acl, make_record

ENG = make_acl("acme", 1, groups=("eng",))
HR = make_acl("acme", 2, groups=("hr",))


async def _snapshot(reg: SqliteRegistry) -> tuple:
    return (
        await reg.list_docs("acme", include_deleted=True),
        await reg.acl_epoch("acme"),
        [await reg.acl_history("acme", d) for d in ("acme-a", "acme-b")],
        await reg.pending_outbox(1000),
    )


async def test_schema_tables_and_wal(sqlite_registry: SqliteRegistry) -> None:
    con = sqlite3.connect(sqlite_registry.path)
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert {"documents", "acl_history", "epochs", "outbox", "canaries"} <= tables
        assert con.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        pk = [r[1] for r in con.execute("PRAGMA table_info(documents)") if r[5]]
        assert pk == ["tenant_id", "doc_id"]
    finally:
        con.close()


async def test_lazy_init_without_explicit_init(tmp_path: Path) -> None:
    reg = SqliteRegistry(tmp_path / "sub" / "dir" / "reg.sqlite")
    try:
        assert await reg.upsert_documents([make_record("acme", "acme-a")], actor="system") == 1
        assert (await reg.get("acme", "acme-a")) is not None
    finally:
        await reg.aclose()


async def test_data_survives_reopen(tmp_path: Path) -> None:
    path = tmp_path / "reg.sqlite"
    r1 = SqliteRegistry(path)
    await r1.upsert_documents([make_record("acme", "acme-a", canaries=["WDN-ACME-AAAAAAAA"])], "system")
    await r1.update_acl("acme", "acme-a", HR, 1, actor="acme.adam")
    before = await _snapshot(r1)
    await r1.aclose()
    r2 = SqliteRegistry(path)
    try:
        assert await _snapshot(r2) == before
        assert await r2.canary_owner("WDN-ACME-AAAAAAAA") == ("acme", "acme-a")
    finally:
        await r2.aclose()


async def test_upsert_batch_is_atomic(sqlite_registry: SqliteRegistry) -> None:
    """A bad record anywhere in the batch → nothing from the batch is written."""
    await sqlite_registry.upsert_documents([make_record("acme", "acme-a", acl=ENG)], "system")
    before = await _snapshot(sqlite_registry)
    bad = make_record("acme", "acme-b", acl=make_acl("globex"))  # ACL of another tenant
    with pytest.raises(RegistryError) as ei:
        await sqlite_registry.upsert_documents(
            [make_record("acme", "acme-a", acl=HR), make_record("acme", "acme-c"), bad], "system"
        )
    assert str(ei.value) == "tenant_mismatch"
    assert await _snapshot(sqlite_registry) == before


@pytest.mark.parametrize("step", ["_history", "_bump_epoch", "_enqueue"])
async def test_update_acl_rolls_back_when_any_step_fails(
    sqlite_registry: SqliteRegistry, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    await sqlite_registry.upsert_documents([make_record("acme", "acme-a", acl=ENG)], "system")
    before = await _snapshot(sqlite_registry)

    def boom(*_a, **_k):
        raise sqlite3.OperationalError("disk I/O error at /secret/path")

    monkeypatch.setattr(SqliteRegistry, step, staticmethod(boom))
    with pytest.raises(RegistryError) as ei:
        await sqlite_registry.update_acl("acme", "acme-a", HR, 1, actor="acme.adam")
    assert str(ei.value) == "registry unavailable"
    monkeypatch.undo()
    assert await _snapshot(sqlite_registry) == before  # row, history, epoch, outbox: all or nothing


@pytest.mark.parametrize("step", ["_history", "_bump_epoch", "_enqueue"])
async def test_mark_deleted_rolls_back_when_any_step_fails(
    sqlite_registry: SqliteRegistry, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    await sqlite_registry.upsert_documents([make_record("acme", "acme-a", acl=ENG)], "system")
    before = await _snapshot(sqlite_registry)

    def boom(*_a, **_k):
        raise sqlite3.OperationalError("boom")

    monkeypatch.setattr(SqliteRegistry, step, staticmethod(boom))
    with pytest.raises(RegistryError):
        await sqlite_registry.mark_deleted("acme", "acme-a", actor="acme.adam")
    monkeypatch.undo()
    assert await _snapshot(sqlite_registry) == before
    assert (await sqlite_registry.get("acme", "acme-a")).deleted is False


async def test_upsert_rolls_back_when_epoch_bump_fails(
    sqlite_registry: SqliteRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = await _snapshot(sqlite_registry)

    def boom(*_a, **_k):
        raise sqlite3.OperationalError("boom")

    monkeypatch.setattr(SqliteRegistry, "_bump_epoch", staticmethod(boom))
    with pytest.raises(RegistryError):
        await sqlite_registry.upsert_documents([make_record("acme", "acme-a")], "system")
    monkeypatch.undo()
    assert await _snapshot(sqlite_registry) == before
    assert await sqlite_registry.canary_owner("WDN-ACME-AAAAAAAA") is None


async def test_concurrent_updates_with_same_expected_version_one_wins(
    sqlite_registry: SqliteRegistry,
) -> None:
    await sqlite_registry.upsert_documents([make_record("acme", "acme-a", acl=ENG)], "system")
    acls = [make_acl("acme", 1, groups=(f"g{i}",)) for i in range(20)]
    res = await asyncio.gather(
        *(sqlite_registry.update_acl("acme", "acme-a", a, 1, actor="acme.adam") for a in acls),
        return_exceptions=True,
    )
    ok = [r for r in res if not isinstance(r, Exception)]
    errs = [r for r in res if isinstance(r, Exception)]
    assert len(ok) == 1 and len(errs) == 19
    assert all(isinstance(e, RegistryError) and str(e) == "version_conflict" for e in errs)
    rec = await sqlite_registry.get("acme", "acme-a")
    assert rec.acl_version == 2 and rec.acl == ok[0].acl
    assert len(await sqlite_registry.pending_outbox()) == 1


async def test_two_connections_on_one_file_see_each_other(tmp_path: Path) -> None:
    """CLI + server processes share one file: optimistic concurrency holds across connections."""
    path = tmp_path / "shared.sqlite"
    a, b = SqliteRegistry(path), SqliteRegistry(path)
    try:
        await a.upsert_documents([make_record("acme", "acme-a", acl=ENG)], "system")
        assert (await b.get("acme", "acme-a")).acl_version == 1
        await a.update_acl("acme", "acme-a", HR, 1, actor="acme.adam")
        with pytest.raises(RegistryError, match="version_conflict"):
            await b.update_acl("acme", "acme-a", ENG, 1, actor="acme.root")
        assert (await b.get("acme", "acme-a")).acl == HR
        assert await b.acl_epoch("acme") == 2
    finally:
        await a.aclose()
        await b.aclose()


async def test_acl_history_is_append_only(sqlite_registry: SqliteRegistry) -> None:
    await sqlite_registry.upsert_documents([make_record("acme", "acme-a")], "system")
    con = sqlite3.connect(sqlite_registry.path)
    try:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            con.execute("UPDATE acl_history SET actor = 'mallory'")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            con.execute("DELETE FROM acl_history")
    finally:
        con.close()


async def test_get_many_handles_large_id_lists(sqlite_registry: SqliteRegistry) -> None:
    recs = [make_record("acme", f"acme-{i:04d}", canaries=[f"WDN-ACME-{i:08X}"]) for i in range(1200)]
    await sqlite_registry.upsert_documents(recs, "system")
    got = await sqlite_registry.get_many("acme", [r.doc_id for r in recs] + ["missing"])
    assert len(got) == 1200
    assert got["acme-0777"].canaries == [f"WDN-ACME-{777:08X}"]


async def test_storage_errors_are_leak_free_registry_errors(tmp_path: Path) -> None:
    bad_dir = tmp_path / "i-am-a-directory"
    bad_dir.mkdir()
    reg = SqliteRegistry(bad_dir)  # a directory can't be opened as a database
    try:
        with pytest.raises(RegistryError) as ei:
            await reg.get("acme", "acme-secret-doc")
        msg = str(ei.value)
        assert msg == "registry unavailable"
        assert "i-am-a-directory" not in msg and "acme" not in msg
        assert ei.value.__cause__ is None
        assert await reg.healthy() is False
    finally:
        await reg.aclose()


async def test_closed_registry_fails_closed(tmp_path: Path) -> None:
    reg = SqliteRegistry(tmp_path / "reg.sqlite")
    await reg.upsert_documents([make_record("acme", "acme-a")], "system")
    await reg.aclose()
    await reg.aclose()  # idempotent
    assert await reg.healthy() is False
    with pytest.raises(RegistryError):
        await reg.get_many("acme", ["acme-a"])


async def test_not_found_is_not_wrapped(sqlite_registry: SqliteRegistry) -> None:
    with pytest.raises(NotFound):
        await sqlite_registry.update_acl("acme", "missing", ENG, 1, actor="x")
    with pytest.raises(NotFound):
        await sqlite_registry.mark_deleted("acme", "missing", actor="x")


async def test_long_outbox_errors_are_truncated(sqlite_registry: SqliteRegistry) -> None:
    await sqlite_registry.upsert_documents([make_record("acme", "acme-a")], "system")
    await sqlite_registry.update_acl("acme", "acme-a", HR, 1, actor="acme.adam")
    [item] = await sqlite_registry.pending_outbox()
    await sqlite_registry.fail_outbox(item.outbox_id, "x" * 5000)
    [item] = await sqlite_registry.pending_outbox()
    assert item.attempts == 1 and len(item.last_error) == 500
