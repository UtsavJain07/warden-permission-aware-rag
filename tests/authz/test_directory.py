from __future__ import annotations

import asyncio
import sqlite3
import threading

import pytest

from warden.authz.directory import SqliteDirectory
from warden.core.errors import NotFound
from warden.core.models import DirectoryUser, Tenant
from warden.core.protocols import Directory


@pytest.fixture
async def directory(settings):
    d = SqliteDirectory(settings.registry.directory_path)
    yield d
    await d.aclose()


@pytest.fixture
async def seeded(directory, mini_spec):
    await directory.seed(mini_spec.tenants, mini_spec.users)
    return directory


def test_protocol(tmp_path) -> None:
    assert isinstance(SqliteDirectory(tmp_path / "d.sqlite"), Directory)


async def test_empty_directory(directory) -> None:
    assert await directory.version() == 0
    assert await directory.list_tenants() == []
    assert await directory.list_users() == []
    assert await directory.get_user("acme", "acme.alice") is None
    assert await directory.get_tenant("acme") is None


async def test_seed_and_read_back(seeded, mini_spec) -> None:
    assert await seeded.version() == 1
    assert await seeded.list_tenants() == sorted(mini_spec.tenants, key=lambda t: t.tenant_id)
    assert await seeded.get_tenant("initech") == next(
        t for t in mini_spec.tenants if t.tenant_id == "initech"
    )
    for u in mini_spec.users:
        assert await seeded.get_user(u.tenant_id, u.user_id) == u  # frozensets, clearance, active round-trip
    acme = await seeded.list_users("acme")
    assert [u.user_id for u in acme] == sorted(u.user_id for u in mini_spec.users if u.tenant_id == "acme")
    assert len(await seeded.list_users()) == len(mini_spec.users)
    dora = await seeded.get_user("acme", "acme.dora")
    assert dora is not None and dora.active is False


async def test_seed_is_idempotent(seeded, mini_spec) -> None:
    before = (await seeded.list_tenants(), await seeded.list_users())
    assert await seeded.seed(mini_spec.tenants, mini_spec.users) == 1  # nothing changed → no bump
    assert await seeded.seed(mini_spec.tenants, mini_spec.users) == 1
    assert (await seeded.list_tenants(), await seeded.list_users()) == before


async def test_seed_with_a_change_bumps_once(seeded, mini_spec) -> None:
    users = [
        u.model_copy(update={"clearance": 3}) if u.user_id == "acme.alice" else u for u in mini_spec.users
    ]
    assert await seeded.seed(mini_spec.tenants, users) == 2
    assert (await seeded.get_user("acme", "acme.alice")).clearance == 3


async def test_seed_unknown_tenant_rolls_back(directory) -> None:
    t = Tenant(tenant_id="acme", name="Acme")
    bad = DirectoryUser(user_id="nope.x", tenant_id="nope", display_name="X")
    ok = DirectoryUser(user_id="acme.x", tenant_id="acme", display_name="X")
    with pytest.raises(NotFound):
        await directory.seed([t], [ok, bad])
    assert await directory.version() == 0
    assert await directory.list_tenants() == [] and await directory.list_users() == []  # one transaction


async def test_get_user_is_keyed_by_tenant(seeded) -> None:
    assert await seeded.get_user("acme", "acme.alice") is not None
    assert await seeded.get_user("globex", "acme.alice") is None  # stored tenant differs → None
    assert await seeded.get_user("acme", "globex.gail") is None
    assert await seeded.get_user("", "acme.alice") is None
    assert await seeded.find_user_tenants("acme.alice") == ["acme"]
    assert await seeded.find_user_tenants("nobody") == []


async def test_upsert_user_bumps_version(seeded) -> None:
    v0 = await seeded.version()
    u = await seeded.get_user("acme", "acme.alice")
    v1 = await seeded.upsert_user(u.model_copy(update={"groups": frozenset({"eng", "ops"}), "clearance": 2}))
    assert v1 == v0 + 1 == await seeded.version()
    got = await seeded.get_user("acme", "acme.alice")
    assert got.groups == frozenset({"eng", "ops"}) and got.clearance == 2
    new = DirectoryUser(user_id="acme.zed", tenant_id="acme", display_name="Zed", roles=frozenset({"x"}))
    assert await seeded.upsert_user(new) == v1 + 1
    assert await seeded.get_user("acme", "acme.zed") == new


async def test_upsert_user_unknown_tenant(seeded) -> None:
    v = await seeded.version()
    with pytest.raises(NotFound):
        await seeded.upsert_user(DirectoryUser(user_id="umbrella.x", tenant_id="umbrella", display_name="X"))
    assert await seeded.version() == v


async def test_set_active_bumps_version(seeded) -> None:
    v0 = await seeded.version()
    assert await seeded.set_active("acme", "acme.alice", False) == v0 + 1
    assert (await seeded.get_user("acme", "acme.alice")).active is False
    assert await seeded.set_active("acme", "acme.alice", True) == v0 + 2
    assert (await seeded.get_user("acme", "acme.alice")).active is True


async def test_set_active_unknown_or_other_tenant(seeded) -> None:
    v = await seeded.version()
    with pytest.raises(NotFound):
        await seeded.set_active("acme", "acme.nobody", False)
    with pytest.raises(NotFound):
        await seeded.set_active("globex", "acme.alice", False)  # other tenant's user
    assert await seeded.version() == v
    assert (await seeded.get_user("acme", "acme.alice")).active is True


async def test_upsert_tenant(directory) -> None:
    assert await directory.upsert_tenant(Tenant(tenant_id="acme", name="Acme")) == 1
    assert await directory.upsert_tenant(Tenant(tenant_id="acme", name="Acme 2", tenancy="siloed")) == 2
    t = await directory.get_tenant("acme")
    assert t.name == "Acme 2" and t.tenancy == "siloed"


async def test_persistence_across_instances(settings, mini_spec) -> None:
    d1 = SqliteDirectory(settings.registry.directory_path)
    await d1.seed(mini_spec.tenants, mini_spec.users)
    await d1.set_active("acme", "acme.alice", False)
    await d1.aclose()
    d2 = SqliteDirectory(settings.registry.directory_path)
    try:
        assert await d2.version() == 2
        assert (await d2.get_user("acme", "acme.alice")).active is False
        assert await d2.seed(mini_spec.tenants, mini_spec.users) == 3  # alice re-activated from the spec
    finally:
        await d2.aclose()


async def test_concurrent_writes_are_serialized(seeded) -> None:
    v0 = await seeded.version()
    users = [
        DirectoryUser(user_id=f"acme.c{i}", tenant_id="acme", display_name=f"C{i}", clearance=i % 4)
        for i in range(40)
    ]
    versions = await asyncio.gather(*(seeded.upsert_user(u) for u in users))
    assert sorted(versions) == list(range(v0 + 1, v0 + 41))  # every bump distinct, no lost update
    assert await seeded.version() == v0 + 40
    assert len(await seeded.list_users("acme")) == 5 + 40


async def test_runs_on_one_dedicated_thread(seeded) -> None:
    tid = seeded.worker_thread_id
    assert tid is not None and tid != threading.get_ident()
    await asyncio.gather(*(seeded.get_user("acme", "acme.alice") for _ in range(20)))
    assert seeded.worker_thread_id == tid


async def test_db_constraints(settings, seeded) -> None:
    conn = sqlite3.connect(settings.registry.directory_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO users VALUES ('acme', 'acme.q', 'Q', '', '[]', '[]', 9, 1)"
            )  # clearance out of range
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO users VALUES ('nope', 'nope.q', 'Q', '', '[]', '[]', 0, 1)")  # FK
    finally:
        conn.close()


async def test_closed_directory_refuses(settings) -> None:
    d = SqliteDirectory(settings.registry.directory_path)
    await d.init()
    assert await d.healthy()
    await d.aclose()
    await d.aclose()  # idempotent
    with pytest.raises(RuntimeError):
        await d.version()


async def test_in_memory_path() -> None:
    d = SqliteDirectory(":memory:")
    try:
        await d.upsert_tenant(Tenant(tenant_id="acme", name="Acme"))
        await d.upsert_user(DirectoryUser(user_id="acme.a", tenant_id="acme", display_name="A"))
        assert (await d.get_user("acme", "acme.a")).display_name == "A"
    finally:
        await d.aclose()
