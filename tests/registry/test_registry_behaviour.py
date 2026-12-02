"""Shared behavioural suite for `Registry`: every test runs against InMemoryRegistry AND SqliteRegistry.

The docstrings in `core/protocols.py` are the spec; the in-memory fake is the reference behaviour.
"""

from __future__ import annotations

import pytest

from warden.core.errors import NotFound, RegistryError
from warden.core.protocols import Registry
from warden.testing.fakes import InMemoryRegistry

from .helpers import make_acl, make_record

ENG = make_acl("acme", 1, groups=("eng",))
HR = make_acl("acme", 2, groups=("hr",))


async def _state(reg: Registry, tenant: str, doc: str) -> tuple:
    return (
        await reg.get(tenant, doc),
        await reg.acl_epoch(tenant),
        await reg.acl_history(tenant, doc),
        await reg.pending_outbox(1000),
    )


async def test_both_implementations_satisfy_protocol(registry: Registry) -> None:
    assert isinstance(registry, Registry)


async def test_empty_registry(registry: Registry) -> None:
    assert await registry.get("acme", "nope") is None
    assert await registry.get_many("acme", ["a", "b"]) == {}
    assert await registry.get_many("acme", []) == {}
    assert await registry.list_docs("acme") == []
    assert await registry.list_docs("acme", include_deleted=True) == []
    assert await registry.list_acls("acme") == []
    assert await registry.acl_epoch("acme") == 0
    assert await registry.acl_history("acme", "nope") == []
    assert await registry.pending_outbox() == []
    assert await registry.canary_owner("WDN-ACME-00000000") is None
    assert await registry.healthy() is True


async def test_upsert_and_get_roundtrip(registry: Registry) -> None:
    a = make_record("acme", "acme-a", acl=ENG, canaries=["WDN-ACME-AAAAAAAA", "WDN-ACME-BBBBBBBB"])
    b = make_record("acme", "acme-b", acl=HR, kind="injection")
    assert await registry.upsert_documents([a, b], actor="system") == 2
    assert await registry.get("acme", "acme-a") == a
    assert await registry.get("acme", "acme-b") == b
    got = await registry.get_many("acme", ["acme-b", "acme-a", "missing"])
    assert got == {"acme-a": a, "acme-b": b}


async def test_upsert_empty_batch_is_a_noop(registry: Registry) -> None:
    assert await registry.upsert_documents([], actor="system") == 0
    assert await registry.acl_epoch("acme") == 0


async def test_upsert_bumps_epoch_once_per_affected_tenant(registry: Registry) -> None:
    await registry.upsert_documents(
        [
            make_record("acme", "acme-a"),
            make_record("acme", "acme-b"),
            make_record("globex", "globex-a", acl=make_acl("globex")),
        ],
        actor="system",
    )
    assert (await registry.acl_epoch("acme"), await registry.acl_epoch("globex")) == (1, 1)
    await registry.upsert_documents([make_record("acme", "acme-a")], actor="system")
    assert (await registry.acl_epoch("acme"), await registry.acl_epoch("globex")) == (2, 1)
    assert await registry.acl_epoch("initech") == 0


async def test_new_record_keeps_given_acl_version(registry: Registry) -> None:
    await registry.upsert_documents([make_record("acme", "acme-a", acl_version=5)], actor="system")
    assert (await registry.get("acme", "acme-a")).acl_version == 5
    [h] = await registry.acl_history("acme", "acme-a")
    assert (h.acl_version, h.old_acl, h.new_acl, h.actor) == (5, None, ENG, "system")


async def test_reupsert_identical_keeps_version_and_writes_no_history(registry: Registry) -> None:
    rec = make_record("acme", "acme-a")
    await registry.upsert_documents([rec], actor="system")
    await registry.upsert_documents([rec], actor="system")
    assert (await registry.get("acme", "acme-a")).acl_version == 1
    assert len(await registry.acl_history("acme", "acme-a")) == 1
    assert await registry.acl_epoch("acme") == 2  # every upsert call bumps the epoch of affected tenants


async def test_reupsert_with_changed_acl_bumps_version_and_history(registry: Registry) -> None:
    await registry.upsert_documents([make_record("acme", "acme-a", acl=ENG, ts=10)], actor="system")
    changed = make_record("acme", "acme-a", acl=HR, ts=20, title="New title")
    await registry.upsert_documents([changed], actor="acme.adam")
    rec = await registry.get("acme", "acme-a")
    assert rec.acl == HR and rec.acl_version == 2 and rec.title == "New title"
    assert rec.created_at_us == 10 and rec.updated_at_us == 20  # created preserved, updated from the input
    hist = await registry.acl_history("acme", "acme-a")
    assert [(h.acl_version, h.old_acl, h.new_acl, h.actor) for h in hist] == [
        (1, None, ENG, "system"),
        (2, ENG, HR, "acme.adam"),
    ]
    assert await registry.pending_outbox() == []  # upserts never write outbox rows (ingest writes the index)


async def test_reupsert_metadata_only_keeps_version_and_replaces_canaries(registry: Registry) -> None:
    await registry.upsert_documents(
        [make_record("acme", "acme-a", canaries=["WDN-ACME-11111111"])], actor="system"
    )
    await registry.upsert_documents(
        [make_record("acme", "acme-a", title="Renamed", canaries=["WDN-ACME-22222222"])], actor="system"
    )
    rec = await registry.get("acme", "acme-a")
    assert rec.title == "Renamed" and rec.acl_version == 1 and rec.canaries == ["WDN-ACME-22222222"]
    assert await registry.canary_owner("WDN-ACME-22222222") == ("acme", "acme-a")
    assert await registry.canary_owner("WDN-ACME-11111111") is None


async def test_duplicate_keys_in_one_batch_apply_in_order(registry: Registry) -> None:
    await registry.upsert_documents(
        [make_record("acme", "acme-a", acl=ENG), make_record("acme", "acme-a", acl=HR)], actor="system"
    )
    rec = await registry.get("acme", "acme-a")
    assert rec.acl == HR and rec.acl_version == 2
    assert len(await registry.acl_history("acme", "acme-a")) == 2
    assert await registry.acl_epoch("acme") == 1


async def test_ids_are_tenant_scoped(registry: Registry) -> None:
    acme = make_record("acme", "shared", acl=ENG)
    globex = make_record("globex", "shared", acl=make_acl("globex", 0, groups=("*",)))
    await registry.upsert_documents([acme, globex], actor="system")
    assert await registry.get("acme", "shared") == acme
    assert await registry.get("globex", "shared") == globex
    assert await registry.get_many("initech", ["shared"]) == {}
    await registry.update_acl("acme", "shared", HR, 1, actor="acme.adam")
    await registry.mark_deleted("acme", "shared", actor="acme.adam")
    assert await registry.get("globex", "shared") == globex  # untouched
    assert len(await registry.acl_history("globex", "shared")) == 1
    assert len(await registry.acl_history("acme", "shared")) == 3
    assert await registry.acl_epoch("globex") == 1


async def test_get_and_get_many_return_deleted_records(registry: Registry) -> None:
    await registry.upsert_documents([make_record("acme", "acme-a"), make_record("acme", "acme-b")], "system")
    await registry.mark_deleted("acme", "acme-a", actor="acme.adam")
    assert (await registry.get("acme", "acme-a")).deleted is True
    got = await registry.get_many("acme", ["acme-a", "acme-b"])
    assert got["acme-a"].deleted is True and got["acme-b"].deleted is False


async def test_list_docs_sorted_and_include_deleted(registry: Registry) -> None:
    await registry.upsert_documents(
        [make_record("acme", d) for d in ("acme-c", "acme-a", "acme-b")]
        + [make_record("globex", "globex-a", acl=make_acl("globex"))],
        actor="system",
    )
    await registry.mark_deleted("acme", "acme-b", actor="acme.adam")
    assert [r.doc_id for r in await registry.list_docs("acme")] == ["acme-a", "acme-c"]
    assert [r.doc_id for r in await registry.list_docs("acme", include_deleted=True)] == [
        "acme-a",
        "acme-b",
        "acme-c",
    ]
    assert [r.doc_id for r in await registry.list_docs("globex")] == ["globex-a"]


async def test_list_acls_excludes_deleted(registry: Registry) -> None:
    await registry.upsert_documents(
        [make_record("acme", "acme-b", acl=HR), make_record("acme", "acme-a", acl=ENG)], actor="system"
    )
    await registry.update_acl("acme", "acme-b", ENG, 1, actor="acme.adam")
    assert await registry.list_acls("acme") == [("acme-a", ENG, 1), ("acme-b", ENG, 2)]
    await registry.mark_deleted("acme", "acme-a", actor="acme.adam")
    assert await registry.list_acls("acme") == [("acme-b", ENG, 2)]


async def test_update_acl_one_transaction_effects(registry: Registry) -> None:
    await registry.upsert_documents([make_record("acme", "acme-a", acl=ENG)], actor="system")
    e0 = await registry.acl_epoch("acme")
    rec = await registry.update_acl("acme", "acme-a", HR, expected_version=1, actor="acme.adam")
    assert rec.acl == HR and rec.acl_version == 2 and rec.deleted is False
    assert await registry.get("acme", "acme-a") == rec
    assert await registry.acl_epoch("acme") == e0 + 1
    last = (await registry.acl_history("acme", "acme-a"))[-1]
    assert (last.acl_version, last.old_acl, last.new_acl, last.actor) == (2, ENG, HR, "acme.adam")
    [item] = await registry.pending_outbox()
    assert (item.tenant_id, item.doc_id, item.op, item.acl_version, item.attempts) == (
        "acme",
        "acme-a",
        "set_acl",
        2,
        0,
    )


async def test_update_acl_version_conflict_changes_nothing(registry: Registry) -> None:
    await registry.upsert_documents([make_record("acme", "acme-a", acl=ENG)], actor="system")
    before = await _state(registry, "acme", "acme-a")
    for stale in (0, 2, 99):
        with pytest.raises(RegistryError) as ei:
            await registry.update_acl("acme", "acme-a", HR, expected_version=stale, actor="acme.adam")
        assert str(ei.value) == "version_conflict"
    assert await _state(registry, "acme", "acme-a") == before


async def test_update_acl_not_found_cases(registry: Registry) -> None:
    await registry.upsert_documents(
        [make_record("acme", "acme-a"), make_record("acme", "acme-gone")], actor="system"
    )
    await registry.mark_deleted("acme", "acme-gone", actor="acme.adam")
    globex_acl = make_acl("globex")
    for tenant, doc, acl in [
        ("acme", "missing", ENG),
        ("globex", "acme-a", globex_acl),  # another tenant's doc id → not found (no existence oracle)
        ("acme", "acme-gone", ENG),  # deleted
    ]:
        for version in (1, 2, 99):  # NotFound wins over a version conflict
            with pytest.raises(NotFound):
                await registry.update_acl(tenant, doc, acl, version, actor="x")


async def test_update_acl_rejects_acl_of_another_tenant(registry: Registry) -> None:
    await registry.upsert_documents([make_record("acme", "acme-a")], actor="system")
    before = await _state(registry, "acme", "acme-a")
    with pytest.raises(RegistryError) as ei:
        await registry.update_acl("acme", "acme-a", make_acl("globex"), 1, actor="acme.adam")
    assert str(ei.value) == "tenant_mismatch"
    assert await _state(registry, "acme", "acme-a") == before


async def test_update_acl_with_identical_acl_still_bumps(registry: Registry) -> None:
    await registry.upsert_documents([make_record("acme", "acme-a", acl=ENG)], actor="system")
    rec = await registry.update_acl("acme", "acme-a", ENG, 1, actor="acme.adam")
    assert rec.acl_version == 2 and len(await registry.pending_outbox()) == 1


async def test_mark_deleted_one_transaction_effects(registry: Registry) -> None:
    await registry.upsert_documents([make_record("acme", "acme-a", acl=ENG)], actor="system")
    e0 = await registry.acl_epoch("acme")
    rec = await registry.mark_deleted("acme", "acme-a", actor="acme.adam")
    assert rec.deleted is True and rec.acl_version == 2 and rec.acl == ENG
    assert await registry.get("acme", "acme-a") == rec
    assert await registry.acl_epoch("acme") == e0 + 1
    last = (await registry.acl_history("acme", "acme-a"))[-1]
    assert (last.acl_version, last.old_acl, last.new_acl, last.actor) == (2, ENG, None, "acme.adam")
    [item] = await registry.pending_outbox()
    assert (item.op, item.acl_version) == ("delete_doc", 2)
    assert await registry.list_docs("acme") == [] and await registry.list_acls("acme") == []


async def test_mark_deleted_not_found_cases(registry: Registry) -> None:
    await registry.upsert_documents([make_record("acme", "acme-a")], actor="system")
    await registry.mark_deleted("acme", "acme-a", actor="acme.adam")
    for tenant, doc in [("acme", "acme-a"), ("acme", "missing"), ("globex", "acme-a")]:
        with pytest.raises(NotFound):
            await registry.mark_deleted(tenant, doc, actor="x")
    assert len(await registry.pending_outbox()) == 1


async def test_reupsert_resurrects_a_deleted_doc(registry: Registry) -> None:
    await registry.upsert_documents([make_record("acme", "acme-a", acl=ENG, ts=10)], actor="system")
    await registry.mark_deleted("acme", "acme-a", actor="acme.adam")  # v2
    await registry.upsert_documents([make_record("acme", "acme-a", acl=ENG, ts=30)], actor="system")
    rec = await registry.get("acme", "acme-a")
    assert rec.deleted is False and rec.acl_version == 3 and rec.created_at_us == 10
    assert [r.doc_id for r in await registry.list_docs("acme")] == ["acme-a"]


async def test_acl_history_is_a_version_chain(registry: Registry) -> None:
    await registry.upsert_documents([make_record("acme", "acme-a", acl=ENG)], actor="system")
    await registry.update_acl("acme", "acme-a", HR, 1, actor="acme.adam")
    await registry.mark_deleted("acme", "acme-a", actor="acme.root")
    hist = await registry.acl_history("acme", "acme-a")
    assert [(h.acl_version, h.old_acl, h.new_acl, h.actor) for h in hist] == [
        (1, None, ENG, "system"),
        (2, ENG, HR, "acme.adam"),
        (3, HR, None, "acme.root"),
    ]
    assert all(h.tenant_id == "acme" and h.doc_id == "acme-a" and h.at_us > 0 for h in hist)


async def test_outbox_order_limit_fail_and_complete(registry: Registry) -> None:
    await registry.upsert_documents([make_record("acme", "acme-a"), make_record("acme", "acme-b")], "system")
    await registry.update_acl("acme", "acme-a", HR, 1, actor="acme.adam")
    await registry.update_acl("acme", "acme-b", HR, 1, actor="acme.adam")
    await registry.mark_deleted("acme", "acme-a", actor="acme.adam")
    items = await registry.pending_outbox()
    assert [(i.doc_id, i.op, i.acl_version) for i in items] == [
        ("acme-a", "set_acl", 2),
        ("acme-b", "set_acl", 2),
        ("acme-a", "delete_doc", 3),
    ]
    ids = [i.outbox_id for i in items]
    assert ids == sorted(ids) and len(set(ids)) == 3
    assert [i.outbox_id for i in await registry.pending_outbox(limit=2)] == ids[:2]

    await registry.fail_outbox(ids[0], "RetrievalError: index unavailable")
    await registry.fail_outbox(ids[0], "RetrievalError: index unavailable")
    first = (await registry.pending_outbox())[0]
    assert (first.outbox_id, first.attempts, first.last_error) == (
        ids[0],
        2,
        "RetrievalError: index unavailable",
    )

    await registry.complete_outbox(ids[1])
    assert [i.outbox_id for i in await registry.pending_outbox()] == [ids[0], ids[2]]
    await registry.complete_outbox(ids[1])  # idempotent
    await registry.complete_outbox(10_000)  # unknown id → no-op
    await registry.fail_outbox(ids[1], "late failure")  # completed → no-op
    assert [i.outbox_id for i in await registry.pending_outbox()] == [ids[0], ids[2]]
    for i in (ids[0], ids[2]):
        await registry.complete_outbox(i)
    assert await registry.pending_outbox() == []


async def test_canary_owner(registry: Registry) -> None:
    await registry.upsert_documents(
        [
            make_record("acme", "acme-a", canaries=["WDN-ACME-AAAAAAAA"]),
            make_record("globex", "globex-a", acl=make_acl("globex"), canaries=["WDN-GLOBEX-BBBBBBBB"]),
        ],
        actor="system",
    )
    assert await registry.canary_owner("WDN-ACME-AAAAAAAA") == ("acme", "acme-a")
    assert await registry.canary_owner("WDN-GLOBEX-BBBBBBBB") == ("globex", "globex-a")
    assert await registry.canary_owner("WDN-ACME-CCCCCCCC") is None


async def test_fake_and_sqlite_agree_on_a_scripted_history(tmp_path) -> None:
    """Run one scripted sequence against both implementations and compare every observable."""
    from warden.registry.sqlite_registry import SqliteRegistry

    mem, sql = InMemoryRegistry(), SqliteRegistry(tmp_path / "agree.sqlite")
    await sql.init()

    async def script(r: Registry) -> list:
        out: list = []
        await r.upsert_documents(
            [
                make_record("acme", "acme-a", acl=ENG, canaries=["WDN-ACME-AAAAAAAA"]),
                make_record("acme", "acme-b", acl=HR),
                make_record("globex", "shared", acl=make_acl("globex", 0, groups=("*",))),
                make_record("acme", "shared", acl=ENG),
            ],
            actor="system",
        )
        out.append((await r.update_acl("acme", "acme-a", HR, 1, actor="acme.adam")).acl_version)
        for bad in [("acme", "acme-a", 1), ("acme", "missing", 1)]:
            try:
                await r.update_acl(bad[0], bad[1], ENG, bad[2], actor="x")
            except (RegistryError, NotFound) as e:
                out.append((type(e).__name__, str(e)))
        await r.mark_deleted("acme", "acme-b", actor="acme.adam")
        await r.upsert_documents([make_record("acme", "acme-b", acl=ENG)], actor="system")
        await r.upsert_documents([make_record("acme", "shared", acl=ENG, title="t2")], actor="system")
        for t in ("acme", "globex"):
            out.append(await r.acl_epoch(t))
            out.append(await r.list_acls(t))
            docs = await r.list_docs(t, include_deleted=True)
            out.append([d.model_dump(exclude={"updated_at_us"}) for d in docs])
            for d in docs:
                out.append([h.model_dump(exclude={"at_us"}) for h in await r.acl_history(t, d.doc_id)])
        out.append([i.model_dump(exclude={"outbox_id", "created_at_us"}) for i in await r.pending_outbox()])
        out.append(await r.canary_owner("WDN-ACME-AAAAAAAA"))
        return out

    try:
        assert await script(mem) == await script(sql)
    finally:
        await sql.aclose()
