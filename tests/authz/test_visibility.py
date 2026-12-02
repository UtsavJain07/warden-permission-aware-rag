"""DefaultVisibilityResolver: readable set, HMAC fingerprint, memo keyed (tenant, epoch, dir_version, attrs)."""

from __future__ import annotations

import pytest

from warden.authz import DefaultVisibilityResolver, SqliteDirectory, visibility_fingerprint
from warden.core import policy
from warden.core.errors import ConfigError, RegistryError
from warden.core.hashing import canonical_json
from warden.core.models import Acl, DirectoryUser
from warden.core.protocols import VisibilityResolver
from warden.core.textutil import hmac_hex
from warden.testing.fakes import (
    FAKE_FP_KEY,
    FakeVisibilityResolver,
    InMemoryRegistry,
    principal_from_user,
)

KEY = FAKE_FP_KEY


class CountingRegistry:
    """Wraps InMemoryRegistry, counting list_acls calls; optional epoch bump DURING list_acls (race)."""

    def __init__(self, inner: InMemoryRegistry) -> None:
        self.inner = inner
        self.list_calls = 0
        self.bump_during_list = 0

    async def acl_epoch(self, tenant_id: str) -> int:
        return await self.inner.acl_epoch(tenant_id)

    async def list_acls(self, tenant_id: str):
        self.list_calls += 1
        out = await self.inner.list_acls(tenant_id)
        if self.bump_during_list:
            self.bump_during_list -= 1
            self.inner.epochs[tenant_id] = self.inner.epochs.get(tenant_id, 0) + 1
        return out


@pytest.fixture
def reg(world) -> CountingRegistry:
    return CountingRegistry(world.registry)


@pytest.fixture
def resolver(world, reg) -> DefaultVisibilityResolver:
    return DefaultVisibilityResolver(reg, world.directory, KEY)


def _peer(world, user_id: str, new_id: str):
    u = next(u for u in world.spec.users if u.user_id == user_id)
    return principal_from_user(u.model_copy(update={"user_id": new_id}))


def test_protocol(resolver) -> None:
    assert isinstance(resolver, VisibilityResolver)


async def test_matches_reference_resolver_for_every_user(world, resolver) -> None:
    ref = FakeVisibilityResolver(world.registry, world.directory, KEY)
    for u in world.spec.users:
        p = world.principal(u.user_id)
        got, want = await resolver.resolve(p), await ref.resolve(p)
        assert got == want, u.user_id


async def test_readable_equals_policy_and_oracle(world, resolver) -> None:
    for u in world.spec.users:
        v = await resolver.resolve(world.principal(u.user_id))
        oracle = {d.doc_id for d in world.spec.documents if u.user_id in d.expected_readers}
        assert set(v.readable) == oracle, u.user_id
        assert all(ver == 1 for ver in v.readable.values())
        assert (v.tenant_id, v.user_id) == (u.tenant_id, u.user_id)


async def test_fingerprint_construction(world, resolver) -> None:
    v = await resolver.resolve(world.principal("acme.alice"))
    assert v.fingerprint == hmac_hex(KEY, "acme", canonical_json(sorted(v.readable.items())))
    assert v.fingerprint == visibility_fingerprint(KEY, "acme", v.readable)
    assert len(v.fingerprint) == 64
    other = DefaultVisibilityResolver(world.registry, world.directory, KEY.replace("0", "1"))
    assert (await other.resolve(world.principal("acme.alice"))).fingerprint != v.fingerprint


async def test_deny_listed_peer_gets_a_different_fingerprint(world, resolver) -> None:
    alice = world.principal("acme.alice")  # eng, explicitly denied acme-wiki-contractor-notes
    eve = _peer(world, "acme.alice", "acme.eve")  # identical attributes, NOT deny-listed
    va, ve = await resolver.resolve(alice), await resolver.resolve(eve)
    assert "acme-wiki-contractor-notes" not in va.readable
    assert "acme-wiki-contractor-notes" in ve.readable
    assert va.fingerprint != ve.fingerprint


async def test_same_visibility_shares_fingerprint(world, resolver) -> None:
    hana = world.principal("acme.hana")
    twin = _peer(world, "acme.hana", "acme.hana2")  # same attrs; no doc names either user explicitly
    vh, vt = await resolver.resolve(hana), await resolver.resolve(twin)
    assert vh.readable == vt.readable and vh.fingerprint == vt.fingerprint
    assert vh.user_id != vt.user_id  # ...but each snapshot is still the caller's own


async def test_fingerprint_is_tenant_scoped(world) -> None:
    # Two tenants with no readable docs at all must still have different fingerprints.
    empty = InMemoryRegistry()
    r = DefaultVisibilityResolver(empty, world.directory, KEY)
    a = await r.resolve(world.principal("acme.alice"))
    g = await r.resolve(world.principal("globex.gail"))
    assert a.readable == g.readable == {} and a.fingerprint != g.fingerprint


async def test_inactive_and_cross_tenant(world, resolver) -> None:
    dora = await resolver.resolve(world.principal("acme.dora"))
    assert dora.readable == {}
    for u in world.spec.users:
        v = await resolver.resolve(world.principal(u.user_id))
        assert all(d.startswith(u.tenant_id + "-") for d in v.readable)


async def test_memo_hit(world, resolver, reg) -> None:
    p = world.principal("acme.alice")
    v1 = await resolver.resolve(p)
    v2 = await resolver.resolve(p)
    assert v1 == v2 and reg.list_calls == 1 and resolver.hits == 1 and resolver.misses == 1


async def test_memo_returns_copies(world, resolver) -> None:
    p = world.principal("acme.alice")
    v1 = await resolver.resolve(p)
    v1.readable["acme-hr-salary-bands"] = 1  # a buggy caller mutating its snapshot...
    v2 = await resolver.resolve(p)
    assert "acme-hr-salary-bands" not in v2.readable  # ...cannot poison the memo


async def test_memo_invalidates_on_epoch(world, resolver, reg) -> None:
    p = world.principal("acme.alice")
    v1 = await resolver.resolve(p)
    rec = await world.registry.get("acme", "acme-eng-runbook")
    new = rec.acl.model_copy(update={"allow_groups": frozenset({"hr"})})
    await world.registry.update_acl("acme", "acme-eng-runbook", new, rec.acl_version, actor="acme.adam")
    v2 = await resolver.resolve(p)
    assert reg.list_calls == 2 and v2.epoch == v1.epoch + 1
    assert "acme-eng-runbook" in v1.readable and "acme-eng-runbook" not in v2.readable
    assert v1.fingerprint != v2.fingerprint


async def test_acl_version_change_changes_fingerprint(world, resolver) -> None:
    p = world.principal("acme.alice")
    v1 = await resolver.resolve(p)
    rec = await world.registry.get("acme", "acme-eng-runbook")
    # still readable by alice (adds ops), but the ACL version moves → fingerprint must move too
    new = rec.acl.model_copy(update={"allow_groups": frozenset({"eng", "ops"})})
    await world.registry.update_acl("acme", "acme-eng-runbook", new, rec.acl_version, actor="acme.adam")
    v2 = await resolver.resolve(p)
    assert set(v1.readable) == set(v2.readable)
    assert v2.readable["acme-eng-runbook"] == v1.readable["acme-eng-runbook"] + 1
    assert v1.fingerprint != v2.fingerprint


async def test_memo_invalidates_on_directory_version(world, resolver, reg) -> None:
    p = world.principal("acme.alice")
    v1 = await resolver.resolve(p)
    u = next(u for u in world.spec.users if u.user_id == "acme.carl")
    await world.directory.upsert_user(u.model_copy(update={"title": "x"}))  # unrelated user → version bump
    v2 = await resolver.resolve(p)
    assert reg.list_calls == 2 and v2.directory_version == v1.directory_version + 1
    assert v1.fingerprint == v2.fingerprint  # same readable set → same fingerprint


async def test_memo_keyed_by_principal_attributes(world, resolver, reg) -> None:
    alice = world.principal("acme.alice")
    await resolver.resolve(alice)
    promoted = alice.model_copy(update={"clearance": 2, "groups": frozenset({"eng", "hr"})})
    v = await resolver.resolve(promoted)
    assert reg.list_calls == 2 and "acme-hr-salary-bands" in v.readable
    eve = _peer(world, "acme.alice", "acme.eve")
    await resolver.resolve(eve)  # identical attributes except user id → separate entry
    assert reg.list_calls == 3


async def test_memo_is_bounded_lru(world, reg) -> None:
    r = DefaultVisibilityResolver(reg, world.directory, KEY, memo_size=3)
    ps = [_peer(world, "acme.alice", f"acme.p{i}") for i in range(4)]
    for p in ps[:3]:
        await r.resolve(p)
    await r.resolve(ps[0])  # refresh p0 → p1 is now least recently used
    await r.resolve(ps[3])  # evicts p1
    assert r.memo_len == 3 and reg.list_calls == 4
    await r.resolve(ps[0])
    await r.resolve(ps[2])
    assert reg.list_calls == 4
    await r.resolve(ps[1])
    assert reg.list_calls == 5


def test_memo_size_capped(world, reg) -> None:
    r = DefaultVisibilityResolver(reg, world.directory, KEY, memo_size=10**6)
    assert r._memo_size == 4096


async def test_memo_disabled(world, reg) -> None:
    r = DefaultVisibilityResolver(reg, world.directory, KEY, memo_size=0)
    p = world.principal("acme.alice")
    await r.resolve(p)
    await r.resolve(p)
    assert reg.list_calls == 2 and r.memo_len == 0


async def test_epoch_race_is_not_memoized(world, resolver, reg) -> None:
    p = world.principal("acme.alice")
    reg.bump_during_list = 1  # epoch moves while we list → first result discarded, retried once
    v = await resolver.resolve(p)
    assert reg.list_calls == 2 and v.epoch == await world.registry.acl_epoch("acme")
    await resolver.resolve(p)
    assert reg.list_calls == 2  # the stable retry was memoized


async def test_epoch_never_stable_returns_unmemoized_snapshot(world, resolver, reg) -> None:
    reg.bump_during_list = 100
    v = await resolver.resolve(world.principal("acme.alice"))
    assert resolver.memo_len == 0 and set(v.readable) == {"acme-handbook", "acme-eng-runbook"}


async def test_registry_errors_propagate_and_are_not_memoized(world, resolver, reg) -> None:
    world.registry.fail_next = "boom"
    with pytest.raises(RegistryError):
        await resolver.resolve(world.principal("acme.alice"))
    assert resolver.memo_len == 0
    assert (await resolver.resolve(world.principal("acme.alice"))).readable


async def test_deleted_docs_drop_out(world, resolver) -> None:
    p = world.principal("acme.alice")
    assert "acme-handbook" in (await resolver.resolve(p)).readable
    await world.registry.mark_deleted("acme", "acme-handbook", actor="acme.adam")
    assert "acme-handbook" not in (await resolver.resolve(p)).readable


async def test_buggy_registry_cross_tenant_rows_ignored(world) -> None:
    class LeakyRegistry:
        async def acl_epoch(self, tenant_id: str) -> int:
            return 1

        async def list_acls(self, tenant_id: str):
            return [("globex-x", Acl(tenant_id="globex", classification=0, allow_groups=frozenset({"*"})), 1)]

    r = DefaultVisibilityResolver(LeakyRegistry(), world.directory, KEY)
    assert (await r.resolve(world.principal("acme.alice"))).readable == {}


async def test_works_with_sqlite_directory(world, settings) -> None:
    d = SqliteDirectory(settings.registry.directory_path)
    try:
        await d.seed(world.spec.tenants, world.spec.users)
        r = DefaultVisibilityResolver(world.registry, d, KEY)
        v1 = await r.resolve(world.principal("acme.hana"))
        assert v1.directory_version == 1
        await d.upsert_user(DirectoryUser(user_id="acme.new", tenant_id="acme", display_name="N"))
        v2 = await r.resolve(world.principal("acme.hana"))
        assert v2.directory_version == 2 and v2.fingerprint == v1.fingerprint
    finally:
        await d.aclose()


def test_short_fp_key_is_config_error(world) -> None:
    with pytest.raises(ConfigError):
        DefaultVisibilityResolver(world.registry, world.directory, "short")
    with pytest.raises(ConfigError):
        DefaultVisibilityResolver(world.registry, world.directory, None)  # type: ignore[arg-type]


def test_repr_hides_key(world) -> None:
    r = DefaultVisibilityResolver(world.registry, world.directory, KEY)
    assert KEY not in repr(r)


async def test_policy_agreement_after_random_acl_edits(world, resolver) -> None:
    """After several ACL edits, every user's snapshot still equals a direct policy evaluation."""
    edits = {
        "acme-handbook": {"deny_users": frozenset({"acme.carl"})},
        "acme-hr-salary-bands": {"allow_users": frozenset({"acme.alice"}), "classification": 1},
        "acme-eng-runbook": {"allow_roles": frozenset({"contractor"}), "classification": 0},
    }
    for doc_id, upd in edits.items():
        rec = await world.registry.get("acme", doc_id)
        await world.registry.update_acl(
            "acme", doc_id, rec.acl.model_copy(update=upd), rec.acl_version, actor="acme.adam"
        )
    for u in world.spec.users:
        p = world.principal(u.user_id)
        want = {
            d: ver for d, acl, ver in await world.registry.list_acls(u.tenant_id) if policy.can_read(p, acl)
        }
        assert (await resolver.resolve(p)).readable == want, u.user_id
