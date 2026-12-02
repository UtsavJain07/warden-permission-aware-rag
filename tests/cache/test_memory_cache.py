"""MemoryAnswerCache specifics: TTL against an injected clock, LRU bound, copy semantics, traffic logs."""

from __future__ import annotations

from tests.cache.conftest import make_entry, make_key
from warden.cache.memory import MemoryAnswerCache
from warden.core.clock import FakeClock

NS = "unit"


async def test_ttl_expiry_with_fake_clock() -> None:
    clock = FakeClock()
    c = MemoryAnswerCache(namespace=NS, clock=clock)
    k = make_key(NS)
    await c.put(k, make_entry(), 10)
    clock.advance(9.99)
    assert await c.get(k) is not None
    assert 0 < c.ttl_remaining(k) <= 0.011
    clock.advance(0.01)
    assert await c.get(k) is None
    assert len(c) == 0


async def test_overwrite_resets_ttl() -> None:
    clock = FakeClock()
    c = MemoryAnswerCache(namespace=NS, clock=clock)
    k = make_key(NS)
    await c.put(k, make_entry(), 10)
    clock.advance(8)
    await c.put(k, make_entry(), 10)
    clock.advance(8)
    assert await c.get(k) is not None


async def test_lru_bound() -> None:
    c = MemoryAnswerCache(namespace=NS, clock=FakeClock(), max_entries=3)
    keys = [make_key(NS, q=f"q{i}") for i in range(4)]
    for k in keys[:3]:
        await c.put(k, make_entry(), 60)
    await c.get(keys[0])  # touch → most recently used
    await c.put(keys[3], make_entry(), 60)
    assert len(c) == 3
    assert await c.get(keys[1]) is None  # the least recently used one was evicted
    assert await c.get(keys[0]) is not None


async def test_copy_semantics_and_logs() -> None:
    c = MemoryAnswerCache(namespace=NS)
    k = make_key(NS)
    await c.put(k, make_entry(), 60)
    got = await c.get(k)
    got.citations.clear()
    got.context_doc_versions["evil"] = 1
    again = await c.get(k)
    assert again == make_entry()
    assert list(c.puts) == [k] and list(c.gets) == [k, k]


async def test_no_namespace_means_any_key() -> None:
    c = MemoryAnswerCache()
    await c.put("anything", make_entry(), 60)
    assert await c.get("anything") == make_entry()
    await c.delete("anything")
    assert await c.get("anything") is None
