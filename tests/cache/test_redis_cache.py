"""RedisAnswerCache against the real Redis (:6389) — TTL, raw JSON format, corrupt entries, outages."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable

import pytest
from redis.asyncio import Redis

from tests.cache.conftest import make_entry
from warden.cache.redis_cache import RedisAnswerCache
from warden.core.config import Settings
from warden.core.errors import CacheError

pytestmark = pytest.mark.integration


async def _raw(settings: Settings) -> Redis:
    return Redis.from_url(settings.redis_url)


async def test_set_with_ex_and_plain_json(
    redis_cache: RedisAnswerCache, settings: Settings, key_for: Callable[..., str]
) -> None:
    k = key_for()
    await redis_cache.put(k, make_entry(), 120)
    r = await _raw(settings)
    try:
        ttl = await r.ttl(k)
        assert 118 <= ttl <= 120
        value = json.loads(await r.get(k))
        assert value == json.loads(make_entry().model_dump_json())  # JSON of CachedAnswer, nothing else
    finally:
        await r.aclose()


async def test_real_expiry(redis_cache: RedisAnswerCache, key_for: Callable[..., str]) -> None:
    k = key_for()
    await redis_cache.put(k, make_entry(), 1)
    assert await redis_cache.get(k) is not None
    await asyncio.sleep(1.2)
    assert await redis_cache.get(k) is None


@pytest.mark.parametrize("payload", [b"not json", b"{}", b'{"tenant_id": "acme"}', b"\xff\xfe"])
async def test_corrupt_entry_is_cache_error(
    redis_cache: RedisAnswerCache, settings: Settings, key_for: Callable[..., str], payload: bytes
) -> None:
    k = key_for()
    r = await _raw(settings)
    try:
        await r.set(k, payload, ex=60)
    finally:
        await r.aclose()
    with pytest.raises(CacheError):
        await redis_cache.get(k)


async def test_poisoned_entry_for_other_tenant_never_served(
    redis_cache: RedisAnswerCache, settings: Settings, key_for: Callable[..., str]
) -> None:
    """An entry written straight into Redis under acme's key but carrying globex's tenant id → CacheError (miss)."""
    k = key_for(tenant="acme")
    r = await _raw(settings)
    try:
        await r.set(k, make_entry(tenant="globex").model_dump_json(), ex=60)
    finally:
        await r.aclose()
    with pytest.raises(CacheError):
        await redis_cache.get(k)


async def test_purge_namespace_only_touches_own_namespace(
    redis_cache: RedisAnswerCache, settings: Settings, key_for: Callable[..., str]
) -> None:
    for i in range(3):
        await redis_cache.put(key_for(q=f"q{i}"), make_entry(), 60)
    other = f"wd:other{settings.cache.namespace}:ans:x"
    r = await _raw(settings)
    try:
        await r.set(other, b"keep", ex=60)
        assert await redis_cache.purge_namespace() == 3
        assert await r.get(other) == b"keep"
    finally:
        await r.delete(other)
        await r.aclose()


async def test_redis_down_is_cache_error_and_fast(settings: Settings, key_for: Callable[..., str]) -> None:
    dead = settings.model_copy(update={"redis_url": "redis://127.0.0.1:1/0"})
    c = RedisAnswerCache(dead)
    try:
        t = time.perf_counter()
        with pytest.raises(CacheError) as ei:
            await c.get(key_for())
        with pytest.raises(CacheError):
            await c.put(key_for(), make_entry(), 60)
        assert not await c.healthy()
        assert time.perf_counter() - t < 3.0
        assert "127.0.0.1" not in str(ei.value) and key_for() not in str(ei.value)
    finally:
        await c.aclose()


async def test_unresponsive_redis_times_out(settings: Settings, key_for: Callable[..., str]) -> None:
    """A server that accepts TCP but never answers must not hang the request path."""

    async def silent(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await asyncio.sleep(10)
        writer.close()

    server = await asyncio.start_server(silent, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    c = RedisAnswerCache(
        settings.model_copy(update={"redis_url": f"redis://127.0.0.1:{port}/0"}), socket_timeout_s=0.2
    )
    try:
        t = time.perf_counter()
        with pytest.raises(CacheError):
            await c.get(key_for())
        assert time.perf_counter() - t < 2.5
    finally:
        await c.aclose()
        server.close()


async def test_injected_client_is_not_closed(settings: Settings, key_for: Callable[..., str]) -> None:
    client = Redis.from_url(settings.redis_url)
    c = RedisAnswerCache(settings, client=client)
    await c.put(key_for(), make_entry(), 30)
    await c.aclose()
    assert await client.ping()
    await client.delete(key_for())
    await client.aclose()
