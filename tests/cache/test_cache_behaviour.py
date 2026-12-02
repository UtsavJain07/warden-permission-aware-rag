"""Behaviour shared by MemoryAnswerCache and RedisAnswerCache (the redis param is an integration test)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from tests.cache.conftest import make_entry
from warden.core.errors import CacheError
from warden.core.protocols import AnswerCache


async def test_protocol(cache: Any) -> None:
    assert isinstance(cache, AnswerCache)
    assert await cache.healthy()


async def test_roundtrip_is_exact(cache: Any, key_for: Callable[..., str]) -> None:
    k, e = key_for(), make_entry()
    assert await cache.get(k) is None
    await cache.put(k, e, 60)
    got = await cache.get(k)
    assert got == e
    assert got.citations[0].score == 0.8123456789  # floats survive JSON exactly
    assert got is not e


async def test_overwrite(cache: Any, key_for: Callable[..., str]) -> None:
    k = key_for()
    await cache.put(k, make_entry(answer="first answer, long enough"), 60)
    await cache.put(k, make_entry(answer="second answer, long enough"), 60)
    assert (await cache.get(k)).answer == "second answer, long enough"


async def test_keys_are_isolated(cache: Any, key_for: Callable[..., str]) -> None:
    await cache.put(key_for(fp="a" * 64), make_entry(fp="a" * 64), 60)
    assert await cache.get(key_for(fp="b" * 64)) is None
    assert await cache.get(key_for(tenant="globex")) is None
    assert await cache.get(key_for(epoch=4)) is None
    assert await cache.get(key_for(q="other question")) is None


@pytest.mark.parametrize("ttl", [0, -1, 1.5, "60", True, None])
async def test_invalid_ttl(cache: Any, key_for: Callable[..., str], ttl: Any) -> None:
    with pytest.raises(CacheError):
        await cache.put(key_for(), make_entry(), ttl)


async def test_namespace_enforced(cache: Any) -> None:
    foreign = "wd:live:ans:acme:3:" + "f" * 32 + ":" + "0" * 32
    with pytest.raises(CacheError):
        await cache.put(foreign, make_entry(), 60)
    with pytest.raises(CacheError):
        await cache.get(foreign)
    for bad in ("", "x" * 600, None, 123):
        with pytest.raises(CacheError):
            await cache.get(bad)


async def test_entry_must_match_key_tenant_and_epoch(cache: Any, key_for: Callable[..., str]) -> None:
    with pytest.raises(CacheError):
        await cache.put(key_for(tenant="acme"), make_entry(tenant="globex"), 60)
    with pytest.raises(CacheError):
        await cache.put(key_for(epoch=3), make_entry(epoch=2), 60)
    assert await cache.get(key_for()) is None


async def test_non_entry_rejected(cache: Any, key_for: Callable[..., str]) -> None:
    with pytest.raises(CacheError):
        await cache.put(key_for(), {"answer": "x"}, 60)


async def test_error_messages_carry_no_key(cache: Any, key_for: Callable[..., str]) -> None:
    k = key_for()
    with pytest.raises(CacheError) as ei:
        await cache.put(k, make_entry(tenant="globex"), 60)
    assert k not in str(ei.value) and "globex" not in str(ei.value)
