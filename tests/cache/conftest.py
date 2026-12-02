"""Cache fixtures: one behavioural suite runs against the memory AND the Redis backend."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest

from warden.cache.memory import MemoryAnswerCache
from warden.cache.redis_cache import RedisAnswerCache
from warden.core.clock import FakeClock
from warden.core.config import Settings
from warden.core.models import CachedAnswer, Citation
from warden.core.textutil import answer_cache_key, normalize_query


def make_entry(tenant: str = "acme", epoch: int = 3, fp: str = "f" * 64, **kw: Any) -> CachedAnswer:
    base: dict[str, Any] = dict(
        tenant_id=tenant,
        visibility_fp=fp,
        acl_epoch=epoch,
        answer="Employees get 25 PTO days per year [1].",
        refused=False,
        citations=[
            Citation(
                n=1,
                doc_id="handbook",
                chunk_id="00000000-0000-0000-0000-000000000001",
                title="Employee Handbook",
                folder="handbook",
                classification=0,
                snippet="Employees get 25 PTO days…",
                score=0.8123456789,
            )
        ],
        context_doc_versions={"handbook": 2},
        model="gpt-oss-20b",
        created_at_us=1_700_000_000_000_000,
    )
    base.update(kw)
    return CachedAnswer(**base)


def make_key(
    namespace: str, tenant: str = "acme", epoch: int = 3, fp: str = "f" * 64, q: str = "PTO days?"
) -> str:
    return answer_cache_key(
        namespace=namespace,
        tenant_id=tenant,
        acl_epoch=epoch,
        visibility_fp=fp,
        policy_version="p1",
        prompt_version="g1",
        model="gpt-oss-20b",
        top_k=5,
        normalized_query=normalize_query(q),
    )


@pytest.fixture
def key_for(settings: Settings) -> Callable[..., str]:
    return lambda **kw: make_key(settings.cache.namespace, **kw)


@pytest.fixture
async def redis_cache(settings: Settings) -> AsyncIterator[RedisAnswerCache]:
    c = RedisAnswerCache(settings)
    yield c
    await c.purge_namespace()
    await c.aclose()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture(params=["memory", pytest.param("redis", marks=pytest.mark.integration)])
async def cache(request: pytest.FixtureRequest, settings: Settings, clock: FakeClock) -> AsyncIterator[Any]:
    if request.param == "memory":
        c: Any = MemoryAnswerCache(namespace=settings.cache.namespace, clock=clock)
        yield c
        await c.aclose()
    else:
        r = RedisAnswerCache(settings)
        yield r
        await r.purge_namespace()
        await r.aclose()
