from __future__ import annotations

import asyncio
import math
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from warden.core.clock import FakeClock
from warden.core.config import LimitCfg, Settings
from warden.core.errors import QuotaExhausted, RateLimited, RequestTooLarge
from warden.core.models import RateLimitSnapshot, Usage
from warden.llm.ratelimit import (
    DailyCounter,
    LimiterRegistry,
    MemoryDailyCounter,
    ModelLimiter,
    RedisDailyCounter,
    TokenBucket,
    day_key,
    next_reset,
)

GROQ = LimitCfg(rpm=30, tpm=8000, rpd=1000, tpd=200000)


def _lim(cfg: LimitCfg = GROQ, clock: FakeClock | None = None) -> tuple[ModelLimiter, FakeClock]:
    clock = clock or FakeClock()
    return ModelLimiter("gpt-oss-20b", cfg, clock, MemoryDailyCounter(clock)), clock


# --------------------------------------------------------------------------- bucket
def test_token_bucket_refill_take_give_sync() -> None:
    clock = FakeClock()
    b = TokenBucket(100, 10, clock)
    assert b.level == 100 and b.time_until(50) == 0
    b.take(100)
    assert b.level == 0 and b.time_until(80) == pytest.approx(8.0)
    clock.advance(5)
    assert b.level == pytest.approx(50)
    b.take(80)  # may go negative
    assert b.level == pytest.approx(-30) and b.time_until(10) == pytest.approx(4.0)
    clock.advance(60)
    assert b.level == 100  # capped at capacity
    b.give(50)
    assert b.level == 100
    b.sync_down(40)
    assert b.level == 40
    b.sync_down(90)  # never raises the level
    assert b.level == 40
    assert b.time_until(101) == math.inf


def test_token_bucket_rejects_bad_config() -> None:
    with pytest.raises(ValueError):
        TokenBucket(0, 1, FakeClock())


# --------------------------------------------------------------------------- day keys
def test_day_key_and_next_reset_utc_and_pacific() -> None:
    w = datetime(2026, 1, 1, 5, 0, tzinfo=UTC)
    assert day_key(w, "utc_midnight") == "20260101"
    assert day_key(w, "pacific_midnight") == "20251231"  # 21:00 PST the day before
    assert next_reset(w, "utc_midnight") == datetime(2026, 1, 2, tzinfo=UTC)
    assert next_reset(w, "pacific_midnight") == datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    summer = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)  # PDT = UTC-7
    assert next_reset(summer, "pacific_midnight") == datetime(2026, 7, 2, 7, 0, tzinfo=UTC)


# --------------------------------------------------------------------------- limiter
async def test_acquire_immediate_then_waits_for_refill() -> None:
    lim, clock = _lim()
    r1 = await lim.acquire(5000, max_wait_s=30)
    assert r1.wait_s == 0 and clock.now() == 0
    r2 = await lim.acquire(5000, max_wait_s=30)  # 3000 left; needs 2000 more at 8000/60 per s = 15 s
    assert r2.wait_s == pytest.approx(15.0) and clock.now() == pytest.approx(15.0)
    assert lim.tpm is not None and lim.tpm.level == pytest.approx(0.0, abs=1e-6)


async def test_rate_limited_when_wait_exceeds_max() -> None:
    lim, clock = _lim()
    await lim.acquire(8000, max_wait_s=1)
    with pytest.raises(RateLimited) as ei:
        await lim.acquire(4000, max_wait_s=10)  # needs 30 s
    e = ei.value
    assert e.scope == "tpm" and e.status_code is None and e.retry_after_s == pytest.approx(30.0)
    assert clock.now() == 0  # decided up front, no sleeping
    assert lim.tpm.level == pytest.approx(0.0)  # nothing was taken


async def test_rpm_scope() -> None:
    lim, _ = _lim(LimitCfg(rpm=2, tpm=100000))
    await lim.acquire(1)
    await lim.acquire(1)
    with pytest.raises(RateLimited) as ei:
        await lim.acquire(1, max_wait_s=5)  # 1 request per 30 s
    assert ei.value.scope == "rpm"


async def test_request_too_large() -> None:
    lim, _ = _lim()
    with pytest.raises(RequestTooLarge):
        await lim.acquire(8001)


async def test_fifo_no_barging() -> None:
    """A small request arriving after a big waiting one must not overtake it."""
    lim, clock = _lim()
    await lim.acquire(7000)
    order: list[str] = []

    async def go(name: str, n: int) -> None:
        await lim.acquire(n, max_wait_s=120)
        order.append(name)

    await asyncio.gather(go("big", 6000), go("small", 100), go("tiny", 10))
    assert order == ["big", "small", "tiny"]
    # big: (6000-1000)/133.33 = 37.5 s; small after it: +0.75 s; tiny: +0.075 s
    assert clock.now() == pytest.approx(37.5 + 0.75 + 0.075, rel=1e-3)


async def test_simulated_minutes_throughput() -> None:
    """20 sequential 2000-token requests at 8000 TPM: first 4 free, then one per 15 s."""
    lim, clock = _lim(LimitCfg(tpm=8000))
    for _ in range(20):
        r = await lim.acquire(2000, max_wait_s=60)
        await lim.commit(r, Usage(prompt_tokens=1500, completion_tokens=500))
    assert clock.now() == pytest.approx(16 * 15.0)


async def test_commit_reconciles_reserved_vs_actual_and_counts_daily() -> None:
    lim, _ = _lim()
    r = await lim.acquire(2000)
    assert lim.tpm.level == pytest.approx(6000)
    await lim.commit(r, Usage(prompt_tokens=300, completion_tokens=200))
    assert lim.tpm.level == pytest.approx(7500)  # 1500 unused tokens refunded
    assert await lim.daily.get("gpt-oss-20b", lim.day()) == (1, 500)
    await lim.commit(r, Usage(prompt_tokens=1))  # idempotent
    assert await lim.daily.get("gpt-oss-20b", lim.day()) == (1, 500)
    r2 = await lim.acquire(100)
    await lim.commit(r2, Usage(prompt_tokens=300))  # used more than reserved → take the difference
    assert lim.tpm.level == pytest.approx(7200)
    r3 = await lim.acquire(500)
    await lim.commit(r3, None)  # unknown usage → keep the reservation, count reserved tokens
    assert lim.tpm.level == pytest.approx(6700)
    assert await lim.daily.get("gpt-oss-20b", lim.day()) == (3, 1300)


async def test_release_gives_everything_back() -> None:
    lim, _ = _lim()
    r = await lim.acquire(3000)
    lim.release(r)
    assert lim.tpm.level == pytest.approx(8000) and lim.rpm.level == pytest.approx(30)
    assert await lim.daily.get("gpt-oss-20b", lim.day()) == (0, 0)


async def test_daily_rpd_exhaustion_and_reset_at_midnight() -> None:
    clock = FakeClock(wall_start=datetime(2026, 1, 1, 23, 0, tzinfo=UTC))
    lim, _ = _lim(LimitCfg(rpd=2), clock)
    for _ in range(2):
        await lim.commit(await lim.acquire(10), Usage(prompt_tokens=10))
    assert lim.is_exhausted()
    with pytest.raises(QuotaExhausted) as ei:
        await lim.acquire(10)
    assert ei.value.scope == "rpd" and ei.value.resets_at == datetime(2026, 1, 2, tzinfo=UTC)
    assert lim.headroom_ratio() == 0.0
    assert lim.estimate_wait_s(10) == pytest.approx(3600)
    clock.advance(3601)
    assert not lim.is_exhausted()
    await lim.acquire(10)  # new day


async def test_daily_tpd_exhaustion() -> None:
    lim, _ = _lim(LimitCfg(tpd=1000))
    await lim.commit(await lim.acquire(900), Usage(prompt_tokens=900))
    with pytest.raises(QuotaExhausted) as ei:
        await lim.acquire(200)
    assert ei.value.scope == "tpd"
    await lim.acquire(100)  # still fits


async def test_pending_reservations_count_against_daily() -> None:
    lim, _ = _lim(LimitCfg(rpd=2))
    await lim.acquire(1)
    await lim.acquire(1)
    with pytest.raises(QuotaExhausted):
        await lim.acquire(1)


async def test_mark_exhausted() -> None:
    lim, clock = _lim()
    until = clock.wall() + timedelta(minutes=10)
    lim.mark_exhausted("tpd", until)
    with pytest.raises(QuotaExhausted) as ei:
        await lim.acquire(1)
    assert ei.value.resets_at == until
    clock.advance(601)
    await lim.acquire(1)


async def test_sync_only_lowers() -> None:
    lim, clock = _lim()
    lim.sync(
        RateLimitSnapshot(model="gpt-oss-20b", at=0, source="headers", tpm_remaining=3000, rpd_remaining=999)
    )
    assert lim.tpm.level == pytest.approx(3000)
    lim.sync(RateLimitSnapshot(model="gpt-oss-20b", at=0, source="headers", tpm_remaining=7900))
    assert lim.tpm.level == pytest.approx(3000)
    assert not lim.is_exhausted()
    lim.sync(
        RateLimitSnapshot(model="gpt-oss-20b", at=0, source="headers", rpd_remaining=0, reset_requests_s=86.4)
    )
    assert lim.is_exhausted()
    assert lim.exhausted_until() == clock.wall() + timedelta(seconds=86.4)


async def test_no_limits_means_no_waiting() -> None:
    lim, clock = _lim(LimitCfg())
    for _ in range(100):
        await lim.acquire(10**6)
    assert clock.now() == 0 and lim.headroom_ratio() == 1.0


async def test_cancelled_waiter_releases() -> None:
    lim, clock = _lim(clock=FakeClock())
    await lim.acquire(8000)

    class NeverClock(FakeClock):
        async def sleep(self, seconds: float) -> None:
            await asyncio.Event().wait()

    lim.clock = NeverClock()
    lim.tpm.clock = lim.clock
    task = asyncio.create_task(lim.acquire(4000, max_wait_s=60))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert lim._pending_tok == 8000 and lim._pending_req == 1  # only the first (uncommitted) one remains


async def test_broken_daily_store_fails_open() -> None:
    class Broken:
        async def get(self, model: str, day: str) -> tuple[int, int]:
            raise ConnectionError("redis down")

        async def add(self, model: str, day: str, requests: int, tokens: int) -> tuple[int, int]:
            raise ConnectionError("redis down")

    clock = FakeClock()
    lim = ModelLimiter("m", LimitCfg(rpd=5), clock, Broken())
    r = await lim.acquire(10)
    await lim.commit(r, Usage(prompt_tokens=10))
    assert lim.snapshot().rpd_remaining == 4


# --------------------------------------------------------------------------- registry / QuotaView
async def test_registry_quota_views(settings: Settings) -> None:
    clock = FakeClock()
    reg = LimiterRegistry(settings, clock)
    assert reg.get("gpt-oss-20b") is reg.get("gpt-oss-20b")
    assert reg.headroom_ratio("gpt-oss-20b") == 1.0 and not reg.is_exhausted("gpt-oss-20b")
    assert reg.estimate_wait_s("gpt-oss-20b", 1000) == 0
    await reg.get("gpt-oss-20b").acquire(6000)
    assert reg.headroom_ratio("gpt-oss-20b") == pytest.approx(0.25)
    assert reg.estimate_wait_s("gpt-oss-20b", 4000) == pytest.approx(15.0)
    assert reg.estimate_wait_s("gpt-oss-20b", 9000) == math.inf
    snap = reg.snapshot("gpt-oss-20b")
    assert snap.source == "local" and snap.tpm_remaining == pytest.approx(2000) and snap.rpd_remaining == 999
    assert reg.get("gemini-3.5-flash-lite").limits.daily_reset == "pacific_midnight"
    reg.get("gpt-oss-120b").mark_exhausted("rpd")
    assert reg.is_exhausted("gpt-oss-120b") and reg.headroom_ratio("gpt-oss-120b") == 0.0


def test_memory_counter_is_daily_counter() -> None:
    assert isinstance(MemoryDailyCounter(), DailyCounter)


def test_redis_counter_default_prefix_is_warden() -> None:
    assert RedisDailyCounter(object()).keys("m", "20260101")[0] == "wd:quota:m:20260101:req"


# --------------------------------------------------------------------------- redis
@pytest.mark.integration
async def test_redis_daily_counter() -> None:
    import redis.asyncio as aioredis

    r = aioredis.Redis.from_url("redis://localhost:6389/0")
    prefix = f"wd:test{uuid.uuid4().hex[:8]}:quota:"
    try:
        c = RedisDailyCounter(r, prefix=prefix)
        assert isinstance(c, DailyCounter)
        assert await c.get("gpt-oss-20b", "20260101") == (0, 0)
        assert await c.add("gpt-oss-20b", "20260101", 1, 500) == (1, 500)
        assert await c.add("gpt-oss-20b", "20260101", 1, 250) == (2, 750)
        assert await c.get("gpt-oss-20b", "20260101") == (2, 750)
        assert await c.get("gpt-oss-20b", "20260102") == (0, 0)
        assert c.keys("gpt-oss-20b", "20260101") == (
            f"{prefix}gpt-oss-20b:20260101:req",
            f"{prefix}gpt-oss-20b:20260101:tok",
        )
        ttl = await r.ttl(f"{prefix}gpt-oss-20b:20260101:tok")
        assert 2 * 86400 - 10 < ttl <= 2 * 86400
        # shared across limiter instances (≈ processes)
        clock = FakeClock()
        a = ModelLimiter("m2", LimitCfg(rpd=3), clock, c)
        b = ModelLimiter("m2", LimitCfg(rpd=3), clock, c)
        await a.commit(await a.acquire(1), Usage(prompt_tokens=1))
        await b.commit(await b.acquire(1), Usage(prompt_tokens=1))
        await a.commit(await a.acquire(1), Usage(prompt_tokens=1))
        with pytest.raises(QuotaExhausted):
            await b.acquire(1)
    finally:
        keys = [k async for k in r.scan_iter(match=f"{prefix}*")]
        if keys:
            await r.delete(*keys)
        await r.aclose()
