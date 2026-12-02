from __future__ import annotations

import random

import pytest

from warden.core.clock import FakeClock
from warden.core.config import RetryCfg
from warden.core.errors import ProviderBadRequest, ProviderUnavailable, RateLimited
from warden.llm.retry import backoff_delay, with_retries

CFG = RetryCfg(max_attempts=3, base_delay_s=0.5, max_delay_s=8.0, max_total_wait_s=20.0)


def test_backoff_full_jitter_bounds() -> None:
    rng = random.Random(42)
    for attempt in range(8):
        cap = min(8.0, 0.5 * 2**attempt)
        for _ in range(50):
            d = backoff_delay(attempt, CFG, None, rng)
            assert 0.0 <= d <= cap


def test_backoff_deterministic_with_seed() -> None:
    a = [backoff_delay(i, CFG, None, random.Random(7)) for i in range(4)]
    b = [backoff_delay(i, CFG, None, random.Random(7)) for i in range(4)]
    assert a == b


def test_backoff_honours_retry_after() -> None:
    assert backoff_delay(0, CFG, 3.0, random.Random(0)) == 3.0
    assert backoff_delay(0, CFG, 12.0, random.Random(0)) == 12.0  # even beyond max_delay


async def test_succeeds_after_retries_and_waits_virtually() -> None:
    clock = FakeClock()
    calls: list[int] = []
    seen: list[tuple[int, str | None, float]] = []

    async def fn() -> str:
        calls.append(1)
        if len(calls) < 3:
            raise ProviderUnavailable("down", model="m")
        return "ok"

    out = await with_retries(
        fn,
        CFG,
        clock,
        on_attempt=lambda i, e, d: seen.append((i, type(e).__name__ if e else None, d)),
        rng=random.Random(1),
    )
    assert out == "ok" and len(calls) == 3
    assert [s[1] for s in seen] == ["ProviderUnavailable", "ProviderUnavailable", None]
    assert clock.now() == pytest.approx(seen[0][2] + seen[1][2])


async def test_gives_up_after_max_attempts() -> None:
    clock = FakeClock()
    n = 0

    async def fn() -> None:
        nonlocal n
        n += 1
        raise RateLimited("429", model="m", retry_after_s=1.0)

    with pytest.raises(RateLimited):
        await with_retries(fn, CFG, clock, rng=random.Random(0))
    assert n == 3 and clock.now() >= 2.0


async def test_total_wait_cap() -> None:
    clock = FakeClock()
    n = 0

    async def fn() -> None:
        nonlocal n
        n += 1
        raise RateLimited("429", model="m", retry_after_s=12.0)

    with pytest.raises(RateLimited):
        await with_retries(fn, CFG, clock, rng=random.Random(0))
    assert n == 2 and clock.now() == pytest.approx(12.0)  # second 12 s wait would exceed 20 s


async def test_non_retryable_raises_immediately() -> None:
    clock = FakeClock()
    n = 0

    async def fn() -> None:
        nonlocal n
        n += 1
        raise ProviderBadRequest("400", model="m")

    with pytest.raises(ProviderBadRequest):
        await with_retries(fn, CFG, clock)
    assert n == 1 and clock.now() == 0


async def test_should_retry_predicate() -> None:
    clock = FakeClock()
    n = 0

    async def fn() -> None:
        nonlocal n
        n += 1
        raise RateLimited("local", model="m", status_code=None)

    with pytest.raises(RateLimited):
        await with_retries(fn, CFG, clock, should_retry=lambda e: e.status_code is not None)  # type: ignore[attr-defined]
    assert n == 1
