"""Retries with full-jitter exponential backoff (honours retry-after; total wait capped)."""

from __future__ import annotations

import random
from collections.abc import Awaitable, Callable

from warden.core.config import RetryCfg
from warden.core.errors import ProviderUnavailable, RateLimited
from warden.core.protocols import Clock

OnAttempt = Callable[[int, BaseException | None, float], None]
"""Called after every attempt: (attempt index 0-based, exception or None on success, delay before the next try)."""


def backoff_delay(
    attempt: int, cfg: RetryCfg, retry_after_s: float | None = None, rng: random.Random | None = None
) -> float:
    """Full jitter: U(0, min(max_delay, base·2^attempt)); never less than the server's retry-after."""
    rng = rng or random.Random()
    cap = min(cfg.max_delay_s, cfg.base_delay_s * (2**attempt))
    d = rng.uniform(0.0, cap)
    if retry_after_s is not None and retry_after_s > d:
        d = retry_after_s
    return d


async def with_retries[T](
    fn: Callable[[], Awaitable[T]],
    cfg: RetryCfg,
    clock: Clock,
    on_attempt: OnAttempt | None = None,
    retry_on: tuple[type[BaseException], ...] = (RateLimited, ProviderUnavailable),
    *,
    should_retry: Callable[[BaseException], bool] | None = None,
    rng: random.Random | None = None,
) -> T:
    """Run `fn` up to cfg.max_attempts times. Only exceptions in `retry_on` (and accepted by `should_retry`)
    are retried; the last error is re-raised when attempts or the total-wait budget run out."""
    waited = 0.0
    attempts = max(1, cfg.max_attempts)
    for i in range(attempts):
        try:
            result = await fn()
        except retry_on as e:
            retryable = should_retry(e) if should_retry else True
            delay = backoff_delay(i, cfg, getattr(e, "retry_after_s", None), rng)
            last = i == attempts - 1
            if not retryable or last or waited + delay > cfg.max_total_wait_s:
                if on_attempt:
                    on_attempt(i, e, 0.0)
                raise
            if on_attempt:
                on_attempt(i, e, delay)
            await clock.sleep(delay)
            waited += delay
            continue
        if on_attempt:
            on_attempt(i, None, 0.0)
        return result
    raise AssertionError("unreachable")  # pragma: no cover
