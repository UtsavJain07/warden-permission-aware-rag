"""Clocks. Inject a Clock wherever time matters so tests (and replay benchmarks) can use virtual time."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime, timedelta


class SystemClock:
    is_virtual = False

    def now(self) -> float:
        return time.monotonic()

    def wall(self) -> datetime:
        return datetime.now(UTC)

    async def sleep(self, seconds: float) -> None:
        if seconds > 0:
            await asyncio.sleep(seconds)


class FakeClock:
    """Virtual time: sleep() advances the clock instantly. Deterministic for tests and replay."""

    is_virtual = True

    def __init__(self, start: float = 0.0, wall_start: datetime | None = None):
        self._t = start
        self._wall0 = wall_start or datetime(2026, 1, 1, tzinfo=UTC)
        self._t0 = start

    def now(self) -> float:
        return self._t

    def wall(self) -> datetime:
        return self._wall0 + timedelta(seconds=self._t - self._t0)

    def advance(self, seconds: float) -> None:
        if seconds > 0:
            self._t += seconds

    def set(self, t: float) -> None:
        self._t = max(self._t, t)

    async def sleep(self, seconds: float) -> None:
        self.advance(seconds)
        await asyncio.sleep(0)  # yield control so concurrent tasks interleave
