"""Client-side rate limiting: per-model RPM/TPM token buckets + daily (RPD/TPD) counters.

Design: *reserve-then-wait*. Under an asyncio.Lock (FIFO) a request checks the daily budget, computes how long
the buckets need to cover it, and — if that is within ``max_wait_s`` — takes the tokens immediately (the level
may go negative). It then sleeps until its deadline *outside* the lock. Later arrivals see the deficit and get
later deadlines, so service order is FIFO and the "would wait too long" decision is exact up front.
After the call, `commit()` reconciles reserved vs actual tokens and adds to the daily counters; provider
headers can only ever *lower* our view (`sync`).
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Protocol, runtime_checkable
from zoneinfo import ZoneInfo

from warden.core.config import LimitCfg, Settings
from warden.core.errors import QuotaExhausted, RateLimited, RequestTooLarge
from warden.core.models import RateLimitSnapshot, Usage
from warden.core.protocols import Clock

log = logging.getLogger(__name__)

_PACIFIC = ZoneInfo("America/Los_Angeles")
_DAY_TTL_S = 2 * 86400


# --------------------------------------------------------------------------- day boundaries
def _tz(daily_reset: str) -> Any:
    return _PACIFIC if daily_reset == "pacific_midnight" else UTC


def day_key(wall: datetime, daily_reset: str = "utc_midnight") -> str:
    """yyyymmdd of the quota day containing `wall` (UTC midnight or America/Los_Angeles midnight)."""
    if wall.tzinfo is None:
        wall = wall.replace(tzinfo=UTC)
    return wall.astimezone(_tz(daily_reset)).strftime("%Y%m%d")


def next_reset(wall: datetime, daily_reset: str = "utc_midnight") -> datetime:
    """Next quota-day boundary after `wall`, as an aware UTC datetime."""
    if wall.tzinfo is None:
        wall = wall.replace(tzinfo=UTC)
    tz = _tz(daily_reset)
    local = wall.astimezone(tz)
    nxt = datetime.combine(local.date() + timedelta(days=1), datetime.min.time(), tzinfo=tz)
    return nxt.astimezone(UTC)


# --------------------------------------------------------------------------- token bucket
class TokenBucket:
    """Continuous-refill bucket. `take` may drive the level negative (reservation ahead of time)."""

    def __init__(self, capacity: float, refill_per_s: float, clock: Clock):
        if capacity <= 0 or refill_per_s <= 0:
            raise ValueError("capacity and refill_per_s must be > 0")
        self.capacity = float(capacity)
        self.refill_per_s = float(refill_per_s)
        self.clock = clock
        self._level = float(capacity)
        self._t = clock.now()

    def _refill(self) -> None:
        now = self.clock.now()
        if now > self._t:
            self._level = min(self.capacity, self._level + (now - self._t) * self.refill_per_s)
        self._t = max(self._t, now)

    @property
    def level(self) -> float:
        self._refill()
        return self._level

    def time_until(self, n: float) -> float:
        """Seconds until `n` units are available (inf if n > capacity)."""
        if n > self.capacity:
            return math.inf
        lvl = self.level
        return 0.0 if lvl >= n else (n - lvl) / self.refill_per_s

    def take(self, n: float) -> None:
        self._refill()
        self._level -= n

    def give(self, n: float) -> None:
        self._refill()
        self._level = min(self.capacity, self._level + n)

    def sync_down(self, remaining: float) -> None:
        """Provider says only `remaining` is left: lower our level if we were optimistic. Never raises it."""
        self._refill()
        self._level = min(self._level, float(remaining))


# --------------------------------------------------------------------------- daily counters
@runtime_checkable
class DailyCounter(Protocol):
    async def get(self, model: str, day: str) -> tuple[int, int]:
        """(requests, tokens) used on `day` (yyyymmdd)."""
        ...

    async def add(self, model: str, day: str, requests: int, tokens: int) -> tuple[int, int]:
        """Increment and return the new (requests, tokens)."""
        ...


class MemoryDailyCounter:
    def __init__(self, clock: Clock | None = None):
        self.clock = clock
        self._data: dict[tuple[str, str], list[int]] = {}

    def _prune(self, day: str) -> None:
        if len(self._data) > 256:  # keep only the last couple of days
            for k in [k for k in self._data if k[1] < day and len(self._data) > 128]:
                del self._data[k]

    async def get(self, model: str, day: str) -> tuple[int, int]:
        v = self._data.get((model, day), [0, 0])
        return v[0], v[1]

    async def add(self, model: str, day: str, requests: int, tokens: int) -> tuple[int, int]:
        v = self._data.setdefault((model, day), [0, 0])
        v[0] += requests
        v[1] += tokens
        self._prune(day)
        return v[0], v[1]


class RedisDailyCounter:
    """Keys ``{prefix}{model}:{yyyymmdd}:req`` / ``:tok`` (INCRBY, TTL 2 days). `redis` is a redis.asyncio client."""

    def __init__(self, redis: Any, prefix: str = "wd:quota:"):
        self.redis = redis
        self.prefix = prefix

    def keys(self, model: str, day: str) -> tuple[str, str]:
        base = f"{self.prefix}{model}:{day}"
        return f"{base}:req", f"{base}:tok"

    async def get(self, model: str, day: str) -> tuple[int, int]:
        kr, kt = self.keys(model, day)
        r, t = await self.redis.mget(kr, kt)
        return int(r or 0), int(t or 0)

    async def add(self, model: str, day: str, requests: int, tokens: int) -> tuple[int, int]:
        kr, kt = self.keys(model, day)
        pipe = self.redis.pipeline(transaction=True)
        pipe.incrby(kr, int(requests))
        pipe.incrby(kt, int(tokens))
        pipe.expire(kr, _DAY_TTL_S)
        pipe.expire(kt, _DAY_TTL_S)
        r, t, *_ = await pipe.execute()
        return int(r), int(t)


# --------------------------------------------------------------------------- model limiter
_ids = itertools.count(1)


@dataclass
class Reservation:
    model: str
    tokens: int
    requests: int = 1
    wait_s: float = 0.0
    taken_at: float = 0.0
    day: str = ""
    id: int = field(default_factory=lambda: next(_ids))
    settled: bool = False


class ModelLimiter:
    def __init__(
        self,
        model: str,
        limits: LimitCfg,
        clock: Clock,
        daily: DailyCounter | None = None,
        *,
        refund_unused: bool = True,
    ):
        self.model = model
        self.limits = limits
        self.clock = clock
        self.daily: DailyCounter = daily if daily is not None else MemoryDailyCounter(clock)
        self.refund_unused = refund_unused
        self.rpm = TokenBucket(limits.rpm, limits.rpm / 60.0, clock) if limits.rpm else None
        self.tpm = TokenBucket(limits.tpm, limits.tpm / 60.0, clock) if limits.tpm else None
        self.rpd = max(1, int(limits.rpd)) if limits.rpd else None
        self.tpd = max(1, int(limits.tpd)) if limits.tpd else None
        self._lock = asyncio.Lock()
        self._pending_req = 0
        self._pending_tok = 0
        self._known: tuple[str, int, int] = ("", 0, 0)  # last known (day, req, tok) committed
        self._exhausted_until: datetime | None = None
        self._exhausted_scope: str | None = None
        self.last_headers: RateLimitSnapshot | None = None

    # ------------------------------------------------------------------ helpers
    def day(self) -> str:
        return day_key(self.clock.wall(), self.limits.daily_reset)

    def _next_reset(self) -> datetime:
        return next_reset(self.clock.wall(), self.limits.daily_reset)

    def exhausted_until(self) -> datetime | None:
        if self._exhausted_until is not None and self.clock.wall() >= self._exhausted_until:
            self._exhausted_until = None
            self._exhausted_scope = None
        return self._exhausted_until

    def _known_today(self) -> tuple[int, int]:
        d, r, t = self._known
        return (r, t) if d == self.day() else (0, 0)

    async def _daily_get(self, day: str) -> tuple[int, int]:
        try:
            r, t = await self.daily.get(self.model, day)
        except Exception as e:  # noqa: BLE001 — a broken counter store must not break requests
            log.warning("daily counter get failed for %s: %s", self.model, e)
            return self._known_today()
        self._known = (day, r, t)
        return r, t

    async def _daily_add(self, day: str, requests: int, tokens: int) -> None:
        try:
            r, t = await self.daily.add(self.model, day, requests, tokens)
        except Exception as e:  # noqa: BLE001
            log.warning("daily counter add failed for %s: %s", self.model, e)
            kr, kt = self._known_today()
            r, t = kr + requests, kt + tokens
        self._known = (day, r, t)

    def _raise_exhausted(self, scope: Literal["rpd", "tpd"], until: datetime | None) -> None:
        raise QuotaExhausted(
            f"{self.model}: daily {scope} budget exhausted",
            model=self.model,
            status_code=None,
            scope=scope,
            resets_at=until,
        )

    def required_wait(self, tokens: int) -> tuple[float, Literal["rpm", "tpm", "unknown"]]:
        w_r = self.rpm.time_until(1) if self.rpm else 0.0
        w_t = self.tpm.time_until(tokens) if self.tpm else 0.0
        return (w_t, "tpm") if w_t >= w_r and w_t > 0 else (w_r, "rpm" if w_r > 0 else "unknown")

    # ------------------------------------------------------------------ API
    async def acquire(self, tokens: int, max_wait_s: float | None = None) -> Reservation:
        tokens = max(0, int(tokens))
        start = self.clock.now()
        async with self._lock:
            until = self.exhausted_until()
            if until is not None:
                scope: Literal["rpd", "tpd"] = "rpd" if self._exhausted_scope == "rpd" else "tpd"
                self._raise_exhausted(scope, until)
            if self.tpm is not None and tokens > self.tpm.capacity:
                raise RequestTooLarge(
                    f"{self.model}: {tokens} tokens can never fit TPM capacity {self.tpm.capacity:.0f}",
                    model=self.model,
                    status_code=None,
                )
            day = self.day()
            if self.rpd is not None or self.tpd is not None:
                used_r, used_t = await self._daily_get(day)
                if self.rpd is not None and used_r + self._pending_req + 1 > self.rpd:
                    self.mark_exhausted("rpd")
                    self._raise_exhausted("rpd", self._exhausted_until)
                if self.tpd is not None and used_t + self._pending_tok + tokens > self.tpd:
                    if used_t + self._pending_tok >= self.tpd:
                        self.mark_exhausted("tpd")
                    self._raise_exhausted("tpd", self._next_reset())
            wait, wscope = self.required_wait(tokens)
            elapsed = self.clock.now() - start
            if max_wait_s is not None and elapsed + wait > max_wait_s:
                raise RateLimited(
                    f"{self.model}: local limiter would wait {elapsed + wait:.1f}s > {max_wait_s:.1f}s",
                    model=self.model,
                    status_code=None,
                    retry_after_s=wait,
                    scope=wscope,
                )
            if self.rpm is not None:
                self.rpm.take(1)
            if self.tpm is not None:
                self.tpm.take(tokens)
            self._pending_req += 1
            self._pending_tok += tokens
            deadline = self.clock.now() + wait
        r = Reservation(model=self.model, tokens=tokens, day=day)
        try:
            remaining = deadline - self.clock.now()
            if remaining > 0:
                await self.clock.sleep(remaining)
        except asyncio.CancelledError:
            self.release(r)
            raise
        r.taken_at = self.clock.now()
        r.wait_s = r.taken_at - start
        return r

    def _settle(self, r: Reservation) -> bool:
        if r.settled:
            return False
        r.settled = True
        self._pending_req = max(0, self._pending_req - r.requests)
        self._pending_tok = max(0, self._pending_tok - r.tokens)
        return True

    async def commit(self, r: Reservation, usage: Usage | None) -> None:
        """Request went out. Reconcile TPM with actual usage (None = keep the reservation) and count it daily."""
        if not self._settle(r):
            return
        actual = usage.total_tokens if usage is not None else r.tokens
        if self.tpm is not None and usage is not None:
            diff = r.tokens - actual
            if diff > 0 and self.refund_unused:
                self.tpm.give(diff)
            elif diff < 0:
                self.tpm.take(-diff)
        await self._daily_add(r.day or self.day(), r.requests, actual)

    def release(self, r: Reservation) -> None:
        """Request never reached the provider (or was rejected without being counted): give everything back."""
        if not self._settle(r):
            return
        if self.rpm is not None:
            self.rpm.give(r.requests)
        if self.tpm is not None:
            self.tpm.give(r.tokens)

    def sync(self, snapshot: RateLimitSnapshot) -> None:
        """Adopt provider-reported remaining budgets — only ever lowers our local view."""
        if snapshot.source == "headers":
            self.last_headers = snapshot
        if snapshot.tpm_remaining is not None and self.tpm is not None:
            self.tpm.sync_down(snapshot.tpm_remaining)
        if snapshot.rpm_remaining is not None and self.rpm is not None:
            self.rpm.sync_down(snapshot.rpm_remaining)
        if snapshot.rpd_remaining is not None and snapshot.rpd_remaining <= 0:
            until = None
            if snapshot.reset_requests_s:
                until = self.clock.wall() + timedelta(seconds=snapshot.reset_requests_s)
            self.mark_exhausted("rpd", until)
        if snapshot.tpd_remaining is not None and snapshot.tpd_remaining <= 0:
            self.mark_exhausted("tpd")

    def mark_exhausted(self, scope: str, until: datetime | None = None) -> None:
        until = until or self._next_reset()
        if self._exhausted_until is None or until > self._exhausted_until:
            self._exhausted_until = until
            self._exhausted_scope = scope

    # ------------------------------------------------------------------ views (sync, cheap)
    def is_exhausted(self) -> bool:
        if self.exhausted_until() is not None:
            return True
        r, t = self._known_today()
        if self.rpd is not None and r + self._pending_req >= self.rpd:
            return True
        return self.tpd is not None and t + self._pending_tok >= self.tpd

    def estimate_wait_s(self, tokens: int) -> float:
        until = self.exhausted_until()
        if until is not None:
            return max(0.0, (until - self.clock.wall()).total_seconds())
        if self.tpm is not None and tokens > self.tpm.capacity:
            return math.inf
        return self.required_wait(tokens)[0]

    def headroom_ratio(self) -> float:
        if self.is_exhausted():
            return 0.0
        ratios = [1.0]
        if self.tpm is not None:
            ratios.append(self.tpm.level / self.tpm.capacity)
        if self.rpm is not None:
            ratios.append(self.rpm.level / self.rpm.capacity)
        r, t = self._known_today()
        if self.rpd is not None:
            ratios.append((self.rpd - r - self._pending_req) / self.rpd)
        if self.tpd is not None:
            ratios.append((self.tpd - t - self._pending_tok) / self.tpd)
        return max(0.0, min(1.0, min(ratios)))

    def snapshot(self) -> RateLimitSnapshot:
        r, t = self._known_today()
        reset_tokens = None
        if self.tpm is not None:
            reset_tokens = max(0.0, (self.tpm.capacity - self.tpm.level) / self.tpm.refill_per_s)
        return RateLimitSnapshot(
            model=self.model,
            at=self.clock.now(),
            source="local",
            rpm_remaining=max(0.0, self.rpm.level) if self.rpm else None,
            tpm_remaining=max(0.0, self.tpm.level) if self.tpm else None,
            rpd_remaining=float(max(0, self.rpd - r - self._pending_req)) if self.rpd else None,
            tpd_remaining=float(max(0, self.tpd - t - self._pending_tok)) if self.tpd else None,
            reset_tokens_s=reset_tokens,
            reset_requests_s=(self.last_headers.reset_requests_s if self.last_headers else None),
        )


# --------------------------------------------------------------------------- registry
class LimiterRegistry:
    """One ModelLimiter per model alias, plus cheap read-only quota views (for health / metrics)."""

    def __init__(self, settings: Settings, clock: Clock, daily: DailyCounter | None = None):
        self.settings = settings
        self.clock = clock
        self.daily: DailyCounter = daily if daily is not None else MemoryDailyCounter(clock)
        self._limiters: dict[str, ModelLimiter] = {}

    def get(self, model: str) -> ModelLimiter:
        lim = self._limiters.get(model)
        if lim is None:
            lim = ModelLimiter(model, self.settings.limit(model), self.clock, self.daily)
            self._limiters[model] = lim
        return lim

    def models(self) -> list[str]:
        return list(self.settings.models)

    # quota views
    def snapshot(self, model: str) -> RateLimitSnapshot:
        return self.get(model).snapshot()

    def estimate_wait_s(self, model: str, tokens: int) -> float:
        return self.get(model).estimate_wait_s(tokens)

    def is_exhausted(self, model: str) -> bool:
        return self.get(model).is_exhausted()

    def headroom_ratio(self, model: str) -> float:
        return self.get(model).headroom_ratio()
