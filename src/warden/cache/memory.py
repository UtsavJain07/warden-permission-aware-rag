"""TTL-aware in-process AnswerCache (tests, dev runs without Redis).

Same contract as `RedisAnswerCache`: values are stored as JSON (copy semantics, identical serialization),
TTLs are honoured against an injectable clock, and the same key / entry checks apply. Keeps the `gets` / `puts`
key logs of `warden.testing.fakes.InMemoryAnswerCache` (bounded) so tests can assert on cache traffic.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from typing import Protocol

from warden.cache.common import check_entry_matches_key, check_key, check_ttl, decode, encode
from warden.core.clock import SystemClock
from warden.core.models import CachedAnswer


class _Clock(Protocol):
    def now(self) -> float: ...


class MemoryAnswerCache:
    def __init__(
        self,
        *,
        namespace: str | None = None,
        clock: _Clock | None = None,
        max_entries: int = 10_000,
        log_size: int = 10_000,
    ) -> None:
        self._namespace = namespace
        self._clock: _Clock = clock or SystemClock()
        self._max = max(1, int(max_entries))
        self._data: OrderedDict[str, tuple[float, str]] = OrderedDict()  # key -> (expires_at, json)
        self.gets: deque[str] = deque(maxlen=log_size)
        self.puts: deque[str] = deque(maxlen=log_size)

    def __len__(self) -> int:
        self._purge_expired()
        return len(self._data)

    def _purge_expired(self) -> None:
        now = self._clock.now()
        for k in [k for k, (exp, _) in self._data.items() if exp <= now]:
            del self._data[k]

    async def get(self, key: str) -> CachedAnswer | None:
        k = check_key(key, self._namespace)
        self.gets.append(k)
        item = self._data.get(k)
        if item is None:
            return None
        exp, raw = item
        if exp <= self._clock.now():
            del self._data[k]
            return None
        self._data.move_to_end(k)
        entry = decode(raw)
        check_entry_matches_key(k, entry)
        return entry

    async def put(self, key: str, entry: CachedAnswer, ttl_s: int) -> None:
        k = check_key(key, self._namespace)
        ttl = check_ttl(ttl_s)
        raw = encode(entry)
        check_entry_matches_key(k, entry)
        self.puts.append(k)
        self._data[k] = (self._clock.now() + ttl, raw)
        self._data.move_to_end(k)
        if len(self._data) > self._max:
            self._purge_expired()
            while len(self._data) > self._max:
                self._data.popitem(last=False)  # least recently used

    async def delete(self, key: str) -> None:
        self._data.pop(check_key(key, self._namespace), None)

    def ttl_remaining(self, key: str) -> float | None:
        item = self._data.get(key)
        if item is None:
            return None
        left = item[0] - self._clock.now()
        return left if left > 0 else None

    async def healthy(self) -> bool:
        return True

    async def aclose(self) -> None:
        self._data.clear()
