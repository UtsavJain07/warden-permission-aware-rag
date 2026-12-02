"""Redis-backed AnswerCache: JSON `CachedAnswer` values, `SET key value EX ttl`.

Every failure (connection, timeout, bad entry, key/entry mismatch) is raised as CacheError so the pipeline treats
it as a miss — availability only, never an authorization bypass. Error messages carry no keys or URLs (keys embed
tenant ids + visibility fingerprints; the URL may embed a password).
"""

from __future__ import annotations

import asyncio
import logging

from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff

from warden.cache.common import check_entry_matches_key, check_key, check_ttl, decode, encode
from warden.core.config import Settings
from warden.core.errors import CacheError
from warden.core.models import CachedAnswer

log = logging.getLogger(__name__)


class RedisAnswerCache:
    def __init__(
        self,
        settings: Settings,
        *,
        client: Redis | None = None,
        socket_timeout_s: float = 0.5,
        connect_timeout_s: float = 0.5,
        enforce_namespace: bool = True,
    ) -> None:
        self._namespace = settings.cache.namespace
        self._enforce_ns = enforce_namespace
        self._owns_client = client is None
        # Constructing the client does not connect; the first command does. One quick retry (stale pooled
        # connection after a Redis restart), no backoff: a dead cache must cost milliseconds, not seconds.
        self._client: Redis = client or Redis.from_url(
            settings.redis_url,
            socket_timeout=socket_timeout_s,
            socket_connect_timeout=connect_timeout_s,
            retry=Retry(NoBackoff(), 1),
            decode_responses=False,
        )
        self._timeout_s = max(socket_timeout_s, connect_timeout_s) * 4

    @property
    def namespace(self) -> str:
        return self._namespace

    def _key(self, key: str) -> str:
        return check_key(key, self._namespace if self._enforce_ns else None)

    async def get(self, key: str) -> CachedAnswer | None:
        k = self._key(key)
        try:
            raw = await asyncio.wait_for(self._client.get(k), self._timeout_s)
        except Exception as e:
            log.warning("cache get failed (%s)", type(e).__name__)
            raise CacheError("cache unavailable") from e
        if raw is None:
            return None
        entry = decode(raw)
        check_entry_matches_key(k, entry)
        return entry

    async def put(self, key: str, entry: CachedAnswer, ttl_s: int) -> None:
        k = self._key(key)
        ttl = check_ttl(ttl_s)
        value = encode(entry)
        check_entry_matches_key(k, entry)
        try:
            await asyncio.wait_for(self._client.set(k, value, ex=ttl), self._timeout_s)
        except Exception as e:
            log.warning("cache put failed (%s)", type(e).__name__)
            raise CacheError("cache unavailable") from e

    async def delete(self, key: str) -> None:
        k = self._key(key)
        try:
            await asyncio.wait_for(self._client.delete(k), self._timeout_s)
        except Exception as e:
            raise CacheError("cache unavailable") from e

    async def purge_namespace(self) -> int:
        """Delete every `wd:{namespace}:*` key (tests / local resets). Returns the number deleted."""
        n = 0
        try:
            batch: list[bytes] = []
            async for k in self._client.scan_iter(match=f"wd:{self._namespace}:*", count=500):
                batch.append(k)
                if len(batch) >= 500:
                    n += int(await self._client.delete(*batch))
                    batch = []
            if batch:
                n += int(await self._client.delete(*batch))
        except Exception as e:
            raise CacheError("cache unavailable") from e
        return n

    async def healthy(self) -> bool:
        try:
            return bool(await asyncio.wait_for(self._client.ping(), self._timeout_s))
        except Exception:
            return False

    async def aclose(self) -> None:
        if self._owns_client:
            try:
                await self._client.aclose()
            except Exception:
                log.debug("cache close failed", exc_info=False)
