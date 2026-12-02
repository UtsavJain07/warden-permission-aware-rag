"""Shared encode/decode + integrity checks for AnswerCache backends (Redis and memory behave identically).

The cache is dumb storage: the pipeline builds keys (`textutil.answer_cache_key`) and revalidates every hit.
These checks are a cheap extra layer: a key outside our namespace, or an entry whose tenant / epoch disagree
with the tenant / epoch segments of its own key, is never stored or served (→ CacheError → pipeline miss).
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from warden.core.errors import CacheError
from warden.core.models import CachedAnswer

MAX_KEY_LEN = 512


def check_key(key: Any, namespace: str | None) -> str:
    if not isinstance(key, str) or not key or len(key) > MAX_KEY_LEN:
        raise CacheError("invalid cache key")
    if namespace is not None and not key.startswith(f"wd:{namespace}:"):
        raise CacheError("cache key outside the configured namespace")
    return key


def check_ttl(ttl_s: Any) -> int:
    if isinstance(ttl_s, bool) or not isinstance(ttl_s, int) or ttl_s < 1:
        raise CacheError("cache ttl must be a positive integer (seconds)")
    return ttl_s


def check_entry_matches_key(key: str, entry: CachedAnswer) -> None:
    """For answer keys `wd:{ns}:ans:{tenant}:{epoch}:{fp}:{params}`: entry tenant/epoch must match the key."""
    parts = key.split(":")
    is_answer_key = len(parts) == 7 and parts[0] == "wd" and parts[2] == "ans"
    if is_answer_key and (entry.tenant_id != parts[3] or str(entry.acl_epoch) != parts[4]):
        raise CacheError("cache entry does not match its key")


def encode(entry: Any) -> str:
    if not isinstance(entry, CachedAnswer):
        raise CacheError("cache entries must be CachedAnswer")
    return entry.model_dump_json()


def decode(raw: bytes | str) -> CachedAnswer:
    try:
        return CachedAnswer.model_validate_json(raw)
    except (ValidationError, ValueError, TypeError) as e:
        raise CacheError("cache entry unreadable") from e
