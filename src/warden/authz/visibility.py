"""DefaultVisibilityResolver: per-request snapshot of exactly which documents a principal can read.

    readable    = {doc_id: acl_version for (doc_id, acl, acl_version) in registry.list_acls(tenant)
                   if core.policy.can_read(principal, acl)}
    fingerprint = HMAC(fp_key, tenant_id, canonical_json(sorted(readable.items())))

Two principals share a fingerprint iff they can read exactly the same (doc_id, acl_version) pairs in the same
tenant, which is what makes sharing a cached answer safe. The fingerprint is keyed (HMAC), so it can't be
recomputed offline from guessed doc ids, and it is NEVER shown to users.

Memo: LRU (≤ 4096 entries) keyed by (tenant, acl_epoch, directory_version, principal.attrs_key()). `attrs_key`
covers user id, tenant, roles, groups, clearance and active, so two users never share an entry; any ACL change
(epoch++) or directory change (version++) makes every older entry unreachable. The epoch is read before AND after
listing ACLs: if it moved, the snapshot is returned but not memoized (no stale entry under a newer key).
"""

from __future__ import annotations

import logging
from collections import OrderedDict

from warden.core import policy as core_policy
from warden.core.errors import ConfigError
from warden.core.hashing import canonical_json
from warden.core.models import Principal, Visibility
from warden.core.protocols import Directory, Registry
from warden.core.textutil import hmac_hex

__all__ = ["MAX_MEMO_ENTRIES", "DefaultVisibilityResolver", "visibility_fingerprint"]

log = logging.getLogger(__name__)

MAX_MEMO_ENTRIES = 4096
_MIN_KEY_CHARS = 32
_EPOCH_RETRIES = 3

MemoKey = tuple[str, int, int, str]


def visibility_fingerprint(fp_key: str, tenant_id: str, readable: dict[str, int]) -> str:
    """HMAC hex over the sorted (doc_id, acl_version) pairs (same construction as the frozen fake)."""
    return hmac_hex(fp_key, tenant_id, canonical_json(sorted(readable.items())))


class DefaultVisibilityResolver:
    def __init__(
        self,
        registry: Registry,
        directory: Directory,
        fp_key: str,
        *,
        memo_size: int = MAX_MEMO_ENTRIES,
    ) -> None:
        if not isinstance(fp_key, str) or len(fp_key) < _MIN_KEY_CHARS:
            raise ConfigError("WD_FP_KEY must be set (>= 32 chars). Run `make secrets`.")
        if memo_size < 0:
            raise ConfigError("memo_size must be >= 0")
        self.registry = registry
        self.directory = directory
        self._fp_key = fp_key
        self._memo_size = min(int(memo_size), MAX_MEMO_ENTRIES)
        self._memo: OrderedDict[MemoKey, Visibility] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def __repr__(self) -> str:  # never show the key
        return f"DefaultVisibilityResolver(memo={len(self._memo)}/{self._memo_size})"

    # ------------------------------------------------------------------ memo
    def clear(self) -> None:
        self._memo.clear()

    @property
    def memo_len(self) -> int:
        return len(self._memo)

    def _memo_get(self, key: MemoKey) -> Visibility | None:
        v = self._memo.get(key)
        if v is not None:
            self._memo.move_to_end(key)
        return v

    def _memo_put(self, key: MemoKey, v: Visibility) -> None:
        if self._memo_size == 0:
            return
        self._memo[key] = v
        self._memo.move_to_end(key)
        while len(self._memo) > self._memo_size:
            self._memo.popitem(last=False)

    @staticmethod
    def _copy(v: Visibility) -> Visibility:
        # Visibility is frozen but `readable` is a dict: hand out copies so callers can't corrupt the memo.
        return v.model_copy(update={"readable": dict(v.readable)})

    # ------------------------------------------------------------------ protocol
    async def resolve(self, principal: Principal) -> Visibility:
        tenant_id = principal.tenant_id
        attrs = principal.attrs_key()
        dir_version = await self.directory.version()
        snapshot: Visibility | None = None
        for _ in range(_EPOCH_RETRIES):
            epoch = await self.registry.acl_epoch(tenant_id)
            key: MemoKey = (tenant_id, epoch, dir_version, attrs)
            cached = self._memo_get(key)
            if cached is not None:
                self.hits += 1
                return self._copy(cached)
            self.misses += 1
            snapshot = await self._compute(principal, epoch, dir_version)
            if await self.registry.acl_epoch(tenant_id) == epoch:
                self._memo_put(key, snapshot)
                return self._copy(snapshot)
            log.debug("acl epoch moved during visibility resolution; retrying")
        assert snapshot is not None
        return snapshot  # epoch kept moving: correct for this request, just not memoized

    async def _compute(self, principal: Principal, epoch: int, dir_version: int) -> Visibility:
        readable: dict[str, int] = {}
        for doc_id, acl, acl_version in await self.registry.list_acls(principal.tenant_id):
            # core.policy already enforces the tenant boundary; the explicit check guards a buggy registry.
            if acl.tenant_id == principal.tenant_id and core_policy.can_read(principal, acl):
                readable[doc_id] = int(acl_version)
        return Visibility(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            epoch=epoch,
            directory_version=dir_version,
            readable=readable,
            fingerprint=visibility_fingerprint(self._fp_key, principal.tenant_id, readable),
        )
