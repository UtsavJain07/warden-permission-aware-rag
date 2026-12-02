"""DefaultPolicyEngine: the PolicyEngine protocol on top of THE policy (`core.policy`) and the compiler."""

from __future__ import annotations

from warden.authz.compiler import compile_filter
from warden.core import policy as core_policy
from warden.core.errors import ConfigError
from warden.core.models import AccessDecision, Acl, AuthzFilter, Principal

__all__ = ["DefaultPolicyEngine"]


class DefaultPolicyEngine:
    """`evaluate` delegates to `core.policy.evaluate`; `compile` delegates to `authz.compiler.compile_filter`.

    Only policy `p1` exists; asking for another version is a configuration error (fail fast at startup rather
    than silently evaluating a different rule than the one the cache keys / audit events claim).
    """

    def __init__(self, version: str = core_policy.POLICY_VERSION) -> None:
        if version != core_policy.POLICY_VERSION:
            raise ConfigError(
                f"unsupported policy version {version!r} (supported: {core_policy.POLICY_VERSION!r})"
            )
        self.version = version

    def evaluate(self, principal: Principal, acl: Acl) -> AccessDecision:
        return core_policy.evaluate(principal, acl)

    def can_read(self, principal: Principal, acl: Acl) -> bool:
        return core_policy.can_read(principal, acl)

    def compile(self, principal: Principal) -> AuthzFilter:
        return compile_filter(principal, self.version)
