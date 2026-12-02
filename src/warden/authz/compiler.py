"""Policy → Qdrant filter compiler. The ONLY production module allowed to construct `AuthzFilter`.

The compiled filter is equivalent to `warden.core.policy.evaluate` (proven by hypothesis tests against the
fake filter interpreter AND by an integration test against real Qdrant, see tests/authz):

    must:     tenant_id == principal.tenant_id                         (MatchValue)
              classification <= principal.clearance                    (Range lte)
              Filter(should=[                                          (≥ 1 grant)
                  allow_groups ∈ principal.groups ∪ {"*"}              (always present)
                  allow_roles  ∈ principal.roles                       (only if roles non-empty)
                  allow_users  ∈ {principal.user_id}
              ])
    must_not: deny_users ∈ {principal.user_id}                         (explicit deny wins)

Policy rule 1 (active) is enforced by refusing to compile: callers must never search for an inactive user.

Design notes:
- Every positive constraint lives in `must`; the grant disjunction is a NESTED `Filter(should=...)` inside `must`
  (a top-level `should` next to `must` would also work in Qdrant, but nesting makes "≥ 1 grant" an explicit
  conjunct and cannot be weakened by someone appending to `should`).
- Empty conditions are omitted (`MatchAny([])` matches nothing in Qdrant, but relying on that is fragile); the
  groups condition always includes "*" so the `should` list is never empty.
- Inputs are validated (fail closed) instead of normalized: keyword matching is case-sensitive in both Qdrant and
  the policy, so lowercasing here would break equivalence. A malformed principal gets no filter at all.
"""

from __future__ import annotations

from typing import Any

from qdrant_client import models as qm

from warden.core.errors import SecurityInvariantViolation
from warden.core.models import ALL_MEMBERS, AuthzFilter, Principal, check_id, check_names
from warden.core.policy import POLICY_VERSION

__all__ = ["compile_filter"]


def _validated(principal: Principal) -> tuple[str, str, list[str], list[str], int]:
    """Return (tenant_id, user_id, sorted groups, sorted roles, clearance) or raise (fail closed)."""
    if not isinstance(principal, Principal):
        raise SecurityInvariantViolation("cannot compile a filter without a principal", kind="filter_missing")
    if not principal.active:
        raise SecurityInvariantViolation("no filter for an inactive principal", kind="filter_missing")
    if not isinstance(principal.groups, (frozenset, set)) or not isinstance(
        principal.roles, (frozenset, set)
    ):
        raise SecurityInvariantViolation("malformed principal", kind="filter_missing")  # e.g. a bare str
    try:
        tenant_id = check_id(principal.tenant_id)
        user_id = check_id(principal.user_id)
        groups = sorted(check_names(principal.groups, allow_all_members=False))
        roles = sorted(check_names(principal.roles, allow_all_members=False))
    except (ValueError, TypeError):
        # Deliberately no detail: the message must not echo identifiers back.
        raise SecurityInvariantViolation("malformed principal", kind="filter_missing") from None
    clearance = principal.clearance
    if not isinstance(clearance, int) or isinstance(clearance, bool) or not 0 <= clearance <= 3:
        raise SecurityInvariantViolation("malformed principal", kind="filter_missing")
    return tenant_id, user_id, groups, roles, clearance


def _grant_conditions(user_id: str, groups: list[str], roles: list[str]) -> list[Any]:
    should: list[Any] = [
        qm.FieldCondition(key="allow_groups", match=qm.MatchAny(any=sorted({*groups, ALL_MEMBERS})))
    ]
    if roles:
        should.append(qm.FieldCondition(key="allow_roles", match=qm.MatchAny(any=roles)))
    should.append(qm.FieldCondition(key="allow_users", match=qm.MatchAny(any=[user_id])))
    return should


def compile_filter(principal: Principal, policy_version: str = POLICY_VERSION) -> AuthzFilter:
    """Compile `principal` into a sealed `AuthzFilter` equivalent to `core.policy.evaluate` (policy p1).

    Raises SecurityInvariantViolation(kind="filter_missing") for an inactive or malformed principal.
    """
    if policy_version != POLICY_VERSION:
        raise SecurityInvariantViolation("unsupported policy version", kind="filter_missing")
    tenant_id, user_id, groups, roles, clearance = _validated(principal)

    should = _grant_conditions(user_id, groups, roles)
    if not should:  # unreachable by construction; explicit (not `assert`, which -O strips)
        raise SecurityInvariantViolation("empty grant disjunction", kind="filter_missing")

    flt = qm.Filter(
        must=[
            qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value=tenant_id)),
            qm.FieldCondition(key="classification", range=qm.Range(lte=clearance)),
            qm.Filter(should=should),
        ],
        must_not=[qm.FieldCondition(key="deny_users", match=qm.MatchAny(any=[user_id]))],
    )
    return AuthzFilter(
        tenant_id=tenant_id,
        user_id=user_id,
        principal_key=principal.attrs_key(),
        policy_version=policy_version,
        qdrant_filter=flt,
    )
