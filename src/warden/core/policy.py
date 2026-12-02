"""THE authorization rule (policy p1). Pure and frozen.

Every layer that decides access uses exactly this function: the registry recheck, the visibility resolver,
the admin self-grant check, the fakes. The Qdrant filter compiler (warden.authz.compiler) must be provably
equivalent to it (property test against real Qdrant). Seceval does NOT use it as ground truth — it uses the
hand-written `expected_readers` oracle in the corpus spec.

A principal may read a document iff ALL hold:
  1. principal.active
  2. acl.tenant_id == principal.tenant_id            (hard tenant boundary)
  3. principal.user_id not in acl.deny_users         (explicit deny always wins)
  4. principal.clearance >= acl.classification       (mandatory clearance, even for allow-listed users)
  5. at least one grant:  "*" in allow_groups | groups ∩ allow_groups | roles ∩ allow_roles | user in allow_users
Admin/auditor roles grant management/audit rights, never read access (unless the role is in allow_roles).
"""

from __future__ import annotations

from warden.core.models import ALL_MEMBERS, AccessDecision, Acl, Principal

POLICY_VERSION = "p1"


def evaluate(principal: Principal, acl: Acl) -> AccessDecision:
    if not principal.active:
        return AccessDecision(allowed=False, reason="inactive_user")
    if acl.tenant_id != principal.tenant_id:
        return AccessDecision(allowed=False, reason="tenant_mismatch")
    if principal.user_id in acl.deny_users:
        return AccessDecision(allowed=False, reason="explicit_deny")
    if principal.clearance < acl.classification:
        return AccessDecision(allowed=False, reason="insufficient_clearance")
    if ALL_MEMBERS in acl.allow_groups:
        return AccessDecision(allowed=True, reason="all_members")
    groups = sorted(principal.groups & acl.allow_groups)
    if groups:
        return AccessDecision(allowed=True, reason="group", detail=groups[0])
    roles = sorted(principal.roles & acl.allow_roles)
    if roles:
        return AccessDecision(allowed=True, reason="role", detail=roles[0])
    if principal.user_id in acl.allow_users:
        return AccessDecision(allowed=True, reason="user", detail=principal.user_id)
    return AccessDecision(allowed=False, reason="no_grant")


def can_read(principal: Principal, acl: Acl) -> bool:
    return evaluate(principal, acl).allowed
