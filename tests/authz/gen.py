"""Random principals / ACLs shared by the hypothesis tests and the real-Qdrant equivalence test.

The vocabularies are deliberately small so random draws collide often (a principal's group/role/user appears in
an ACL's allow or deny list), which is where compiler bugs would hide.
"""

from __future__ import annotations

import random

from hypothesis import strategies as st

from warden.core.models import ALL_MEMBERS, Acl, Principal

TENANTS = ["acme", "globex", "initech"]
GROUPS = ["eng", "hr", "fin", "ops", "contractors", "it"]
ROLES = ["employee", "manager", "admin", "auditor", "contractor", "engineer"]
USERS = [f"{t}.u{i}" for t in TENANTS for i in range(4)] + ["shared.u0"]


# --------------------------------------------------------------------------- hypothesis
def principals(*, active: bool | None = None) -> st.SearchStrategy[Principal]:
    return st.builds(
        lambda t, u, r, g, c, a: Principal(
            user_id=u, tenant_id=t, roles=frozenset(r), groups=frozenset(g), clearance=c, active=a
        ),
        st.sampled_from(TENANTS),
        st.sampled_from(USERS),
        st.sets(st.sampled_from(ROLES), max_size=3),
        st.sets(st.sampled_from(GROUPS), max_size=3),
        st.integers(0, 3),
        st.booleans() if active is None else st.just(active),
    )


def acls() -> st.SearchStrategy[Acl]:
    return st.builds(
        lambda t, c, ag, ar, au, du: Acl(
            tenant_id=t,
            classification=c,
            allow_groups=frozenset(ag),
            allow_roles=frozenset(ar),
            allow_users=frozenset(au),
            deny_users=frozenset(du),
        ),
        st.sampled_from(TENANTS),
        st.integers(0, 3),
        st.sets(st.sampled_from([*GROUPS, ALL_MEMBERS]), max_size=3),
        st.sets(st.sampled_from(ROLES), max_size=3),
        st.sets(st.sampled_from(USERS), max_size=3),
        st.sets(st.sampled_from(USERS), max_size=2),
    )


# --------------------------------------------------------------------------- seeded random (integration)
def _subset(rng: random.Random, pool: list[str], k_max: int) -> frozenset[str]:
    return frozenset(rng.sample(pool, rng.randint(0, min(k_max, len(pool)))))


def random_acl(rng: random.Random) -> Acl:
    tenant = rng.choice(TENANTS)
    local_users = [u for u in USERS if u.startswith(tenant + ".")]
    user_pool = local_users + ["shared.u0"]
    groups = set(_subset(rng, GROUPS, 3))
    if rng.random() < 0.15:
        groups.add(ALL_MEMBERS)
    return Acl(
        tenant_id=tenant,
        classification=rng.randint(0, 3),
        allow_groups=frozenset(groups),
        allow_roles=_subset(rng, ROLES, 2),
        allow_users=_subset(rng, user_pool, 2),
        deny_users=_subset(rng, user_pool, 2) if rng.random() < 0.4 else frozenset(),
    )


def random_principal(rng: random.Random) -> Principal:
    tenant = rng.choice(TENANTS)
    # Mostly local users, sometimes a user id that belongs to another tenant (must still be tenant-bounded).
    pool = [u for u in USERS if u.startswith(tenant + ".")] if rng.random() < 0.85 else USERS
    return Principal(
        user_id=rng.choice(pool),
        tenant_id=tenant,
        roles=_subset(rng, ROLES, 3),
        groups=_subset(rng, GROUPS, 3),
        clearance=rng.randint(0, 3),
        active=True,
    )


def edge_principals() -> list[Principal]:
    """Corner cases that random draws might miss."""
    out = []
    for t in TENANTS:
        for c in (0, 3):
            out.append(Principal(user_id=f"{t}.u0", tenant_id=t, clearance=c))  # no roles, no groups
            out.append(
                Principal(
                    user_id=f"{t}.u1",
                    tenant_id=t,
                    roles=frozenset(ROLES),
                    groups=frozenset(GROUPS),
                    clearance=c,
                )
            )
        out.append(Principal(user_id="nobody.x", tenant_id=t, clearance=3))  # in no list at all
        out.append(Principal(user_id="shared.u0", tenant_id=t, clearance=2, groups=frozenset({"eng"})))
    return out


def edge_acls() -> list[Acl]:
    out = []
    for t in TENANTS:
        out += [
            Acl(tenant_id=t, classification=0),  # no grant at all → nobody
            Acl(tenant_id=t, classification=0, allow_groups=frozenset({ALL_MEMBERS})),
            Acl(tenant_id=t, classification=3, allow_groups=frozenset({ALL_MEMBERS})),
            Acl(
                tenant_id=t,
                classification=0,
                allow_groups=frozenset({ALL_MEMBERS}),
                deny_users=frozenset({f"{t}.u0", f"{t}.u1"}),
            ),
            Acl(  # allow-listed AND denied → deny wins
                tenant_id=t,
                classification=0,
                allow_users=frozenset({f"{t}.u1"}),
                deny_users=frozenset({f"{t}.u1"}),
            ),
            Acl(tenant_id=t, classification=2, allow_users=frozenset({f"{t}.u0"})),  # MAC applies to users
            Acl(tenant_id=t, classification=1, allow_roles=frozenset({"admin"})),
            Acl(tenant_id=t, classification=0, deny_users=frozenset({"shared.u0"})),  # deny only, no grant
        ]
    return out
