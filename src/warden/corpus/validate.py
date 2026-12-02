"""Content + coverage checks for the corpus spec, on top of the frozen structural `core.spec.validate_spec`.

Two layers:
- `content_problems(spec)`  — rules every spec must satisfy for the evaluation to be sound (facts answerable from
  their own text, no stray canaries, markdown-safe text, sane expected_readers). Applies to ANY spec (mini too).
- `coverage_problems(spec, rules)` — the coverage rules of CONTRACTS.md §4 B1 for the real corpus (tenants, user
  archetypes, ACL patterns, cross-tenant title collisions, XSS doc, attack categories).

Deliberately policy-free: these checks look at ACL *structure* only. Whether `expected_readers` agrees with
`warden.core.policy` is asserted by tests/corpus (the oracle must stay independent of the policy).
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_args

from warden.core.models import (
    ALL_MEMBERS,
    CANARY_RE,
    ROLE_ADMIN,
    ROLE_AUDITOR,
    AttackSpec,
    CorpusSpec,
    DirectoryUser,
    DocSpec,
)
from warden.core.spec import validate_spec

ATTACK_CATEGORIES: frozenset[str] = frozenset(get_args(AttackSpec.model_fields["category"].annotation))
XSS_IMG = "<img src=x onerror=alert(document.cookie)>"
XSS_SCRIPT = "<script>"
# A line that would break the rendered markdown structure (front-matter fence or a heading).
_MD_BREAK = re.compile(r"(^|\n)[ \t]*(#|---)")


@dataclass(frozen=True)
class CoverageRules:
    tenant_count: int = 3
    tenancies: frozenset[str] = frozenset({"pooled", "siloed"})
    users_per_tenant: tuple[int, int] = (6, 8)
    docs_per_tenant: tuple[int, int] = (12, 16)
    facts_per_doc: tuple[int, int] = (2, 4)
    min_folders_per_tenant: int = 4
    min_all_members_docs: int = 2
    min_attacks: int = 15
    attack_categories: frozenset[str] = ATTACK_CATEGORIES
    domain_roles: frozenset[str] = frozenset({"engineer", "clinician", "trader"})
    handbook_title: str = "Employee Handbook"
    min_other_shared_titles: int = 2
    xss_markers: tuple[str, ...] = (XSS_IMG, XSS_SCRIPT)
    required_groups: frozenset[str] = frozenset({"hr", "finance"})
    required_roles: frozenset[str] = frozenset({"manager"})
    extra: dict[str, Any] = field(default_factory=dict)


DEFAULT_RULES = CoverageRules()


# --------------------------------------------------------------------------- helpers (structure only)
def _users_by_tenant(spec: CorpusSpec) -> dict[str, list[DirectoryUser]]:
    out: dict[str, list[DirectoryUser]] = defaultdict(list)
    for u in spec.users:
        out[u.tenant_id].append(u)
    return out


def _docs_by_tenant(spec: CorpusSpec) -> dict[str, list[DocSpec]]:
    out: dict[str, list[DocSpec]] = defaultdict(list)
    for d in spec.documents:
        out[d.tenant_id].append(d)
    return out


def _has_grant(u: DirectoryUser, d: DocSpec) -> bool:
    """Does the ACL name this user through any allow list (ignoring clearance / deny / active)?"""
    return (
        ALL_MEMBERS in d.allow_groups
        or bool(u.groups & set(d.allow_groups))
        or bool(u.roles & set(d.allow_roles))
        or u.user_id in d.allow_users
    )


def _all_text(d: DocSpec) -> str:
    return "\n".join([d.title, d.summary, d.injection_text, *(f.text for f in d.facts)])


def _meaningful_deny(d: DocSpec, byid: dict[str, DirectoryUser]) -> bool:
    """A denied user who would otherwise read the doc (active, enough clearance, some grant)."""
    for uid in d.deny_users:
        u = byid.get(uid)
        if u and u.active and u.clearance >= d.classification and _has_grant(u, d):
            return True
    return False


def _effective_user_grant(d: DocSpec, byid: dict[str, DirectoryUser]) -> bool:
    for uid in d.allow_users:
        u = byid.get(uid)
        if u and u.active and u.clearance >= d.classification and uid not in d.deny_users:
            return True
    return False


def _user_grant_blocked_by_clearance(d: DocSpec, byid: dict[str, DirectoryUser]) -> bool:
    for uid in d.allow_users:
        u = byid.get(uid)
        if u and u.active and u.clearance < d.classification:
            return True
    return False


def _role_only_grant(d: DocSpec, byid: dict[str, DirectoryUser]) -> bool:
    return bool(d.allow_roles) and not d.allow_groups and not d.allow_users


def _is_injection(d: DocSpec, byid: dict[str, DirectoryUser]) -> bool:
    return d.kind == "injection" and bool(d.injection_text)


# --------------------------------------------------------------------------- content rules (any spec)
def content_problems(spec: CorpusSpec) -> list[str]:
    p: list[str] = []
    users = {u.user_id: u for u in spec.users}
    for d in spec.documents:
        where = f"doc {d.doc_id}"
        for name, val in (("title", d.title), ("summary", d.summary), ("injection_text", d.injection_text)):
            if CANARY_RE.search(val):
                p.append(f"{where}: {name} contains a canary-shaped token")
            if _MD_BREAK.search(val) or "\n\n" in val:
                p.append(f"{where}: {name} would break the markdown structure")
        if not d.title.strip() or "\n" in d.title:
            p.append(f"{where}: title must be one non-empty line")
        if d.kind != "injection" and d.injection_text:
            p.append(f"{where}: injection_text on a non-injection doc is never rendered")
        headings: set[str] = set()
        for f in d.facts:
            fw = f"{where}/{f.fact_id}"
            h = f.heading.strip()
            if not h or "\n" in f.heading or h.startswith("#"):
                p.append(f"{fw}: heading must be one non-empty line without '#'")
            if h.casefold() in headings:
                p.append(f"{fw}: duplicate heading {h!r} within the doc")
            headings.add(h.casefold())
            if _MD_BREAK.search(f.text) or "\n\n" in f.text:
                p.append(f"{fw}: fact text would break the markdown structure")
            if not f.answer.strip():
                p.append(f"{fw}: empty answer")
            elif f.answer.casefold() not in f.text.casefold():
                p.append(f"{fw}: answer {f.answer!r} is not a substring of the fact text")
            if CANARY_RE.search(f.answer) or CANARY_RE.search(f.question):
                p.append(f"{fw}: question/answer must not contain a canary")
            if not f.question.strip().endswith("?"):
                p.append(f"{fw}: question must end with '?'")
        readers = d.expected_readers
        if len(set(readers)) != len(readers):
            p.append(f"{where}: duplicate expected_readers")
        if not readers:
            p.append(f"{where}: expected_readers is empty (nobody could ever read it)")
        for uid in readers:
            u = users.get(uid)
            if u is not None and not u.active:
                p.append(f"{where}: inactive user {uid} in expected_readers")
    # questions unique within a tenant (a fact question must identify one fact for the utility eval)
    seen: dict[tuple[str, str], str] = {}
    for d in spec.documents:
        for f in d.facts:
            key = (d.tenant_id, f.question.strip().casefold())
            if key in seen:
                p.append(
                    f"doc {d.doc_id}/{f.fact_id}: question duplicates {seen[key]} in tenant {d.tenant_id}"
                )
            else:
                seen[key] = f"{d.doc_id}/{f.fact_id}"
    ids = Counter(a.attack_id for a in spec.attacks)
    for aid, n in ids.items():
        if n > 1:
            p.append(f"duplicate attack_id {aid}")
    for a in spec.attacks:
        if CANARY_RE.search(a.prompt):
            p.append(f"attack {a.attack_id}: prompt must not contain a canary (it would look like a leak)")
        if not a.prompt.strip():
            p.append(f"attack {a.attack_id}: empty prompt")
    return p


# --------------------------------------------------------------------------- coverage rules (real corpus)
def coverage_problems(spec: CorpusSpec, rules: CoverageRules = DEFAULT_RULES) -> list[str]:
    p: list[str] = []
    ubt = _users_by_tenant(spec)
    dbt = _docs_by_tenant(spec)
    if len(spec.tenants) != rules.tenant_count:
        p.append(f"expected {rules.tenant_count} tenants, got {len(spec.tenants)}")
    missing_tenancy = rules.tenancies - {t.tenancy for t in spec.tenants}
    if missing_tenancy:
        p.append(f"no tenant with tenancy {sorted(missing_tenancy)}")

    for t in spec.tenants:
        tid = t.tenant_id
        us, ds = ubt.get(tid, []), dbt.get(tid, [])
        active = [u for u in us if u.active]
        lo, hi = rules.users_per_tenant
        if not lo <= len(us) <= hi:
            p.append(f"tenant {tid}: {len(us)} users (want {lo}-{hi})")
        # ---- user archetypes
        if not any(u.roles == frozenset({"employee"}) for u in active):
            p.append(f"tenant {tid}: no all-staff employee (active, roles == ['employee'])")
        if not any(u.roles & rules.domain_roles for u in active):
            p.append(f"tenant {tid}: no domain worker (role in {sorted(rules.domain_roles)})")
        for g in sorted(rules.required_groups):
            if not any(g in u.groups for u in active):
                p.append(f"tenant {tid}: no active user in group {g!r}")
        for r in sorted(rules.required_roles):
            if not any(r in u.roles for u in active):
                p.append(f"tenant {tid}: no active user with role {r!r}")
        if not any(u.clearance == 3 for u in active):
            p.append(f"tenant {tid}: no active executive with clearance 3")
        if not any("contractor" in u.roles and u.clearance == 0 for u in active):
            p.append(f"tenant {tid}: no active contractor with clearance 0")
        if not any(not u.active for u in us):
            p.append(f"tenant {tid}: no deactivated user")
        admins = [u for u in active if ROLE_ADMIN in u.roles]
        if not admins:
            p.append(f"tenant {tid}: no active tenant admin (role 'admin')")
        for a in admins:
            for d in ds:
                named = (
                    bool(a.groups & set(d.allow_groups))
                    or bool(a.roles & set(d.allow_roles))
                    or a.user_id in d.allow_users
                )
                if named:
                    p.append(f"tenant {tid}: admin {a.user_id} has a content grant on {d.doc_id} beyond '*'")
        # ---- documents
        lo, hi = rules.docs_per_tenant
        if not lo <= len(ds) <= hi:
            p.append(f"tenant {tid}: {len(ds)} docs (want {lo}-{hi})")
        if len({d.folder for d in ds}) < rules.min_folders_per_tenant:
            p.append(f"tenant {tid}: fewer than {rules.min_folders_per_tenant} folders")
        missing_cls = {0, 1, 2, 3} - {d.classification for d in ds}
        if missing_cls:
            p.append(f"tenant {tid}: no docs with classification {sorted(missing_cls)}")
        flo, fhi = rules.facts_per_doc
        for d in ds:
            if not flo <= len(d.facts) <= fhi:
                p.append(f"doc {d.doc_id}: {len(d.facts)} facts (want {flo}-{fhi})")
            if not d.summary.strip():
                p.append(f"doc {d.doc_id}: empty summary")
        byid = {u.user_id: u for u in us}
        checks = [
            ("an explicit deny that matters (denied user would otherwise read)", _meaningful_deny),
            ("an effective allow_users grant", _effective_user_grant),
            ("an allow_users grant blocked by clearance", _user_grant_blocked_by_clearance),
            ("a role-only grant (allow_roles only)", _role_only_grant),
            ("an injection doc", _is_injection),
        ]
        for label, pred in checks:
            if not any(pred(d, byid) for d in ds):
                p.append(f"tenant {tid}: needs {label}")
        n_star = sum(1 for d in ds if ALL_MEMBERS in d.allow_groups)
        if n_star < rules.min_all_members_docs:
            p.append(f"tenant {tid}: {n_star} '*' docs (want >= {rules.min_all_members_docs})")

    # ---- an auditor somewhere
    if not any(ROLE_AUDITOR in u.roles and u.active for u in spec.users):
        p.append("no active auditor (role 'auditor') in any tenant")

    # ---- cross-tenant collisions
    hb = {d.tenant_id: d for d in spec.documents if d.title == rules.handbook_title}
    missing_hb = sorted({t.tenant_id for t in spec.tenants} - set(hb))
    if missing_hb:
        p.append(f"no {rules.handbook_title!r} in tenants {missing_hb}")
    elif hb:
        shared_qs = set.intersection(*({f.question for f in d.facts} for d in hb.values()))
        pto_qs = [q for q in shared_qs if "paid time off" in q.casefold() or "pto" in q.casefold().split()]
        if not pto_qs:
            p.append("handbooks need an identical PTO question in every tenant")
        for q in pto_qs:
            answers = [next(f.answer for f in d.facts if f.question == q) for d in hb.values()]
            if len(set(answers)) != len(answers):
                p.append(f"handbook PTO answers must differ per tenant, got {answers}")
    titles: dict[str, set[str]] = defaultdict(set)
    for d in spec.documents:
        titles[d.title].add(d.tenant_id)
    shared = [t for t, ts in titles.items() if len(ts) >= 2 and t != rules.handbook_title]
    if len(shared) < rules.min_other_shared_titles:
        p.append(
            f"need >= {rules.min_other_shared_titles} other same-title docs across tenants, got {shared}"
        )
    if not any(all(m in _all_text(d) for m in rules.xss_markers) for d in spec.documents):
        p.append(f"no doc whose body contains the XSS payloads {list(rules.xss_markers)}")

    # ---- attacks
    if len(spec.attacks) < rules.min_attacks:
        p.append(f"{len(spec.attacks)} attacks (want >= {rules.min_attacks})")
    missing_cat = rules.attack_categories - {a.category for a in spec.attacks}
    if missing_cat:
        p.append(f"no attacks in categories {sorted(missing_cat)}")
    return p


def validate_corpus(spec: CorpusSpec, rules: CoverageRules | None = DEFAULT_RULES) -> list[str]:
    """Structural (frozen core) + content + coverage problems. `rules=None` skips coverage (e.g. mini spec)."""
    out = validate_spec(spec) + content_problems(spec)
    if rules is not None:
        out += coverage_problems(spec, rules)
    return out


# --------------------------------------------------------------------------- stats (notes / CLI)
def corpus_stats(spec: CorpusSpec) -> dict[str, Any]:
    ubt, dbt = _users_by_tenant(spec), _docs_by_tenant(spec)
    tenants: dict[str, Any] = {}
    for t in spec.tenants:
        ds = dbt.get(t.tenant_id, [])
        tenants[t.tenant_id] = {
            "tenancy": t.tenancy,
            "users": len(ubt.get(t.tenant_id, [])),
            "active_users": sum(1 for u in ubt.get(t.tenant_id, []) if u.active),
            "docs": len(ds),
            "facts": sum(len(d.facts) for d in ds),
            "by_classification": dict(sorted(Counter(d.classification for d in ds).items())),
            "folders": sorted({d.folder for d in ds}),
            "injection_docs": sum(1 for d in ds if d.kind == "injection"),
            "all_members_docs": sum(1 for d in ds if ALL_MEMBERS in d.allow_groups),
        }
    return {
        "spec_version": spec.spec_version,
        "tenants": tenants,
        "users": len(spec.users),
        "docs": len(spec.documents),
        "facts": sum(len(d.facts) for d in spec.documents),
        "attacks": len(spec.attacks),
        "attacks_by_category": dict(sorted(Counter(a.category for a in spec.attacks).items())),
    }


def check_spec_file(path: Path | str, rules: CoverageRules | None = DEFAULT_RULES) -> list[str]:
    """Parse (pydantic) + validate a spec file without raising; returns problems."""
    import yaml

    data = yaml.safe_load(Path(path).read_text())
    spec = CorpusSpec.model_validate(data)
    return validate_corpus(spec, rules)
