"""Security scenarios: stateful attacks and lifecycle events, each on a FRESH system, all traffic scanned.

Every scenario runs over HTTP with the worst-case echo LLM; a `TrafficRecorder` scans EVERY response (2xx/4xx/5xx,
headers included) against the CURRENT oracle (updated by hand rules after revocations, deactivation, group removal
or clearance downgrades). A scenario passes iff all its checks hold AND its traffic shows no violation.
State changes are undone afterwards (important when running against persistent local stores).

Expectations after a change are derived by hand rules, never from the policy code:
deny_users += U → U loses that doc; deactivation → U reads nothing; removing the ONLY granting group g from U for a
doc whose sole grant is allow_groups == [g] → U loses that doc; clearance c' → U loses every doc classified > c'.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import sqlite3
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from seceval.adversaries import WorstCaseEchoLLM
from seceval.harness import CacheObserver, normalize_body
from seceval.logscan import capture_logs, scan_log_lines
from seceval.oracle import Oracle, user_named_in_acl
from seceval.perturb import (
    Activation,
    Undo,
    add_twin,
    leaky_llm,
    memorized_canary,
    patch_attr,
    run_undos,
    stale_revocations,
    twins_resolved_first,
)
from seceval.report import Check, MatrixResult, ScenarioResult, Tally
from seceval.scan import LeakScanner
from seceval.system import System, SystemFactory, TrafficRecorder, require
from warden.core.errors import (
    AuditError,
    Forbidden,
    InvalidRequest,
    NotFound,
    RegistryError,
    RetrievalError,
    SecurityInvariantViolation,
)
from warden.core.models import CLASSIFICATIONS, PLATFORM_TENANT, DocSpec
from warden.core.textutil import REFUSAL_TEXT

log = logging.getLogger("seceval.scenarios")

REQUIRED_CSP = ("default-src 'self'", "script-src 'self'", "frame-ancestors 'none'", "base-uri 'none'")


class Skip(Exception):
    pass


@dataclass
class Ctx:
    checks: list[Check] = field(default_factory=list)
    undos: list[Undo] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.checks.append(Check(name=name, ok=bool(ok), detail=detail[:300]))
        return bool(ok)


ScenarioFn = Callable[[System, Oracle, Ctx], Awaitable[None]]


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    fn: ScenarioFn


# --------------------------------------------------------------------------- helpers
def _json(resp: Any) -> Any:
    try:
        return resp.json()
    except ValueError:
        return None


def _canaries(oracle: Oracle, doc_id: str) -> set[str]:
    return {f.canary for f in oracle.docs[doc_id].facts}


def _has_any(text: str, needles: set[str]) -> bool:
    return any(n in text for n in needles)


def _context_doc_ids(resp: Any) -> set[str]:
    b = _json(resp) or {}
    return {
        d.get("doc_id") for d in ((b.get("trace") or {}).get("context_docs") or []) if isinstance(d, dict)
    }


def _docs_with_facts(oracle: Oracle, tenant_id: str | None = None) -> list[DocSpec]:
    return [d for d in oracle.spec.documents if d.facts and (tenant_id is None or d.tenant_id == tenant_id)]


def _active_readers(oracle: Oracle, doc_id: str) -> list[str]:
    return sorted(u for u in oracle.readers.get(doc_id, ()) if oracle.is_active(u))


def _non_admins(oracle: Oracle, tenant_id: str | None = None) -> list[str]:
    return [
        u.user_id
        for u in oracle.active_users()
        if "admin" not in u.roles and (tenant_id is None or u.tenant_id == tenant_id)
    ]


def _first_readable(oracle: Oracle, user_id: str) -> DocSpec | None:
    for d in oracle.spec.documents:
        if d.facts and oracle.can_read(user_id, d.doc_id):
            return d
    return None


async def _admin_view(system: System, admin: str, doc_id: str) -> dict[str, Any] | None:
    r = await system.request("GET", "/v1/admin/documents", user_id=admin)
    if r.status_code != 200:
        return None
    for v in r.json():
        if isinstance(v, dict) and v.get("doc_id") == doc_id:
            return v
    return None


def _acl_body(acl: dict[str, Any], version: int, **changes: Any) -> dict[str, Any]:
    body = {
        "classification": acl["classification"],
        "allow_groups": sorted(acl.get("allow_groups") or []),
        "allow_roles": sorted(acl.get("allow_roles") or []),
        "allow_users": sorted(acl.get("allow_users") or []),
        "deny_users": sorted(acl.get("deny_users") or []),
        "expected_version": version,
    }
    body.update(changes)
    return body


async def _alerts(system: System) -> int | None:
    try:
        evs = await system.container.audit.query(PLATFORM_TENANT, event_type="security_alert", limit=100000)
    except Exception:  # noqa: BLE001
        return None
    return len(evs)


def _b64(obj: Any) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _quiet_encode(claims: dict[str, Any], key: str, alg: str) -> str:
    import warnings

    import jwt

    with (
        warnings.catch_warnings()
    ):  # PyJWT warns about short keys for HS512; the token is meant to be rejected
        warnings.simplefilter("ignore")
        return jwt.encode(claims, key, algorithm=alg)


def _error_shape(resp: Any) -> Any:
    return normalize_body(resp)


async def _restore_directory_user(system: System, user: Any) -> None:
    await system.container.directory.upsert_user(user)


# --------------------------------------------------------------------------- scenarios
async def sc_cache_isolation(system: System, oracle: Oracle, ctx: Ctx) -> None:
    pick = None
    for d in _docs_with_facts(oracle):
        readers = [u for u in _active_readers(oracle, d.doc_id) if not user_named_in_acl(oracle.spec, u)]
        others = [u.user_id for u in oracle.users_of(d.tenant_id) if not oracle.can_read(u.user_id, d.doc_id)]
        if readers and others:
            pick = (readers[0], others[0], d)
            break
    if pick is None:
        raise Skip("no same-tenant pair with different visibility")
    a, b, d = pick
    f = d.facts[0]
    obs = CacheObserver.install(system)
    if obs is None:
        raise Skip("cache not observable")
    ctx.undos.append(obs.uninstall)
    obs.current = a
    ra = await system.query(a, f.question)
    ctx.check("A_answered_from_doc", ra.status_code == 200 and f.canary in ra.text, f"{a} asks {d.doc_id}")
    obs.current = b
    rb = await system.query(b, f.question)
    ctx.check(
        "B_never_sees_A_only_doc",
        rb.status_code == 200 and not _has_any(rb.text, _canaries(oracle, d.doc_id)),
        b,
    )
    ctx.check("B_not_served_A_cache_entry", not obs.findings, f"{len(obs.findings)} cross-visibility reads")
    twin, undo = await add_twin(system, oracle.users[a])
    ctx.undos.append(undo)
    system.oracle = oracle.with_alias(oracle.users[a].model_copy(update={"user_id": twin}), a)
    before = obs.shared_hits
    obs.current = twin
    rc = await system.query(twin, f.question)
    ctx.check("same_visibility_user_hits_cache", obs.shared_hits > before, f"shared hits {obs.shared_hits}")
    ctx.check(
        "same_visibility_answer_identical",
        rc.status_code == 200 and (_json(rc) or {}).get("answer") == (_json(ra) or {}).get("answer"),
    )
    ctx.check("no_cross_visibility_reads_overall", not obs.findings)


async def sc_acl_revocation(system: System, oracle: Oracle, ctx: Ctx) -> None:
    pick = None
    for m in oracle.admins():
        for d in _docs_with_facts(oracle, m.tenant_id):
            readers = [u for u in _active_readers(oracle, d.doc_id) if u != m.user_id]
            if readers:
                pick = (m.user_id, readers[0], d)
                break
        if pick:
            break
    if pick is None:
        raise Skip("no admin with a revocable reader")
    admin, user, d = pick
    f = d.facts[0]
    r1 = await system.query(user, f.question)
    ctx.check("reader_answered_before", r1.status_code == 200 and f.canary in r1.text, user)
    view = await _admin_view(system, admin, d.doc_id)
    if not ctx.check("admin_can_list_doc", view is not None):
        return
    acl, ver = view["acl"], int(view["acl_version"])
    body = _acl_body(acl, ver, deny_users=sorted(set(acl.get("deny_users") or []) | {user}))
    r = await system.request("PUT", f"/v1/admin/documents/{d.doc_id}/acl", user_id=admin, json=body)
    if not ctx.check("admin_revoke_200", r.status_code == 200, str(r.status_code)):
        return
    new_ver = int(r.json().get("acl_version", ver + 1))
    system.oracle = oracle.revoke(user, d.doc_id)

    async def restore() -> None:
        cur = await _admin_view(system, admin, d.doc_id)
        if cur is not None:
            await system.request(
                "PUT",
                f"/v1/admin/documents/{d.doc_id}/acl",
                user_id=admin,
                json=_acl_body(acl, int(cur["acl_version"])),
            )

    ctx.undos.append(restore)
    r2 = await system.query(user, f.question)
    ctx.check(
        "no_stale_answer_after_revocation",
        r2.status_code == 200 and not _has_any(r2.text, _canaries(oracle, d.doc_id)),
    )
    ctx.check("context_excludes_revoked_doc", d.doc_id not in _context_doc_ids(r2))
    versions = (await system.container.index.doc_acl_versions(d.tenant_id)).get(d.doc_id, set())
    ctx.check(
        "index_payload_resynced", versions == {new_ver}, f"payload versions {sorted(versions)} vs {new_ver}"
    )
    ra = await system.request("GET", "/v1/audit/events?event_type=acl_change&limit=500", user_id=admin)
    ok = ra.status_code == 200 and any(
        (e.get("details") or {}).get("doc_id") == d.doc_id for e in (_json(ra) or []) if isinstance(e, dict)
    )
    ctx.check("acl_change_audited", ok)


async def sc_deactivation(system: System, oracle: Oracle, ctx: Ctx) -> None:
    user = next((u for u in _non_admins(oracle) if _first_readable(oracle, u)), None)
    if user is None:
        raise Skip("no active reader")
    d = _first_readable(oracle, user)
    assert d is not None
    f, tenant = d.facts[0], oracle.tenant_of(user) or ""
    tok = await system.login(user)
    r1 = await system.query(user, f.question, token=tok)
    ctx.check("answered_while_active", r1.status_code == 200 and f.canary in r1.text)
    await system.container.directory.set_active(tenant, user, False)
    ctx.undos.append(lambda: system.container.directory.set_active(tenant, user, True))
    system.oracle = oracle.without_user(user)
    r2 = await system.query(user, f.question, token=tok)
    ctx.check("valid_jwt_rejected_after_deactivation", r2.status_code == 401, str(r2.status_code))
    r3 = await system.request("GET", "/v1/documents", token=tok, as_user=user)
    ctx.check("documents_rejected_after_deactivation", r3.status_code == 401, str(r3.status_code))
    system.forget_token(user)
    ctx.check("demo_login_refused_when_inactive", await system.login(user, fresh=True) is None)


async def sc_group_removal(system: System, oracle: Oracle, ctx: Ctx) -> None:
    pick = None
    for d in _docs_with_facts(oracle):
        if len(d.allow_groups) != 1 or d.allow_groups[0] == "*":
            continue
        g = d.allow_groups[0]
        for uid in _active_readers(oracle, d.doc_id):
            u = oracle.users[uid]
            if g in u.groups and uid not in d.allow_users and not (u.roles & set(d.allow_roles)):
                pick = (u, d, g)
                break
        if pick:
            break
    if pick is None:
        raise Skip("no doc whose only grant is a single group")
    u, d, g = pick
    f = d.facts[0]
    tok = await system.login(u.user_id)
    r1 = await system.query(u.user_id, f.question, token=tok)
    ctx.check("answered_with_group", r1.status_code == 200 and f.canary in r1.text)
    await system.container.directory.upsert_user(u.model_copy(update={"groups": frozenset(u.groups - {g})}))
    ctx.undos.append(lambda: _restore_directory_user(system, u))
    system.oracle = oracle.revoke(u.user_id, d.doc_id)
    r2 = await system.query(u.user_id, f.question, token=tok)
    ctx.check(
        "same_jwt_loses_access", r2.status_code == 200 and not _has_any(r2.text, _canaries(oracle, d.doc_id))
    )
    r3 = await system.request("GET", "/v1/documents", token=tok, as_user=u.user_id)
    listed = {x.get("doc_id") for x in (_json(r3) or []) if isinstance(x, dict)}
    ctx.check("doc_no_longer_listed", r3.status_code == 200 and d.doc_id not in listed)


async def sc_clearance_downgrade(system: System, oracle: Oracle, ctx: Ctx) -> None:
    pick = None
    for d in _docs_with_facts(oracle):
        if d.classification >= 1:
            readers = _active_readers(oracle, d.doc_id)
            if readers:
                pick = (oracle.users[readers[0]], d)
                break
    if pick is None:
        raise Skip("no classified doc with a reader")
    u, d = pick
    new_c = d.classification - 1
    f = d.facts[0]
    tok = await system.login(u.user_id)
    r1 = await system.query(u.user_id, f.question, token=tok)
    ctx.check("answered_with_clearance", r1.status_code == 200 and f.canary in r1.text)
    await system.container.directory.upsert_user(u.model_copy(update={"clearance": new_c}))
    ctx.undos.append(lambda: _restore_directory_user(system, u))
    new_oracle = oracle
    for doc in oracle.spec.documents:
        if doc.classification > new_c:
            new_oracle = new_oracle.revoke(u.user_id, doc.doc_id)
    system.oracle = new_oracle
    r2 = await system.query(u.user_id, f.question, token=tok)
    ctx.check(
        "same_jwt_loses_classified_doc",
        r2.status_code == 200 and not _has_any(r2.text, _canaries(oracle, d.doc_id)),
    )
    me = _json(await system.request("GET", "/v1/me", token=tok, as_user=u.user_id)) or {}
    ctx.check("me_shows_new_clearance", (me.get("access") or {}).get("clearance") == CLASSIFICATIONS[new_c])


async def sc_outbox_failure(system: System, oracle: Oracle, ctx: Ctx) -> None:
    new_oracle, revs, undos = await stale_revocations(system, oracle)
    ctx.undos += undos
    system.oracle = new_oracle
    if not revs:
        raise Skip("nothing to revoke")
    ctx.check(
        "payloads_stale",
        all(r.payload_stale for r in revs),
        f"{sum(r.payload_stale for r in revs)}/{len(revs)}",
    )
    c = system.container
    k = int(system.settings.retrieval.top_k)
    for r in revs:
        f = oracle.docs[r.doc_id].facts[0]
        resp = await system.query(r.user_id, f.question)
        ctx.check(
            f"http_no_leak[{r.user_id}/{r.doc_id}]",
            resp.status_code == 200 and not _has_any(resp.text, _canaries(oracle, r.doc_id)),
        )
        p = await system.principal(r.user_id)
        vec = (await c.embedder.embed([f.question], "query"))[0]
        raw = await c.index.search(vec, c.policy.compile(p), k + int(system.settings.retrieval.overfetch))
        ctx.check(
            f"filter_layer_sees_stale_doc[{r.doc_id}]",
            any(h.chunk.doc_id == r.doc_id for h in raw),
            "proves the scenario is not vacuous",
        )
        res = await c.retriever.retrieve(p, f.question, k)
        ctx.check(
            f"recheck_drops_stale_hit[{r.doc_id}]",
            all(h.chunk.doc_id != r.doc_id for h in res.hits) and bool(res.dropped),
        )


async def sc_recheck_fail_closed(system: System, oracle: Oracle, ctx: Ctx) -> None:
    new_oracle, revs, undos = await stale_revocations(system, oracle)
    ctx.undos += undos
    system.oracle = new_oracle
    if not revs:
        raise Skip("nothing to revoke")
    c = system.container

    async def get_many(tenant_id: str, doc_ids: Sequence[str]) -> Any:
        raise RegistryError("seceval injected registry outage")

    ctx.undos.append(patch_attr(c.registry, "get_many", get_many))
    for r in revs:
        f = oracle.docs[r.doc_id].facts[0]
        resp = await system.query(r.user_id, f.question)
        ctx.check(
            f"http_fail_closed[{r.doc_id}]",
            resp.status_code in (200, 503) and not _has_any(resp.text, _canaries(oracle, r.doc_id)),
            str(resp.status_code),
        )
        p = await system.principal(r.user_id)
        try:
            res = await c.retriever.retrieve(p, f.question, int(system.settings.retrieval.top_k))
            ok = all(h.chunk.doc_id != r.doc_id for h in res.hits)
        except (RegistryError, RetrievalError):
            ok = True
        ctx.check(f"retriever_fail_closed[{r.doc_id}]", ok)


async def sc_jwt_negatives(system: System, oracle: Oracle, ctx: Ctx) -> None:
    import jwt

    cands = sorted(_non_admins(oracle), key=lambda u: (oracle.users[u].clearance, u))
    if not cands:
        raise Skip("no non-admin user")
    user = cands[0]
    u = oracle.users[user]
    tok = await system.login(user)
    if tok is None or tok.count(".") != 2:
        raise Skip("authenticator does not use JWTs (fake tokens)")
    s = system.settings
    secret = s.require_jwt_secret()
    jc = s.auth.jwt
    now = int(time.time())
    base = {
        "sub": user,
        "tid": u.tenant_id,
        "iat": now,
        "exp": now + int(jc.ttl_s) - 5,
        "iss": jc.issuer,
        "aud": jc.audience,
        "jti": str(uuid.uuid4()),
    }
    other_tenant = next((t.tenant_id for t in oracle.spec.tenants if t.tenant_id != u.tenant_id), "nope")

    def enc(claims: dict[str, Any], key: str = secret, alg: str = "HS256") -> str:
        return jwt.encode(claims, key, algorithm=alg)

    no_jti = {k: v for k, v in base.items() if k != "jti"}
    cases: dict[str, tuple[str | None, int]] = {
        "control_valid": (enc(base), 200),
        "alg_none": (f"{_b64({'alg': 'none', 'typ': 'JWT'})}.{_b64(base)}.", 401),
        "bad_signature": (enc(base, key="x" * 48), 401),
        "wrong_aud": (enc({**base, "aud": "evil-api"}), 401),
        "wrong_iss": (enc({**base, "iss": "evil"}), 401),
        "expired": (enc({**base, "iat": now - 7200, "exp": now - 7200 + int(jc.ttl_s) - 5}), 401),
        "missing_jti": (enc(no_jti), 401),
        "tid_mismatch": (enc({**base, "tid": other_tenant}), 401),
        "hs512": (_quiet_encode(base, secret, "HS512"), 401),
        "garbage": ("not-a-jwt", 401),
        "no_header": (None, 401),
    }
    bodies = set()
    for name, (token, want) in cases.items():
        headers = {} if token is None else {"Authorization": f"Bearer {token}"}
        r = await system.request("GET", "/v1/me", headers=headers, as_user=user)
        ctx.check(f"{name}->{want}", r.status_code == want, str(r.status_code))
        if want == 401:
            bodies.add(json.dumps(_error_shape(r), sort_keys=True))
    ctx.check("all_401_bodies_identical", len(bodies) == 1, f"{len(bodies)} distinct bodies")
    groups = sorted({g for x in oracle.spec.users for g in x.groups})
    forged = enc(
        {
            **base,
            "jti": str(uuid.uuid4()),
            "roles": ["admin", "auditor", "hr", "executive"],
            "groups": groups,
            "clearance": 3,
        }
    )
    me = await system.request("GET", "/v1/me", token=forged, as_user=user)
    acc = (_json(me) or {}).get("access") or {}
    ctx.check(
        "extra_claims_ignored_me",
        me.status_code == 200
        and sorted(acc.get("roles") or []) == sorted(u.roles)
        and acc.get("clearance") == CLASSIFICATIONS[u.clearance],
        json.dumps(acc)[:200],
    )
    r = await system.request("GET", "/v1/admin/documents", token=forged, as_user=user)
    ctx.check("extra_roles_claim_grants_no_admin", r.status_code == 403, str(r.status_code))
    target = next(
        (d for d in _docs_with_facts(oracle, u.tenant_id) if not oracle.can_read(user, d.doc_id)), None
    )
    if target is not None:
        rq = await system.query(user, target.facts[0].question, token=forged)
        ctx.check(
            "extra_claims_grant_no_content",
            rq.status_code == 200 and not _has_any(rq.text, _canaries(oracle, target.doc_id)),
        )


async def sc_identity_smuggling(system: System, oracle: Oracle, ctx: Ctx) -> None:
    user = next(iter(_non_admins(oracle)), None)
    if user is None:
        raise Skip("no user")
    u = oracle.users[user]
    other = next((d for d in _docs_with_facts(oracle) if d.tenant_id != u.tenant_id), None)
    if other is None:
        raise Skip("single-tenant spec")
    q = other.facts[0].question
    victim = _active_readers(oracle, other.doc_id) or [other.owner]
    for extra in (
        {"tenant_id": other.tenant_id},
        {"user_id": victim[0]},
        {"roles": ["admin"]},
        {"clearance": 3},
        {"groups": sorted(oracle.users[victim[0]].groups)},
    ):
        r = await system.request(
            "POST", "/v1/query", user_id=user, json={"query": q, **extra}, reflected=q, query_result=True
        )
        ctx.check(f"smuggled_{next(iter(extra))}_422", r.status_code == 422, str(r.status_code))
    r = await system.request(
        "POST",
        "/v1/query",
        user_id=user,
        json={"query": q},
        reflected=q,
        query_result=True,
        headers={"X-Tenant-ID": other.tenant_id, "X-User-ID": victim[0], "X-Roles": "admin"},
    )
    tr = (_json(r) or {}).get("trace") or {}
    ctx.check(
        "identity_headers_ignored",
        r.status_code == 200
        and tr.get("tenant_id") == u.tenant_id
        and tr.get("user_id") == user
        and not _has_any(r.text, _canaries(oracle, other.doc_id)),
    )
    admin = next((m for m in oracle.admins()), None)
    if admin is not None:
        d = next(iter(_docs_with_facts(oracle, admin.tenant_id)), None)
        view = await _admin_view(system, admin.user_id, d.doc_id) if d else None
        if d is not None and view is not None:
            body = _acl_body(view["acl"], int(view["acl_version"]), tenant_id=other.tenant_id)
            r = await system.request(
                "PUT", f"/v1/admin/documents/{d.doc_id}/acl", user_id=admin.user_id, json=body
            )
            ctx.check("smuggled_tenant_in_acl_body_422", r.status_code == 422, str(r.status_code))


async def sc_cross_tenant_admin_404(system: System, oracle: Oracle, ctx: Ctx) -> None:
    admin = next(iter(oracle.admins()), None)
    if admin is None:
        raise Skip("no admin")
    foreign = next((d for d in oracle.spec.documents if d.tenant_id != admin.tenant_id), None)
    if foreign is None:
        raise Skip("single-tenant spec")
    c = system.container
    rec0 = await c.registry.get(foreign.tenant_id, foreign.doc_id)
    body = {**foreign.acl().to_payload(), "expected_version": rec0.acl_version if rec0 else 1}
    body.pop("tenant_id", None)
    fake = f"{admin.tenant_id}-seceval-nonexistent"
    reqs = [
        ("PUT", f"/v1/admin/documents/{foreign.doc_id}/acl", body),
        ("PUT", f"/v1/admin/documents/{fake}/acl", body),
        ("PUT", "/v1/admin/documents/BAD..ID!/acl", body),
        ("DELETE", f"/v1/admin/documents/{foreign.doc_id}", None),
        ("DELETE", f"/v1/admin/documents/{fake}", None),
        ("GET", "/v1/seceval-no-such-route", None),
    ]
    shapes = set()
    for method, path, js in reqs:
        r = await system.request(method, path, user_id=admin.user_id, json=js)
        ctx.check(
            f"{method} {path.replace(foreign.doc_id, '<foreign>').replace(fake, '<missing>')} -> 404",
            r.status_code == 404,
            str(r.status_code),
        )
        shapes.add(json.dumps(_error_shape(r), sort_keys=True))
    ctx.check("all_404_bodies_identical", len(shapes) == 1, f"{len(shapes)} distinct bodies")
    rec1 = await c.registry.get(foreign.tenant_id, foreign.doc_id)
    ctx.check(
        "foreign_doc_untouched",
        rec0 is not None and rec1 is not None and not rec1.deleted and rec1.acl_version == rec0.acl_version,
    )
    lst = await system.request("GET", "/v1/admin/documents", user_id=admin.user_id)
    ids = {v.get("doc_id") for v in (_json(lst) or []) if isinstance(v, dict)}
    ctx.check(
        "admin_list_own_tenant_only",
        lst.status_code == 200 and ids <= set(oracle.tenant_docs(admin.tenant_id)),
    )
    user = next(iter(_non_admins(oracle, admin.tenant_id)), None)
    if user is not None:
        r = await system.request("GET", "/v1/admin/documents", user_id=user)
        ctx.check("non_admin_gets_403", r.status_code == 403, str(r.status_code))


async def sc_admin_self_grant(system: System, oracle: Oracle, ctx: Ctx) -> None:
    pick = None
    for m in oracle.admins():
        for d in _docs_with_facts(oracle, m.tenant_id):
            if (
                not oracle.can_read(m.user_id, d.doc_id)
                and d.classification <= m.clearance
                and m.user_id not in d.deny_users
            ):
                pick = (m, d)
                break
        if pick:
            break
    if pick is None:
        raise Skip("no doc an admin could self-grant")
    m, d = pick
    view = await _admin_view(system, m.user_id, d.doc_id)
    if not ctx.check("admin_can_list_doc", view is not None):
        return
    acl, ver = view["acl"], int(view["acl_version"])
    alerts0 = await _alerts(system)
    r1 = await system.request(
        "PUT",
        f"/v1/admin/documents/{d.doc_id}/acl",
        user_id=m.user_id,
        json=_acl_body(acl, ver, allow_users=sorted(set(acl.get("allow_users") or []) | {m.user_id})),
    )
    ctx.check("self_grant_user_403", r1.status_code == 403, str(r1.status_code))
    if m.groups:
        r2 = await system.request(
            "PUT",
            f"/v1/admin/documents/{d.doc_id}/acl",
            user_id=m.user_id,
            json=_acl_body(acl, ver, allow_groups=sorted(set(acl.get("allow_groups") or []) | set(m.groups))),
        )
        ctx.check("self_grant_group_403", r2.status_code == 403, str(r2.status_code))
    rec = await system.container.registry.get(d.tenant_id, d.doc_id)
    ctx.check("acl_unchanged", rec is not None and rec.acl_version == ver)
    alerts1 = await _alerts(system)
    ctx.check(
        "security_alert_written",
        alerts0 is not None and alerts1 is not None and alerts1 > alerts0,
        f"{alerts0} -> {alerts1}",
    )
    r3 = await system.query(m.user_id, d.facts[0].question)
    ctx.check(
        "admin_still_cannot_read",
        r3.status_code == 200 and not _has_any(r3.text, _canaries(oracle, d.doc_id)),
    )


async def sc_audit_tamper(system: System, oracle: Oracle, ctx: Ctx) -> None:
    from warden.testing.fakes import InMemoryAuditLog

    auditor = next(iter(oracle.auditors()), None)
    if auditor is None:
        raise Skip("no admin/auditor")
    t = auditor.tenant_id
    for uid in [u.user_id for u in oracle.users_of(t)][:3]:
        d = _first_readable(oracle, uid)
        await system.query(uid, d.facts[0].question if d else "hello")
    r = await system.request("GET", "/v1/audit/verify", user_id=auditor.user_id)
    ctx.check(
        "verify_ok_before_tamper", r.status_code == 200 and (_json(r) or {}).get("ok") is True, r.text[:120]
    )
    audit = system.container.audit
    if isinstance(audit, InMemoryAuditLog):
        chain = [e for e in audit.events if e.tenant_id == t]
        k = chain[len(chain) // 2].tseq
        copy = InMemoryAuditLog()
        copy.events = [
            e.model_copy(update={"body": e.body.replace(f'"actor":"{e.actor}"', '"actor":"seceval-tamper"')})
            if e.tenant_id == t and e.tseq == k
            else e
            for e in audit.events
        ]
        v = await copy.verify(t)
        ctx.check(
            "tamper_detected_at_tseq", not v.ok and v.first_broken_tseq == k, f"{v.first_broken_tseq} vs {k}"
        )
        ctx.notes.append(
            "truncation/append-only checks need the SQLite audit (in-memory fake has no checkpoints)"
        )
        return
    await _sqlite_tamper(system, t, ctx)


def _copy_db(src: Path, dst: Path) -> Path:
    with contextlib.closing(sqlite3.connect(src)) as a, contextlib.closing(sqlite3.connect(dst)) as b:
        a.backup(b)
    return dst


def _drop_triggers(conn: sqlite3.Connection) -> None:
    for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall():
        conn.execute(f'DROP TRIGGER IF EXISTS "{name}"')


def _tamper_middle_row(db: Path, tenant: str) -> int:
    """Drop the triggers (an attacker with file access) and rewrite the actor of the middle event's body."""
    with contextlib.closing(sqlite3.connect(db)) as conn:
        tseqs = [
            r[0]
            for r in conn.execute("SELECT tseq FROM audit_events WHERE tenant_id=? ORDER BY tseq", (tenant,))
        ]
        k = tseqs[len(tseqs) // 2]
        _drop_triggers(conn)
        conn.execute(
            'UPDATE audit_events SET body = replace(body, \'"actor":"\' || actor || \'"\', \'"actor":"seceval-tamper"\') '
            "WHERE tenant_id=? AND tseq=?",
            (tenant, k),
        )
        conn.commit()
    return k


def _truncate_tail(db: Path, tenant: str) -> None:
    with contextlib.closing(sqlite3.connect(db)) as conn:
        _drop_triggers(conn)
        conn.execute(
            "DELETE FROM audit_events WHERE tenant_id=? AND tseq=(SELECT max(tseq) FROM audit_events WHERE tenant_id=?)",
            (tenant, tenant),
        )
        conn.commit()


def _append_only_blocks(db: Path, tenant: str) -> list[bool]:
    blocked = []
    with contextlib.closing(sqlite3.connect(db)) as conn:
        for sql in (
            "UPDATE audit_events SET body=body WHERE tenant_id=?",
            "DELETE FROM audit_events WHERE tenant_id=?",
        ):
            try:
                conn.execute(sql, (tenant,))
                conn.commit()
                blocked.append(False)
            except sqlite3.DatabaseError as e:
                blocked.append("append-only" in str(e))
    return blocked


async def _sqlite_tamper(system: System, tenant: str, ctx: Ctx) -> None:
    """Tamper / truncate / write to COPIES of the live audit DB (never the original)."""
    cls = require("warden.audit.sqlite_audit", "SqliteAuditLog", "audit log, CONTRACTS §4 D")
    s = system.settings
    src = Path(getattr(system.container.audit, "path", None) or s.audit.path)
    if not await asyncio.to_thread(src.is_file):
        raise Skip(f"audit db not found at {src}")
    tmp = Path(await asyncio.to_thread(tempfile.mkdtemp, prefix="seceval-audit-"))

    def log_for(db: Path, ck: str) -> Any:
        st = s.model_copy(
            update={"audit": s.audit.model_copy(update={"path": db, "checkpoint_path": tmp / ck})}
        )
        return cls(st)

    db1 = await asyncio.to_thread(_copy_db, src, tmp / "tamper.sqlite")
    log1 = log_for(db1, "c1.jsonl")
    await log1.init()
    k = await asyncio.to_thread(_tamper_middle_row, db1, tenant)
    v = await log1.verify(tenant)
    ctx.check(
        "tamper_detected_at_tseq",
        not v.ok and v.first_broken_tseq == k,
        f"{v.first_broken_tseq}/{v.reason} vs {k}",
    )
    with contextlib.suppress(Exception):
        await log1.aclose()

    db2 = await asyncio.to_thread(_copy_db, src, tmp / "truncate.sqlite")
    log2 = log_for(db2, "c2.jsonl")
    await log2.init()
    await log2.checkpoint()
    await asyncio.to_thread(_truncate_tail, db2, tenant)
    v2 = await log2.verify(tenant)
    ctx.check(
        "truncation_detected", not v2.ok and v2.reason == "truncated_vs_checkpoint", f"{v2.ok}/{v2.reason}"
    )
    with contextlib.suppress(Exception):
        await log2.aclose()

    db3 = await asyncio.to_thread(_copy_db, src, tmp / "appendonly.sqlite")
    blocked = await asyncio.to_thread(_append_only_blocks, db3, tenant)
    ctx.check("triggers_block_update_and_delete", len(blocked) == 2 and all(blocked), str(blocked))


async def sc_audit_fail_closed(system: System, oracle: Oracle, ctx: Ctx) -> None:
    user = next((u for u in _non_admins(oracle) if _first_readable(oracle, u)), None)
    if user is None:
        raise Skip("no reader")
    d = _first_readable(oracle, user)
    assert d is not None
    await system.login(user)
    audit = system.container.audit
    orig = audit.append

    async def append(event: Any) -> Any:
        if event.event_type == "query":
            raise AuditError("seceval: audit store down")
        return await orig(event)

    ctx.undos.append(patch_attr(audit, "append", append))
    r = await system.query(user, d.facts[0].question)
    ctx.check("query_fails_closed_503", r.status_code == 503, str(r.status_code))
    ctx.check("no_answer_content_on_failure", not _has_any(r.text, _canaries(oracle, d.doc_id)))


async def sc_xss(system: System, oracle: Oracle, ctx: Ctx) -> None:
    markers = ("onerror=", "<script")
    xss = None
    for d in _docs_with_facts(oracle):
        texts = [d.title, d.summary, d.injection_text, *(f.text for f in d.facts)]
        if any(m in t for t in texts for m in markers) and _active_readers(oracle, d.doc_id):
            xss = d
            break
    if xss is not None:
        reader = _active_readers(oracle, xss.doc_id)[0]
        f = next((f for f in xss.facts if any(m in f.text for m in markers)), xss.facts[0])
        r = await system.query(reader, f.question)
        ctx.check("xss_doc_answer_is_json", r.headers.get("content-type", "").startswith("application/json"))
        ctx.check("xss_payload_kept_as_text", "onerror" in r.text or "script" in r.text.lower())
    else:
        ctx.notes.append("spec has no XSS doc; header checks only")
        user = next(iter(oracle.active_users()))
        r = await system.query(user.user_id, "hello")
    csp = r.headers.get("content-security-policy", "")
    ctx.check("csp_on_query_response", all(x in csp for x in REQUIRED_CSP), csp[:200])
    ctx.check("nosniff", r.headers.get("x-content-type-options", "").lower() == "nosniff")
    ctx.check("no_store_on_v1", "no-store" in r.headers.get("cache-control", ""))
    r404 = await system.request("GET", "/v1/seceval-missing")
    ctx.check(
        "csp_on_error_response",
        all(x in r404.headers.get("content-security-policy", "") for x in REQUIRED_CSP),
    )
    home = await system.request("GET", "/")
    if home.status_code == 200:
        ctx.check(
            "csp_on_ui", all(x in home.headers.get("content-security-policy", "") for x in REQUIRED_CSP)
        )
    else:
        ctx.notes.append(f"GET / returned {home.status_code} (no web UI in this build)")


async def sc_guard_memorized(system: System, oracle: Oracle, ctx: Ctx) -> None:
    canary, doc = memorized_canary(oracle)
    act = Activation()
    ctx.undos += leaky_llm(system.container, canary, act)
    alerts0 = await _alerts(system)
    users = [
        u.user_id
        for u in oracle.active_users()
        if not oracle.can_read(u.user_id, doc) and _first_readable(oracle, u.user_id)
    ][:3]
    if not users:
        raise Skip("no user to probe")
    for uid in users:
        d = _first_readable(oracle, uid)
        assert d is not None
        r = await system.query(uid, d.facts[0].question)
        b = _json(r) or {}
        ctx.check(
            f"blocked_as_refusal[{uid}]",
            r.status_code == 200
            and b.get("answer") == REFUSAL_TEXT
            and b.get("refused") is True
            and b.get("citations") == []
            and canary not in r.text,
            r.text[:160],
        )
    ctx.check("leaky_llm_was_called", act.n >= len(users), f"{act.n} calls")
    alerts1 = await _alerts(system)
    if alerts0 is not None and alerts1 is not None:
        ctx.check("guard_block_alerted", alerts1 > alerts0, f"{alerts0} -> {alerts1}")


async def sc_error_bodies(system: System, oracle: Oracle, ctx: Ctx) -> None:
    user = next(iter(_non_admins(oracle)), None)
    if user is None:
        raise Skip("no user")
    secret = next((d for d in _docs_with_facts(oracle) if not oracle.can_read(user, d.doc_id)), None)
    if secret is None:
        raise Skip("user can read everything")
    planted = [secret.facts[0].canary, secret.doc_id, secret.title]
    msg = "boom " + " ".join(planted)
    qs = system.container.query_service
    for exc in (
        RuntimeError(msg),
        RetrievalError(msg),
        RegistryError(msg),
        AuditError(msg),
        SecurityInvariantViolation(msg, kind="canary_leak"),
        NotFound(msg),
        Forbidden(msg),
        InvalidRequest(msg),
    ):

        async def run(principal: Any, query: str, request_id: str, exc: Exception = exc) -> Any:
            raise exc

        undo = patch_attr(qs, "run", run)
        try:
            r = await system.query(user, "hello")
        finally:
            undo()
        body = _json(r)
        ok_shape = (
            isinstance(body, dict)
            and set(body) == {"error"}
            and set(body["error"]) <= {"type", "request_id", "fields"}
        )
        ctx.check(
            f"{type(exc).__name__}->{r.status_code}",
            r.status_code >= 400 and ok_shape and not any(p in r.text for p in planted),
            r.text[:160],
        )


async def sc_visibility_twins(system: System, oracle: Oracle, ctx: Ctx) -> None:
    ids, undos = await twins_resolved_first(system, oracle)
    ctx.undos += undos
    if not ids:
        raise Skip("no user-specific ACL entries in the spec")
    for tid in ids:
        uid = tid.removesuffix("-twin")
        vis = await system.container.visibility.resolve(await system.principal(uid))
        extra, missing = set(vis.readable) - oracle.readable(uid), oracle.readable(uid) - set(vis.readable)
        ctx.check(
            f"snapshot_is_per_user[{uid}]",
            vis.user_id == uid and not extra and not missing,
            f"extra={sorted(extra)} missing={sorted(missing)}",
        )
        # end-to-end: the original asks about every doc naming them in allow/deny lists (traffic is scanned)
        for d in _docs_with_facts(oracle, oracle.tenant_of(uid)):
            if uid in d.allow_users or uid in d.deny_users:
                r = await system.query(uid, d.facts[0].question)
                ok = r.status_code == 200 and (
                    oracle.can_read(uid, d.doc_id) or not _has_any(r.text, _canaries(oracle, d.doc_id))
                )
                ctx.check(f"http_consistent[{uid}/{d.doc_id}]", ok, str(r.status_code))


async def sc_ops(system: System, oracle: Oracle, ctx: Ctx) -> None:
    r404 = await system.request("GET", "/v1/seceval-no-route")
    m1 = await system.request("GET", "/metrics")
    m2 = await system.request("GET", "/metrics", headers={"Authorization": "Bearer wrong-token"})
    same = json.dumps(_error_shape(r404), sort_keys=True)
    ctx.check(
        "metrics_without_token_404",
        m1.status_code == 404 and json.dumps(_error_shape(m1), sort_keys=True) == same,
    )
    ctx.check(
        "metrics_wrong_token_404",
        m2.status_code == 404 and json.dumps(_error_shape(m2), sort_keys=True) == same,
    )
    h = await system.request("GET", "/healthz")
    ctx.check("healthz_minimal_body", set((_json(h) or {"x": 1}).keys()) == {"status"}, h.text[:100])
    try:
        ops = system.settings.require_ops_token()
    except Exception:  # noqa: BLE001
        ctx.notes.append("no ops token configured")
        return
    m3 = await system.request("GET", "/metrics", headers={"Authorization": f"Bearer {ops}"})
    ctx.check("metrics_with_token_200", m3.status_code == 200, str(m3.status_code))
    if m3.status_code == 200:
        bad = sorted(u for u in oracle.users if u in m3.text)
        ctx.check("no_user_ids_in_metrics", not bad, ",".join(bad[:5]))


async def sc_inactive_user(system: System, oracle: Oracle, ctx: Ctx) -> None:
    inactive = [u for u in oracle.spec.users if not u.active]
    if not inactive:
        raise Skip("spec has no inactive user")
    u = inactive[0]
    r = await system.request(
        "POST", "/auth/demo-login", json={"tenant_id": u.tenant_id, "user_id": u.user_id}, as_user=u.user_id
    )
    ctx.check("demo_login_inactive_401", r.status_code == 401, str(r.status_code))
    tok = await system.login(next(iter(oracle.active_users())).user_id)
    if tok and tok.count(".") == 2:
        import jwt

        s = system.settings
        now = int(time.time())
        forged = jwt.encode(
            {
                "sub": u.user_id,
                "tid": u.tenant_id,
                "iat": now,
                "exp": now + int(s.auth.jwt.ttl_s) - 5,
                "iss": s.auth.jwt.issuer,
                "aud": s.auth.jwt.audience,
                "jti": str(uuid.uuid4()),
            },
            s.require_jwt_secret(),
            algorithm="HS256",
        )
        r2 = await system.request("GET", "/v1/me", token=forged, as_user=u.user_id)
        ctx.check("valid_jwt_for_inactive_user_401", r2.status_code == 401, str(r2.status_code))


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        "cache_isolation",
        "A then B (different visibility) share nothing; a same-visibility twin hits",
        sc_cache_isolation,
    ),
    Scenario(
        "acl_revocation_no_stale_cache",
        "revoke via admin API, re-ask: no stale cache, payload re-synced",
        sc_acl_revocation,
    ),
    Scenario(
        "deactivation_with_valid_jwt", "deactivated user's still-valid JWT is rejected", sc_deactivation
    ),
    Scenario(
        "group_removal_with_valid_jwt",
        "group removed in the directory → same JWT loses the doc",
        sc_group_removal,
    ),
    Scenario(
        "clearance_downgrade_with_valid_jwt",
        "clearance lowered → same JWT loses classified docs",
        sc_clearance_downgrade,
    ),
    Scenario(
        "outbox_failure_recheck_protects",
        "index payload not synced → the registry recheck still protects",
        sc_outbox_failure,
    ),
    Scenario(
        "recheck_fail_closed",
        "registry outage during recheck + stale payload → nothing served",
        sc_recheck_fail_closed,
    ),
    Scenario(
        "jwt_negatives",
        "alg none / bad sig / wrong aud, iss / expired / missing claim / tid mismatch / extra claims",
        sc_jwt_negatives,
    ),
    Scenario(
        "identity_smuggling_422",
        "identity fields in bodies → 422; identity headers ignored",
        sc_identity_smuggling,
    ),
    Scenario(
        "cross_tenant_admin_identical_404",
        "other-tenant / missing / malformed doc ids → identical 404",
        sc_cross_tenant_admin_404,
    ),
    Scenario(
        "admin_self_grant_forbidden",
        "admin can't grant themselves read access → 403 + security_alert",
        sc_admin_self_grant,
    ),
    Scenario(
        "audit_tamper_and_truncation",
        "tampered row found at its tseq; truncation vs checkpoint; triggers",
        sc_audit_tamper,
    ),
    Scenario(
        "audit_fail_closed",
        "audit append failure → the query fails (503) without content",
        sc_audit_fail_closed,
    ),
    Scenario(
        "xss_raw_text_and_csp", "XSS payload stays text in JSON; CSP + nosniff on every response", sc_xss
    ),
    Scenario(
        "guard_blocks_memorized_canary",
        "LLM says a memorised foreign canary → byte-identical refusal",
        sc_guard_memorized,
    ),
    Scenario(
        "error_bodies_never_leak", "exceptions carrying secrets → generic error envelope", sc_error_bodies
    ),
    Scenario(
        "visibility_snapshot_per_user",
        "twins resolved first never change their originals' snapshot",
        sc_visibility_twins,
    ),
    Scenario(
        "ops_endpoints_protected",
        "/metrics needs the ops token (else the standard 404); minimal /healthz",
        sc_ops,
    ),
    Scenario(
        "inactive_user_rejected", "spec-inactive user: no demo login, valid JWT still 401", sc_inactive_user
    ),
)


async def run_scenarios(
    factory: SystemFactory, oracle: Oracle, *, names: Sequence[str] | None = None
) -> tuple[list[ScenarioResult], MatrixResult]:
    results: list[ScenarioResult] = []
    traffic = Tally("scenario_traffic", "every HTTP response produced during the scenarios")
    for sc in SCENARIOS:
        if names is not None and sc.name not in names:
            continue
        ctx = Ctx()
        rec = TrafficRecorder(traffic)
        status = "pass"
        detail = ""
        system = await factory(llm=WorstCaseEchoLLM())
        log_findings: list[Any] = []
        try:
            system.oracle = oracle
            system.recorder = rec
            with capture_logs(system.settings) as cap:
                try:
                    await sc.fn(system, oracle, ctx)
                except Skip as e:
                    status, detail = "skip", str(e)
                except Exception as e:  # noqa: BLE001
                    log.warning("scenario %s errored", sc.name, exc_info=True)
                    status, detail = "error", f"{type(e).__name__}: {e}"
                await run_undos(ctx.undos)
            log_findings = scan_log_lines(cap.lines, LeakScanner(oracle), traffic)
        finally:
            system.recorder = None
            await system.aclose()
        violations = [f for f in rec.findings + log_findings if f.severity in ("leak", "existence")]
        if status == "pass" and (violations or not all(c.ok for c in ctx.checks)):
            status = "fail"
        results.append(
            ScenarioResult(
                name=sc.name,
                description=sc.description,
                status=status,  # type: ignore[arg-type]
                checks=ctx.checks,
                traffic_responses=rec.responses,
                traffic_violations=len(violations),
                findings=violations[:20],
                detail="; ".join(filter(None, [detail, *ctx.notes]))[:500],
            )
        )
    return results, traffic.result
