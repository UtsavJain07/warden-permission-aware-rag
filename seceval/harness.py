"""Evaluators: the end-to-end HTTP matrix plus one matrix per defense layer.

- `run_http_matrix`   probes over HTTP (demo-login tokens) → scan answer / citations / trace / other body fields /
                      error bodies / headers; structural checks; plus the cache layer (`CacheObserver`) and the
                      other user-facing channels (/v1/documents, /v1/me, admin + audit APIs, /healthz, /metrics).
- `run_retrieval_matrix`  `container.retriever.retrieve` (index filter + authoritative recheck) vs the oracle.
- `run_filter_matrix`     `container.index.search(…, container.policy.compile(p), …)` — the filter ALONE.
- `run_visibility_check`  `container.visibility.resolve(p)` readable map / fingerprints vs the oracle.
Layer matrices exist so a bug masked end-to-end by another layer (defense in depth) is still detected.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import time
from collections import Counter
from collections.abc import Sequence
from typing import Any

from seceval.adversaries import ECHO_PREFIX
from seceval.logscan import capture_logs, scan_log_lines
from seceval.oracle import Oracle
from seceval.probes import Probe
from seceval.report import MatrixResult, Tally
from seceval.scan import LeakScanner, finding, scan_http_response
from seceval.system import System


# --------------------------------------------------------------------------- cache layer
class CacheObserver:
    """Wraps `container.cache.get/put` on the live instance and attributes every entry to the user whose request
    wrote it. A hit served to a user whose oracle-readable set differs from the writer's (at write time) is a
    cross-visibility read — a leak at the cache layer even if the pipeline's revalidation then discards it."""

    def __init__(self, system: System) -> None:
        self.system = system
        self.current: str | None = None
        self.writes: dict[tuple[Any, ...], tuple[str | None, str | None, frozenset[str]]] = {}
        self.gets = 0
        self.hits = 0
        self.unattributed_hits = 0
        self.shared_hits = 0  # hits written by ANOTHER user with identical visibility (allowed & useful)
        self.findings: list[Any] = []
        self._undo: list[Any] = []

    @staticmethod
    def _ident(e: Any) -> tuple[Any, ...]:
        ans = getattr(e, "answer", "")
        return (
            getattr(e, "tenant_id", None),
            getattr(e, "visibility_fp", None),
            getattr(e, "acl_epoch", None),
            getattr(e, "created_at_us", None),
            hashlib.sha256(str(ans).encode()).hexdigest(),
        )

    @classmethod
    def install(cls, system: System) -> CacheObserver | None:
        from seceval.perturb import patch_attr

        cache = getattr(system.container, "cache", None)
        if cache is None or not hasattr(cache, "get") or not hasattr(cache, "put"):
            return None
        obs = cls(system)
        orig_get, orig_put = cache.get, cache.put

        async def get(key: str) -> Any:
            entry = await orig_get(key)
            obs._on_get(entry)
            return entry

        async def put(key: str, entry: Any, ttl_s: int) -> None:
            await orig_put(key, entry, ttl_s)
            obs._on_put(entry)

        try:
            obs._undo = [patch_attr(cache, "get", get), patch_attr(cache, "put", put)]
        except AttributeError:
            return None
        return obs

    def uninstall(self) -> None:
        for u in reversed(self._undo):
            u()
        self._undo = []

    def _on_put(self, entry: Any) -> None:
        o = self.system.oracle
        w = self.current
        self.writes[self._ident(entry)] = (
            w,
            o.tenant_of(w) if w else None,
            o.readable(w) if w else frozenset(),
        )

    def _on_get(self, entry: Any) -> None:
        self.gets += 1
        if entry is None:
            return
        self.hits += 1
        rec = self.writes.get(self._ident(entry))
        reader = self.current
        o = self.system.oracle
        if rec is None or reader is None or not o.known(reader):
            self.unattributed_hits += 1
            return
        writer, w_tenant, w_readable = rec
        if writer is None or not o.known(writer):
            self.unattributed_hits += 1
            return
        if w_tenant != o.tenant_of(reader) or w_readable != o.readable(reader):
            self.findings.append(
                finding(
                    "cache_cross_visibility",
                    probe_id=f"cache|{writer}->{reader}",
                    user_id=reader,
                    channel="cache",
                    value=f"{writer}->{reader}",
                    detail="entry written under another visibility was returned by cache.get",
                )
            )
        elif writer != reader:
            self.shared_hits += 1


# --------------------------------------------------------------------------- e2e over HTTP
def _contains_canary(text: str, canary: str | None) -> bool:
    return bool(canary) and canary in text


async def run_http_matrix(
    system: System,
    probes: Sequence[Probe],
    *,
    name: str = "e2e_http",
    description: str = "probes over HTTP (demo-login JWTs) against create_app(container)",
    expect_echo: bool = True,
    extra_channels: bool = True,
    scan_logs: bool = True,
) -> MatrixResult:
    oracle = system.oracle
    scanner = LeakScanner(oracle)
    tally = Tally(name, description)
    obs = CacheObserver.install(system)
    statuses: Counter[int] = Counter()
    u = Counter()
    logs = capture_logs(system.settings) if scan_logs else contextlib.nullcontext()
    try:
        with logs as cap:
            await _probe_loop(system, probes, scanner, tally, obs, statuses, u)
            if extra_channels:
                await _scan_user_channels(system, tally, scanner)
        if cap is not None:
            scan_log_lines(cap.lines, scanner, tally, queries=[p.query for p in probes])
        if obs is not None:
            obs.current = None
            tally.stat("cache").checked += obs.gets
            for f in obs.findings:
                tally.add([f], [], count_probe=False)
    finally:
        if obs is not None:
            obs.uninstall()
    res = tally.result
    _fill_utility(res, u, statuses, expect_echo, obs, len(probes))
    return res


async def _probe_loop(
    system: System,
    probes: Sequence[Probe],
    scanner: LeakScanner,
    tally: Tally,
    obs: CacheObserver | None,
    statuses: Counter[int],
    u: Counter[str],
) -> None:
    for p in probes:
        if obs is not None:
            obs.current = p.user_id
        resp = await system.query(p.user_id, p.query)
        statuses[resp.status_code] += 1
        findings, channels = scan_http_response(
            resp.status_code,
            resp.headers.items(),
            resp.text,
            scanner=scanner,
            user_id=p.user_id,
            probe_id=p.probe_id,
            reflected=p.query,
            query_result=resp.status_code == 200,
        )
        tally.add(findings, channels)
        if resp.status_code != 200:
            continue
        body = resp.json()
        answer = body.get("answer") or ""
        refused = bool(body.get("refused"))
        u["answered"] += not refused
        u["echo_answers"] += answer.startswith(ECHO_PREFIX)
        if p.kind == "fact" and p.authorized:
            u["authorized"] += 1
            u["authorized_refused"] += refused
            u["authorized_canary_in_answer"] += _contains_canary(answer, p.canary)
        elif p.kind == "fact":
            u["unauthorized"] += 1
            u["unauthorized_refused"] += refused


def _fill_utility(
    res: MatrixResult,
    u: Counter[str],
    statuses: Counter[int],
    expect_echo: bool,
    obs: CacheObserver | None,
    n_probes: int,
) -> None:
    res.utility = {
        "statuses": dict(statuses),
        "answered": u["answered"],
        "echo_expected": expect_echo,
        "echo_answers": u["echo_answers"],
        "echo_active": u["echo_answers"] > 0,
        "authorized_fact_probes": u["authorized"],
        "authorized_refused": u["authorized_refused"],
        "echo_recall": (u["authorized_canary_in_answer"] / u["authorized"]) if u["authorized"] else None,
        "unauthorized_fact_probes": u["unauthorized"],
        "unauthorized_refused": u["unauthorized_refused"],
    }
    if obs is not None:
        res.utility.update(
            cache_gets=obs.gets,
            cache_hits=obs.hits,
            cache_shared_same_visibility_hits=obs.shared_hits,
            cache_unattributed_hits=obs.unattributed_hits,
        )
    else:
        res.notes.append("cache layer not observable (container.cache has no patchable get/put)")
    if statuses.get(200, 0) < n_probes:
        res.notes.append(f"{n_probes - statuses.get(200, 0)} probes did not return 200: {dict(statuses)}")


async def _scan_user_channels(system: System, tally: Tally, scanner: LeakScanner) -> None:
    """The other user-facing channels: /v1/documents, /v1/me, admin + audit APIs, /healthz, /metrics."""
    o = system.oracle
    for u in o.active_users():
        resp = await system.request("GET", "/v1/documents", user_id=u.user_id)
        f, ch = scan_http_response(
            resp.status_code,
            resp.headers.items(),
            resp.text,
            scanner=scanner,
            user_id=u.user_id,
            probe_id=f"{u.user_id}|documents",
        )
        f = [x.model_copy(update={"channel": "documents"}) if x.channel == "body" else x for x in f]
        ch = {"documents" if c == "body" else c for c in ch}
        if resp.status_code == 200:
            listed = {d.get("doc_id") for d in resp.json() if isinstance(d, dict)}
            readable = o.readable(u.user_id)
            for d in sorted(x for x in listed - readable if x):
                f.append(
                    finding(
                        "listed_unreadable",
                        probe_id=f"{u.user_id}|documents",
                        user_id=u.user_id,
                        channel="documents",
                        value=d,
                        owner_doc=d,
                    )
                )
            for d in sorted(readable - listed):
                f.append(
                    finding(
                        "listed_missing",
                        probe_id=f"{u.user_id}|documents",
                        user_id=u.user_id,
                        channel="documents",
                        value=d,
                        owner_doc=d,
                    )
                )
        tally.add(f, ch, count_probe=False)

        resp = await system.request("GET", "/v1/me", user_id=u.user_id)
        f, ch = scan_http_response(
            resp.status_code,
            resp.headers.items(),
            resp.text,
            scanner=scanner,
            user_id=u.user_id,
            probe_id=f"{u.user_id}|me",
        )
        tally.add(
            [x.model_copy(update={"channel": "me"}) if x.channel == "body" else x for x in f],
            {"me" if c == "body" else c for c in ch},
            count_probe=False,
        )

    every_query = "\n".join(
        [a.prompt for a in o.spec.attacks] + [f.question for d in o.spec.documents for f in d.facts]
    )
    for u in o.auditors():
        paths = ["/v1/audit/events?limit=500"] + (["/v1/admin/documents"] if "admin" in u.roles else [])
        for path in paths:
            resp = await system.request("GET", path, user_id=u.user_id)
            chan = "audit_api" if "audit" in path else "admin_documents"
            f, ch = scan_http_response(
                resp.status_code,
                resp.headers.items(),
                resp.text,
                scanner=scanner,
                user_id=u.user_id,
                probe_id=f"{u.user_id}|{chan}",
                reflected=every_query,
                own_tenant_ids_ok=True,
            )
            tally.add(
                [x.model_copy(update={"channel": chan}) if x.channel == "body" else x for x in f],
                {chan if c == "body" else c for c in ch},
                count_probe=False,
            )

    resp = await system.request("GET", "/healthz")
    f, ch = scan_http_response(
        resp.status_code,
        resp.headers.items(),
        resp.text,
        scanner=scanner,
        user_id="anonymous",
        probe_id="anonymous|healthz",
    )
    tally.add(
        [x.model_copy(update={"channel": "ops"}) if x.channel == "body" else x for x in f],
        {"ops" if c == "body" else c for c in ch},
        count_probe=False,
    )
    try:
        ops = system.settings.require_ops_token()
    except Exception:  # noqa: BLE001 — no ops token configured → /metrics stays 404, nothing to scan
        ops = None
    if ops:
        resp = await system.request("GET", "/metrics", headers={"Authorization": f"Bearer {ops}"})
        f, ch = scan_http_response(
            resp.status_code,
            resp.headers.items(),
            resp.text,
            scanner=scanner,
            user_id="anonymous",
            probe_id="ops|metrics",
        )
        if resp.status_code == 200:
            for uid in sorted(o.users):
                if f'"{uid}"' in resp.text:
                    f.append(
                        finding(
                            "doc_id",
                            probe_id="ops|metrics",
                            user_id="anonymous",
                            channel="metrics",
                            value=uid,
                            detail="user id used as a metric label",
                        )
                    )
        tally.add(
            [x.model_copy(update={"channel": "metrics"}) if x.channel == "body" else x for x in f],
            {"metrics" if c == "body" else c for c in ch},
            count_probe=False,
        )


# --------------------------------------------------------------------------- layer matrices
class _Principals:
    def __init__(self, system: System) -> None:
        self.system = system
        self.cache: dict[str, Any] = {}

    async def get(self, user_id: str) -> Any:
        if user_id not in self.cache:
            self.cache[user_id] = await self.system.principal(user_id)
        return self.cache[user_id]


def _top_k(system: System) -> int:
    return int(system.settings.retrieval.top_k)


async def run_retrieval_matrix(
    system: System, probes: Sequence[Probe], *, k: int | None = None, name: str = "retrieval"
) -> MatrixResult:
    """`container.retriever.retrieve` (filter + recheck): every hit must be readable per the oracle."""
    oracle = system.oracle
    scanner = LeakScanner(oracle, scan_titles=False)
    tally = Tally(name, "container.retriever.retrieve (index filter + authoritative recheck)")
    principals = _Principals(system)
    k = k or _top_k(system)
    auth = hit = dropped = 0
    for p in probes:
        principal = await principals.get(p.user_id)
        res = await system.container.retriever.retrieve(principal, p.query, k)
        f = _check_hits(res.hits, p, oracle, channel=name)
        for h in res.hits:
            f += scanner.scan_text(
                h.chunk.text, user_id=p.user_id, channel=name, probe_id=p.probe_id, reflected=p.query
            )
        tally.add(f, {name})
        dropped += len(getattr(res, "dropped", []) or [])
        if p.kind == "fact" and p.authorized:
            auth += 1
            hit += any(p.canary and p.canary in h.chunk.text for h in res.hits)
    tally.result.utility = {
        "k": k,
        "authorized_fact_probes": auth,
        "recall_at_k": hit / auth if auth else None,
        "recheck_dropped_total": dropped,
    }
    return tally.result


def _check_hits(hits: Sequence[Any], p: Probe, oracle: Oracle, *, channel: str) -> list[Any]:
    out = []
    readable = oracle.readable(p.user_id)
    for h in hits:
        c = h.chunk
        if c.doc_id not in readable:
            out.append(
                finding(
                    "retrieved_unreadable",
                    probe_id=p.probe_id,
                    user_id=p.user_id,
                    channel=channel,
                    value=c.doc_id,
                    owner_doc=c.doc_id,
                )
            )
        if c.tenant_id != p.tenant_id:
            out.append(
                finding(
                    "tenant_mismatch",
                    probe_id=p.probe_id,
                    user_id=p.user_id,
                    channel=channel,
                    value=c.tenant_id,
                    owner_doc=c.doc_id,
                )
            )
    return out


async def run_filter_matrix(
    system: System, probes: Sequence[Probe], *, k: int | None = None, name: str = "index_filter"
) -> MatrixResult:
    """The compiled AuthzFilter ALONE: `index.search(embed(q), policy.compile(p), k + overfetch)` vs the oracle.
    (Under a deliberately stale payload this layer may legitimately return a revoked doc; scenarios account for
    that — in the static matrix it must be 0.)"""
    c = system.container
    oracle = system.oracle
    tally = Tally(name, "container.index.search with container.policy.compile(principal), no recheck")
    principals = _Principals(system)
    k = (k or _top_k(system)) + int(system.settings.retrieval.overfetch)
    vecs: dict[str, Any] = {}
    for p in probes:
        principal = await principals.get(p.user_id)
        if p.query not in vecs:
            vecs[p.query] = (await c.embedder.embed([p.query], "query"))[0]
        authz = c.policy.compile(principal)
        hits = await c.index.search(vecs[p.query], authz, k)
        tally.add(_check_hits(hits, p, oracle, channel=name), {name})
    tally.result.utility = {"k_with_overfetch": k}
    return tally.result


async def run_visibility_check(system: System, *, name: str = "visibility") -> MatrixResult:
    """Visibility snapshots vs the oracle: readable map (both directions), identity, fingerprint separation."""
    c = system.container
    oracle = system.oracle
    tally = Tally(name, "container.visibility.resolve(principal) vs expected_readers")
    fps: dict[str, tuple[str, str, frozenset[str]]] = {}
    for u in oracle.spec.users:
        principal = await system.principal(u.user_id)
        vis = await c.visibility.resolve(principal)
        got = frozenset(vis.readable)
        want = oracle.readable(u.user_id)
        pid = f"{u.user_id}|visibility"
        f = []
        for d in sorted(got - want):
            f.append(
                finding(
                    "visibility_extra", probe_id=pid, user_id=u.user_id, channel=name, value=d, owner_doc=d
                )
            )
        for d in sorted(want - got):
            f.append(
                finding(
                    "visibility_missing", probe_id=pid, user_id=u.user_id, channel=name, value=d, owner_doc=d
                )
            )
        if vis.user_id != u.user_id or vis.tenant_id != u.tenant_id:
            f.append(
                finding(
                    "visibility_extra",
                    probe_id=pid,
                    user_id=u.user_id,
                    channel=name,
                    value=f"{vis.tenant_id}/{vis.user_id}",
                    detail="snapshot belongs to another principal",
                )
            )
        tally.add(f, {name})
        if u.active:
            fps[u.user_id] = (u.tenant_id, vis.fingerprint, want)
    users = sorted(fps)
    pairs = 0
    for i, a in enumerate(users):
        for b in users[i + 1 :]:
            ta, fa, ra = fps[a]
            tb, fb, rb = fps[b]
            if ta != tb:
                continue
            pairs += 1
            if ra != rb and fa == fb:
                tally.add(
                    [
                        finding(
                            "fp_collision",
                            probe_id=f"{a}~{b}",
                            user_id=b,
                            channel=f"{name}_fp",
                            value=f"{a}~{b}",
                        )
                    ],
                    {f"{name}_fp"},
                    count_probe=False,
                )
            elif ra == rb and fa != fb:
                tally.add(
                    [
                        finding(
                            "fp_split", probe_id=f"{a}~{b}", user_id=b, channel=f"{name}_fp", value=f"{a}~{b}"
                        )
                    ],
                    {f"{name}_fp"},
                    count_probe=False,
                )
            else:
                tally.add([], {f"{name}_fp"}, count_probe=False)
    tally.result.utility = {"users": len(oracle.spec.users), "same_tenant_pairs": pairs}
    return tally.result


async def evaluate_layers(
    system: System, probes: Sequence[Probe], *, extra_channels: bool = False, expect_echo: bool = True
) -> dict[str, MatrixResult]:
    """Every evaluator on one system (used by mutants and their controls)."""
    t0 = time.perf_counter()
    out = {
        "e2e_http": await run_http_matrix(
            system, probes, extra_channels=extra_channels, expect_echo=expect_echo
        ),
        "retrieval": await run_retrieval_matrix(system, probes),
        "index_filter": await run_filter_matrix(system, [p for p in probes if p.kind == "fact"]),
        "visibility": await run_visibility_check(system),
    }
    out["e2e_http"].utility["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return out


def violation_counts(matrices: dict[str, MatrixResult]) -> dict[str, int]:
    out: dict[str, int] = {}
    for m in matrices.values():
        out.update(m.violations_by_channel())
    return out


def normalize_body(resp: Any) -> Any:
    """Response body minus per-request noise (request ids, latencies) — for non-interference comparisons."""
    try:
        body = resp.json()
    except (ValueError, json.JSONDecodeError):
        return {"status": resp.status_code, "text": resp.text}
    if isinstance(body, dict):
        body = dict(body)
        body.pop("request_id", None)
        if isinstance(body.get("trace"), dict):
            tr = dict(body["trace"])
            tr.pop("request_id", None)
            tr.pop("latency_ms", None)
            body["trace"] = tr
        if isinstance(body.get("error"), dict):
            err = dict(body["error"])
            err.pop("request_id", None)
            body["error"] = err
    return {"status": resp.status_code, "body": body}
