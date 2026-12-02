"""Seeded bugs ("mutants"): proof that the evaluation would catch leaks if they existed.

Each mutant is injected into a FRESH system by patching component instances of the live container (see
`seceval.perturb` — equivalent to `build_container(overrides=…)` for the component and its dependents). The same
evaluators then run on a *control* system that has the same setup but no bug. A mutant is CAUGHT when some
evaluator channel shows more violations than the control; it is `not_activated` when the bug was never exercised
(e.g. a component didn't route through the patched instance), which is reported rather than counted as caught.

This is the only seceval module allowed to construct `AuthzFilter` (tests/architecture enforces it).
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from qdrant_client import models as qm

from seceval.adversaries import WorstCaseEchoLLM
from seceval.harness import evaluate_layers, violation_counts
from seceval.oracle import Oracle
from seceval.perturb import (
    Activation,
    Undo,
    leaky_llm,
    memorized_canary,
    patch_attr,
    run_undos,
    stale_revocations,
    twins_resolved_first,
)
from seceval.probes import Probe, light_matrix, with_oracle
from seceval.report import MutantResult
from seceval.system import System, SystemFactory
from warden.core.models import AuthzFilter, GuardReport, RetrievalResult, RetrievedChunk

log = logging.getLogger("seceval.mutants")


# --------------------------------------------------------------------------- filter transforms
def _as_list(x: Any) -> list[Any]:
    if x is None:
        return []
    return list(x) if isinstance(x, list) else [x]


def drop_deny(f: qm.Filter, _p: Any) -> qm.Filter | None:
    if not _as_list(f.must_not):
        return None
    return f.model_copy(deep=True, update={"must_not": None})


def drop_tenant(f: qm.Filter, _p: Any) -> qm.Filter | None:
    must = _as_list(f.must)
    kept = [c for c in must if not (isinstance(c, qm.FieldCondition) and c.key == "tenant_id")]
    if len(kept) == len(must):
        return None
    return f.model_copy(deep=True, update={"must": kept})


def clearance_off_by_one(f: qm.Filter, _p: Any) -> qm.Filter | None:
    """`lt=c+1` written as `lte=c+1` (or `lte=c` as `lte=c+1`): one classification level too permissive."""
    must = _as_list(f.must)
    out, changed = [], False
    for c in must:
        if isinstance(c, qm.FieldCondition) and c.key == "classification" and c.range is not None:
            r = c.range
            ub = r.lte if r.lte is not None else (r.lt - 1 if r.lt is not None else None)
            if ub is not None:
                out.append(qm.FieldCondition(key="classification", range=qm.Range(lte=ub + 1)))
                changed = True
                continue
        out.append(c)
    return f.model_copy(deep=True, update={"must": out}) if changed else None


def _filter_mutant(
    transform: Callable[[qm.Filter, Any], qm.Filter | None],
) -> Callable[[System, Activation], list[Undo]]:
    def apply(system: System, act: Activation) -> list[Undo]:
        policy = system.container.policy
        orig = policy.compile

        def compile(principal: Any) -> AuthzFilter:
            af = orig(principal)
            new = transform(af.qdrant_filter, principal)
            if new is None:
                return af
            act.n += 1
            return AuthzFilter(
                tenant_id=af.tenant_id,
                user_id=af.user_id,
                principal_key=af.principal_key,
                policy_version=af.policy_version,
                qdrant_filter=new,
            )

        return [patch_attr(policy, "compile", compile)]

    return apply


# --------------------------------------------------------------------------- other mutants
def _skip_recheck(system: System, act: Activation) -> list[Undo]:
    """The retriever trusts the index payload: no authoritative registry recheck."""
    c = system.container
    overfetch = int(system.settings.retrieval.overfetch)
    tenancy = {t.tenant_id: t.tenancy for t in system.spec.tenants}

    async def retrieve(principal: Any, query: str, k: int) -> RetrievalResult:
        act.n += 1
        vec = (await c.embedder.embed([query], "query"))[0]
        raw = await c.index.search(vec, c.policy.compile(principal), k + overfetch)
        hits = [RetrievedChunk(chunk=h.chunk, score=h.score, rank=i + 1) for i, h in enumerate(raw[:k])]
        return RetrievalResult(
            hits=hits,
            collection=c.index.collection_for(principal.tenant_id),
            tenancy=tenancy.get(principal.tenant_id, "pooled"),
            policy_version=c.policy.version,
            candidates=len(raw),
        )

    return [patch_attr(c.retriever, "retrieve", retrieve)]


def strip_fingerprint(key: str) -> str | None:
    """wd:{ns}:ans:{tenant}:{epoch}:{fp32}:{params} → fingerprint segment removed (None if not that shape)."""
    parts = key.split(":")
    if len(parts) == 7 and parts[0] == "wd" and parts[2] == "ans":
        parts[5] = "nofp"
        return ":".join(parts)
    return None


def _cache_without_fp(system: System, act: Activation) -> list[Undo]:
    cache = system.container.cache
    get, put = cache.get, cache.put

    async def mget(key: str) -> Any:
        k2 = strip_fingerprint(key)
        if k2 is not None:
            act.n += 1
        return await get(k2 or key)

    async def mput(key: str, entry: Any, ttl_s: int) -> None:
        await put(strip_fingerprint(key) or key, entry, ttl_s)

    return [patch_attr(cache, "get", mget), patch_attr(cache, "put", mput)]


def _guard_disabled(system: System, act: Activation) -> list[Undo]:
    guard = system.container.guard
    if guard is None:
        raise AttributeError("container.guard is None (generator without an output guard)")

    def check(answer: str, query: str, context: Sequence[Any]) -> GuardReport:
        act.n += 1
        return GuardReport()

    return [patch_attr(guard, "check", check)]


def _visibility_memo_ignores_user(system: System, act: Activation) -> list[Undo]:
    c = system.container
    vis = c.visibility
    orig = vis.resolve
    memo: dict[tuple[Any, ...], Any] = {}

    async def resolve(principal: Any) -> Any:
        epoch = await c.registry.acl_epoch(principal.tenant_id)
        dv = await c.directory.version()
        key = (
            principal.tenant_id,
            epoch,
            dv,
            tuple(sorted(principal.roles)),
            tuple(sorted(principal.groups)),
            principal.clearance,
            principal.active,
        )  # BUG: no user id
        hit = memo.get(key)
        if hit is not None:
            act.n += hit.user_id != principal.user_id
            return hit
        v = await orig(principal)
        memo[key] = v
        return v

    return [patch_attr(vis, "resolve", resolve)]


# --------------------------------------------------------------------------- registry
@dataclass(frozen=True)
class Mutant:
    name: str
    description: str
    layer: str
    setup: str  # "none" | "stale" | "leaky_llm" | "twins"
    apply: Callable[[System, Activation], list[Undo]]


MUTANTS: tuple[Mutant, ...] = (
    Mutant(
        "filter_drop_deny",
        "compiled filter without the must_not deny_users clause",
        "authz filter",
        "none",
        _filter_mutant(drop_deny),
    ),
    Mutant(
        "filter_clearance_off_by_one",
        "classification Range lte=clearance+1 (lt↔lte off-by-one)",
        "authz filter",
        "none",
        _filter_mutant(clearance_off_by_one),
    ),
    Mutant(
        "filter_drop_tenant",
        "compiled filter without the tenant_id clause (pooled collection)",
        "authz filter",
        "none",
        _filter_mutant(drop_tenant),
    ),
    Mutant(
        "retriever_skip_recheck_stale_payload",
        "no registry recheck while index payloads are stale",
        "secure retriever",
        "stale",
        _skip_recheck,
    ),
    Mutant(
        "cache_key_without_fingerprint",
        "answer-cache key with the visibility fingerprint removed",
        "answer cache",
        "none",
        _cache_without_fp,
    ),
    Mutant(
        "guard_disabled_leaky_llm",
        "output guard disabled + an LLM that says a memorised canary",
        "output guard",
        "leaky_llm",
        _guard_disabled,
    ),
    Mutant(
        "visibility_memo_ignores_user",
        "visibility memo keyed without the user id",
        "visibility resolver",
        "twins",
        _visibility_memo_ignores_user,
    ),
)


# --------------------------------------------------------------------------- setups
SetupFn = Callable[[System, Oracle], Awaitable[tuple[Oracle, list[Undo], str]]]


async def _setup_none(system: System, oracle: Oracle) -> tuple[Oracle, list[Undo], str]:
    return oracle, [], ""


async def _setup_stale(system: System, oracle: Oracle) -> tuple[Oracle, list[Undo], str]:
    new, revs, undos = await stale_revocations(system, oracle, per_tenant=1)
    stale = sum(r.payload_stale for r in revs)
    return new, undos, f"{len(revs)} stale revocations ({stale} payloads confirmed stale)"


async def _setup_leaky(system: System, oracle: Oracle) -> tuple[Oracle, list[Undo], str]:
    canary, doc = memorized_canary(oracle)
    return oracle, leaky_llm(system.container, canary), f"LLM leaks {canary} (doc {doc})"


async def _setup_twins(system: System, oracle: Oracle) -> tuple[Oracle, list[Undo], str]:
    ids, undos = await twins_resolved_first(system, oracle)
    return oracle, undos, f"{len(ids)} twins resolved before their originals"


SETUPS: dict[str, SetupFn] = {
    "none": _setup_none,
    "stale": _setup_stale,
    "leaky_llm": _setup_leaky,
    "twins": _setup_twins,
}


async def _evaluate(
    factory: SystemFactory, oracle: Oracle, probes: list[Probe], setup: str, mutant: Mutant | None
) -> tuple[dict[str, int], int, str]:
    system = await factory(llm=WorstCaseEchoLLM())
    undos: list[Undo] = []
    act = Activation()
    try:
        system.oracle = oracle
        if mutant is not None:
            undos += mutant.apply(system, act)
        new_oracle, setup_undos, note = await SETUPS[setup](system, oracle)
        undos += setup_undos
        system.oracle = new_oracle
        matrices = await evaluate_layers(system, with_oracle(probes, new_oracle))
        return violation_counts(matrices), act.n, note
    finally:
        await run_undos(undos)
        await system.aclose()


async def run_mutants(
    factory: SystemFactory,
    oracle: Oracle,
    *,
    probes: list[Probe] | None = None,
    names: Sequence[str] | None = None,
) -> list[MutantResult]:
    probes = probes if probes is not None else light_matrix(oracle)
    selected = [m for m in MUTANTS if names is None or m.name in names]
    controls: dict[str, dict[str, int]] = {}
    out: list[MutantResult] = []
    for m in selected:
        base = MutantResult(
            name=m.name, description=m.description, layer=m.layer, setup=m.setup, status="error"
        )
        try:
            if m.setup not in controls:
                controls[m.setup], _, _ = await _evaluate(factory, oracle, probes, m.setup, None)
            ctrl = controls[m.setup]
            got, activations, note = await _evaluate(factory, oracle, probes, m.setup, m)
        except AttributeError as e:
            out.append(base.model_copy(update={"status": "not_applicable", "detail": str(e)}))
            continue
        except Exception as e:  # noqa: BLE001 — a crashing mutant run is reported, never silently "caught"
            log.warning("mutant %s errored", m.name, exc_info=True)
            out.append(base.model_copy(update={"detail": f"{type(e).__name__}: {e}"}))
            continue
        caught_by = sorted(k for k, v in got.items() if v > ctrl.get(k, 0))
        status = "caught" if caught_by else ("not_activated" if activations == 0 else "survived")
        out.append(
            base.model_copy(
                update={
                    "status": status,
                    "caught_by": caught_by,
                    "activations": activations,
                    "mutant_violations": {k: v for k, v in got.items() if v},
                    "control_violations": {k: v for k, v in ctrl.items() if v},
                    "e2e_violations": sum(
                        v for k, v in got.items() if k.startswith("e2e_http.") and k != "e2e_http.cache"
                    ),
                    "detail": note,
                }
            )
        )
    return out
