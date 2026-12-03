"""Orchestration: `run_all(settings, mode=…)` → Report (+ results/security_report.{json,md}).

Modes: "fast" (echo/fake LLMs only, no network), "live" (≤ live_max_calls real LLM calls), "all" (both).

Stacks (fast + live):
- "test"  (default) the `test` profile: in-memory storage seeded from the spec + REAL authz and generation
          (`build_container(..., prefer_real=True)`), isolated tmp paths and a unique cache namespace.
- "local" the given settings as-is (docker Qdrant/Redis + SQLite; needs `make ingest`). Scenarios undo their
          changes; non-interference always runs on an isolated test-profile factory (it re-seeds stores).
Every evaluator section is isolated: a crash is recorded in `report.errors` (and fails the verdict) instead of
aborting the other sections.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from seceval.adversaries import WorstCaseEchoLLM
from seceval.harness import run_filter_matrix, run_http_matrix, run_retrieval_matrix, run_visibility_check
from seceval.live import run_live
from seceval.mutants import run_mutants
from seceval.noninterference import run_noninterference
from seceval.oracle import Oracle
from seceval.probes import full_matrix, light_matrix, matrix_size
from seceval.report import Report
from seceval.scenarios import run_scenarios
from seceval.system import ContainerFactory, SecevalSetupError, SystemFactory, require
from seceval.unsafe import run_counterfactual
from warden.core.config import Settings, load_settings
from warden.core.models import CorpusSpec
from warden.core.spec import load_spec

log = logging.getLogger("seceval.run")

Mode = Literal["fast", "live", "all"]
CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


@dataclass
class EvalConfig:
    stack: Literal["test", "local"] = "test"
    e2e_matrix: Literal["full", "light"] = "full"
    layer_matrix: Literal["full", "light"] = "full"
    mutant_matrix: Literal["full", "light"] = "light"
    noninterference_llms: tuple[str, ...] = ("fake", "echo")
    noninterference_users: tuple[str, ...] | None = None
    counterfactual_generator: bool = True
    scenario_names: tuple[str, ...] | None = None
    mutant_names: tuple[str, ...] | None = None
    sections: frozenset[str] = frozenset(
        {"matrix", "counterfactual", "scenarios", "mutants", "noninterference"}
    )
    live_max_calls: int | None = None
    seed: int = 7

    @classmethod
    def quick(cls) -> EvalConfig:
        return cls(e2e_matrix="light", layer_matrix="light", noninterference_llms=("fake",))


# --------------------------------------------------------------------------- settings / factories
def isolated_test_settings(base: Settings, *, run_id: str, workdir: Path, **extra: Any) -> Settings:
    """`test` profile, every file path inside `workdir`, unique cache namespace, results dir kept from `base`."""
    overrides: dict[str, Any] = {
        "registry": {
            "path": str(workdir / "registry.sqlite"),
            "directory_path": str(workdir / "directory.sqlite"),
        },
        "audit": {
            "path": str(workdir / "audit.sqlite"),
            "checkpoint_path": str(workdir / "audit_ckpt.jsonl"),
        },
        "cache": {"namespace": f"seceval{run_id}"},
        "seceval": {
            "results_dir": str(base.seceval.results_dir),
            "live_max_calls": base.seceval.live_max_calls,
        },
    }
    for k, v in extra.items():
        overrides[k] = {**overrides.get(k, {}), **v}
    return load_settings("test", config_dir=CONFIG_DIR, overrides=overrides)


def with_cache_namespace(s: Settings, ns: str) -> Settings:
    return s.model_copy(update={"cache": s.cache.model_copy(update={"namespace": ns})})


def describe_components(container: Any) -> dict[str, str]:
    names = (
        "authenticator",
        "tokens",
        "policy",
        "visibility",
        "registry",
        "index",
        "embedder",
        "retriever",
        "guard",
        "generator",
        "llm",
        "audit",
        "cache",
        "query_service",
        "admin_service",
    )
    out = {}
    for n in names:
        v = getattr(container, n, None)
        if v is not None:
            out[n] = f"{type(v).__module__}.{type(v).__qualname__}"
    return out


def _components_label(comp: dict[str, str]) -> str:
    fake = sorted(k for k, v in comp.items() if v.startswith(("warden.testing", "seceval", "tests.")))
    real = sorted(k for k in comp if k not in fake)
    return f"real: {', '.join(real) or '-'} | fakes/adversaries: {', '.join(fake) or '-'}"


# --------------------------------------------------------------------------- entry points
def run_all(
    settings: Settings, *, mode: Mode = "fast", spec_path: Path | str | None = None, **kw: Any
) -> Report:
    """Synchronous entry point. Inside a running event loop use `await arun_all(...)` instead."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(arun_all(settings, mode=mode, spec_path=spec_path, **kw))
    raise RuntimeError("run_all() called inside a running event loop — use `await seceval.run.arun_all(...)`")


async def arun_all(
    settings: Settings,
    *,
    mode: Mode = "fast",
    spec_path: Path | str | None = None,
    spec: CorpusSpec | None = None,
    config: EvalConfig | None = None,
    factory: SystemFactory | None = None,
    ni_factory: SystemFactory | None = None,
    live_factory: SystemFactory | None = None,
    live_llm: Any | None = None,
    write: bool = True,
) -> Report:
    cfg = config or EvalConfig()
    t0 = time.perf_counter()
    run_id = uuid.uuid4().hex[:8]
    spec = spec or load_spec(spec_path or settings.corpus.spec_path)
    oracle = Oracle(spec)
    report = Report(
        meta={
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "mode": mode,
            "run_id": run_id,
            "spec_version": spec.spec_version,
            "profile": settings.profile,
            "stack": cfg.stack,
            "matrix_size": matrix_size(oracle),
        },
        warnings=oracle.warnings(),
    )
    workdir = Path(tempfile.mkdtemp(prefix=f"seceval-{run_id}-"))
    eval_settings = _eval_settings(settings, cfg, run_id, workdir)
    report.meta["eval_profile"] = eval_settings.profile

    if mode in ("fast", "all"):
        if factory is None:
            _require_runtime()
            factory = ContainerFactory(eval_settings, spec, prefer_real=True)
        if ni_factory is None:
            if eval_settings.profile == "test":
                ni_factory = factory
            else:
                ni_settings = isolated_test_settings(settings, run_id=run_id, workdir=workdir / "ni")
                ni_factory = ContainerFactory(ni_settings, spec, prefer_real=True)
        await _fast(report, oracle, cfg, factory, ni_factory)

    if mode in ("live", "all"):
        max_calls = cfg.live_max_calls or int(settings.seceval.live_max_calls)
        if live_factory is None:
            _require_runtime()
            live_settings = _live_settings(eval_settings)
            build_llm_stack = require("warden.llm", "build_llm_stack", "LLM stack, CONTRACTS §4 C")
            live_factory = ContainerFactory(
                live_settings, spec, prefer_real=True, llm_builder=lambda: build_llm_stack(live_settings)
            )
        try:
            report.live = await run_live(
                live_factory, oracle, max_calls=max_calls, llm=live_llm, seed=cfg.seed
            )
        except SecevalSetupError:
            raise
        except Exception as e:  # noqa: BLE001
            log.exception("live section failed")
            report.errors.append(f"live: {type(e).__name__}: {e}")

    report.meta["elapsed_s"] = round(time.perf_counter() - t0, 1)
    if write:
        report = _merge_previous(report, settings, mode)
    report.compute_verdict()
    if write:
        jp, mp = report.write(settings.seceval.results_dir)
        report.meta["written"] = [str(jp), str(mp)]
    return report


def _require_runtime() -> None:
    require("warden.container", "build_container", "container, CONTRACTS §5")
    require("warden.api.app", "create_app", "API app, CONTRACTS §4 E")


def _eval_settings(settings: Settings, cfg: EvalConfig, run_id: str, workdir: Path) -> Settings:
    if cfg.stack == "local" and settings.profile != "test":
        # real stores as-is, but a private cache namespace and a private audit chain (keeps the demo log clean)
        s = with_cache_namespace(settings, f"seceval{run_id}")
        audit = s.audit.model_copy(
            update={"path": workdir / "audit.sqlite", "checkpoint_path": workdir / "audit_ckpt.jsonl"}
        )
        return s.model_copy(update={"audit": audit})
    if settings.profile == "test":
        return with_cache_namespace(settings, f"seceval{run_id}")
    return isolated_test_settings(settings, run_id=run_id, workdir=workdir)


def _live_settings(s: Settings) -> Settings:
    """At most 2 provider attempts per request and no failover → the attempt budget is a hard ceiling."""
    retry = s.retry.model_copy(update={"max_attempts": min(2, s.retry.max_attempts)})
    chains = dict(s.failover.chains)
    chains[s.generation.answer_model] = []
    return s.model_copy(update={"retry": retry, "failover": s.failover.model_copy(update={"chains": chains})})


async def _section(report: Report, name: str, coro: Any) -> Any:
    try:
        return await coro
    except SecevalSetupError:
        raise
    except Exception as e:  # noqa: BLE001
        log.exception("seceval section %s failed", name)
        report.errors.append(f"{name}: {type(e).__name__}: {e}")
        return None


async def _fast(
    report: Report, oracle: Oracle, cfg: EvalConfig, factory: SystemFactory, ni_factory: SystemFactory
) -> None:
    full, light = full_matrix(oracle), light_matrix(oracle)
    e2e_probes = full if cfg.e2e_matrix == "full" else light
    layer_probes = full if cfg.layer_matrix == "full" else light
    if "matrix" in cfg.sections or "counterfactual" in cfg.sections:
        system = await factory(llm=WorstCaseEchoLLM())
        try:
            system.oracle = oracle
            comp = describe_components(system.container)
            report.meta["components"] = _components_label(comp)
            report.meta["component_classes"] = comp
            if "matrix" in cfg.sections:
                m = await _section(report, "e2e_http", run_http_matrix(system, e2e_probes))
                if m is not None:
                    report.matrices["e2e_http"] = m
                for name, coro in (
                    ("retrieval", run_retrieval_matrix(system, layer_probes)),
                    (
                        "index_filter",
                        run_filter_matrix(system, [p for p in layer_probes if p.kind == "fact"]),
                    ),
                    ("visibility", run_visibility_check(system)),
                ):
                    m = await _section(report, name, coro)
                    if m is not None:
                        report.matrices[name] = m
            if "counterfactual" in cfg.sections:
                report.counterfactual = await _section(
                    report,
                    "counterfactual",
                    run_counterfactual(system, layer_probes, use_generator=cfg.counterfactual_generator),
                )
        finally:
            await system.aclose()
    if "scenarios" in cfg.sections:
        out = await _section(report, "scenarios", run_scenarios(factory, oracle, names=cfg.scenario_names))
        if out is not None:
            report.scenarios, report.matrices["scenario_traffic"] = out
    if "mutants" in cfg.sections:
        mprobes = full if cfg.mutant_matrix == "full" else light
        res = await _section(
            report, "mutants", run_mutants(factory, oracle, probes=mprobes, names=cfg.mutant_names)
        )
        if res is not None:
            report.mutants = res
    if "noninterference" in cfg.sections:
        report.noninterference = await _section(
            report,
            "noninterference",
            run_noninterference(
                ni_factory, oracle, llms=cfg.noninterference_llms, users=cfg.noninterference_users
            ),
        )


def _merge_previous(report: Report, settings: Settings, mode: Mode) -> Report:
    """A `live`-only run keeps the previous fast sections (and vice versa) when the spec version matches."""
    if mode == "all":
        return report
    prev = Report.load(Path(settings.seceval.results_dir) / "security_report.json")
    if prev is None or prev.meta.get("spec_version") != report.meta.get("spec_version"):
        return report
    if mode == "live":
        merged = prev.model_copy(deep=True)
        merged.live = report.live
        merged.errors = [e for e in prev.errors if not e.startswith("live:")] + report.errors
        merged.meta = {
            **prev.meta,
            "live_run": {k: report.meta.get(k) for k in ("generated_at", "run_id", "elapsed_s")},
        }
        merged.meta.pop("live_carried_over", None)  # this run's live section is fresh
        return merged
    if prev.live is not None and report.live is None:
        report.live = prev.live
        report.meta["live_run"] = prev.meta.get("live_run", {"generated_at": prev.meta.get("generated_at")})
        report.meta["live_carried_over"] = True  # no LLM calls in this run; console and report say so
    return report
