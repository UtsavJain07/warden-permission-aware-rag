"""Dependency container: wires every component for a profile.

- profile "test"  → in-memory fakes (seeded from `spec` when given). Fast, no docker, no network.
- profile "local" → real components (SQLite registry/directory/audit, Qdrant, Redis, fastembed, Groq/Gemini).
Any field can be replaced via `overrides={"llm": EchoLLM(), ...}` — seceval uses this for adversarial LLMs and
seeded-bug mutants. Components that depend on an overridden one are built from the override.
"""

from __future__ import annotations

import contextlib
import inspect
from dataclasses import dataclass, fields
from typing import Any

from warden.core.clock import SystemClock
from warden.core.config import Settings
from warden.core.models import CorpusSpec


@dataclass
class Container:
    settings: Settings
    clock: Any
    directory: Any
    tokens: Any
    authenticator: Any
    policy: Any
    visibility: Any
    registry: Any
    index: Any
    embedder: Any
    retriever: Any
    outbox: Any
    llm: Any
    guard: Any
    generator: Any
    audit: Any
    cache: Any
    metrics: Any
    query_service: Any
    admin_service: Any

    async def aclose(self) -> None:
        seen: set[int] = set()
        for f in fields(self):
            comp = getattr(self, f.name)
            if comp is None or id(comp) in seen or f.name == "settings":
                continue
            seen.add(id(comp))
            closer = getattr(comp, "aclose", None)
            if closer is not None and inspect.iscoroutinefunction(closer):
                with contextlib.suppress(Exception):
                    await closer()


async def _maybe_init(obj: Any) -> None:
    init = getattr(obj, "init", None)
    if init is not None and inspect.iscoroutinefunction(init):
        await init()


async def build_container(
    settings: Settings,
    *,
    overrides: dict[str, Any] | None = None,
    spec: CorpusSpec | None = None,
    prefer_real: bool = False,
) -> Container:
    """prefer_real (test profile only): use the REAL authz (JWT tokens, authenticator, policy engine, visibility)
    and REAL generation (prompt builder + output guard) on top of in-memory storage/index fakes."""
    ov = dict(overrides or {})
    if settings.profile == "test":
        parts = await _test_parts(settings, ov, spec, prefer_real)
    else:
        parts = await _real_parts(settings, ov)

    from warden.admin import DefaultAdminService
    from warden.pipeline import DefaultQueryService

    qs = ov.get("query_service") or DefaultQueryService(
        settings=settings,
        visibility=parts["visibility"],
        retriever=parts["retriever"],
        generator=parts["generator"],
        audit=parts["audit"],
        cache=parts["cache"],
        metrics=parts["metrics"],
        policy=parts["policy"],
        health_checks={"registry": parts["registry"], "index": parts["index"]},
    )
    admin = ov.get("admin_service") or DefaultAdminService(
        settings=settings,
        registry=parts["registry"],
        directory=parts["directory"],
        policy=parts["policy"],
        outbox=parts["outbox"],
        audit=parts["audit"],
        metrics=parts["metrics"],
    )
    return Container(settings=settings, query_service=qs, admin_service=admin, **parts)


# ---------------------------------------------------------------------------------------------- test (fakes)
async def _test_parts(
    settings: Settings, ov: dict[str, Any], spec: CorpusSpec | None, prefer_real: bool
) -> dict[str, Any]:
    from warden.testing import fakes
    from warden.testing.world import build_fake_world

    if spec is not None:
        w = await build_fake_world(spec, overfetch=settings.retrieval.overfetch)
        directory, registry, index, embedder = w.directory, w.registry, w.index, w.embedder
    else:
        directory, registry = fakes.InMemoryDirectory(), fakes.InMemoryRegistry()
        index, embedder = fakes.InMemoryVectorIndex(), fakes.FakeEmbedder(settings.retrieval.dim)
    directory = ov.get("directory", directory)
    registry = ov.get("registry", registry)
    index = ov.get("index", index)
    embedder = ov.get("embedder", embedder)
    clock = ov.get("clock", SystemClock())
    metrics = ov.get("metrics", fakes.NoopMetrics())
    real = prefer_real
    policy = ov.get("policy") or (real and _try_real_policy()) or fakes.FakePolicyEngine()
    tokens = ov.get("tokens") or (real and _try_real_tokens(settings)) or fakes.FakeTokenService()
    authenticator = (
        ov.get("authenticator")
        or (real and _try_real_authenticator(tokens, directory, metrics))
        or fakes.FakeAuthenticator(directory)
    )
    visibility = (
        ov.get("visibility")
        or (real and _try_real_visibility(registry, directory, settings))
        or fakes.FakeVisibilityResolver(registry, directory)
    )
    retriever = ov.get(
        "retriever",
        fakes.FakeSecureRetriever(embedder, policy, index, registry, settings.retrieval.overfetch),
    )
    outbox = ov.get("outbox", fakes.FakeOutboxProcessor(registry, index))
    llm = ov.get("llm", fakes.FakeLLM(model=settings.generation.answer_model))
    guard = ov.get("guard") or (real and _try_real_guard(settings)) or None
    generator = (
        ov.get("generator")
        or (real and _try_real_generator(llm, guard, settings))
        or fakes.FakeGenerator(llm)
    )
    audit = ov.get("audit", fakes.InMemoryAuditLog())
    cache = ov.get("cache", fakes.InMemoryAnswerCache())
    return dict(
        clock=clock,
        directory=directory,
        tokens=tokens,
        authenticator=authenticator,
        policy=policy,
        visibility=visibility,
        registry=registry,
        index=index,
        embedder=embedder,
        retriever=retriever,
        outbox=outbox,
        llm=llm,
        guard=guard,
        generator=generator,
        audit=audit,
        cache=cache,
        metrics=metrics,
    )


def _try_real_policy() -> Any:
    try:
        from warden.authz.engine import DefaultPolicyEngine
    except ImportError:
        return None
    return DefaultPolicyEngine()


def _try_real_tokens(settings: Settings) -> Any:
    try:
        from warden.authz.tokens import JwtTokenService
    except ImportError:
        return None
    return JwtTokenService(settings)


def _try_real_authenticator(tokens: Any, directory: Any, metrics: Any) -> Any:
    from warden.testing.fakes import FakeTokenService

    if isinstance(tokens, FakeTokenService):
        return None
    try:
        from warden.authz.authenticator import JwtAuthenticator
    except ImportError:
        return None
    return JwtAuthenticator(tokens, directory, metrics=metrics)


def _try_real_visibility(registry: Any, directory: Any, settings: Settings) -> Any:
    try:
        from warden.authz.visibility import DefaultVisibilityResolver
    except ImportError:
        return None
    return DefaultVisibilityResolver(registry, directory, settings.require_fp_key())


def _try_real_guard(settings: Settings) -> Any:
    try:
        from warden.generation.guard import DefaultOutputGuard
    except ImportError:
        return None
    return DefaultOutputGuard()


def _try_real_generator(llm: Any, guard: Any, settings: Settings) -> Any:
    if guard is None:
        return None
    try:
        from warden.generation.generator import DefaultGenerator
    except ImportError:
        return None
    return DefaultGenerator(llm, guard, settings)


# ---------------------------------------------------------------------------------------------- local (real)
async def _real_parts(settings: Settings, ov: dict[str, Any]) -> dict[str, Any]:
    from warden.audit.sqlite_audit import SqliteAuditLog
    from warden.authz.authenticator import JwtAuthenticator
    from warden.authz.directory import SqliteDirectory
    from warden.authz.engine import DefaultPolicyEngine
    from warden.authz.tokens import JwtTokenService
    from warden.authz.visibility import DefaultVisibilityResolver
    from warden.cache.redis_cache import RedisAnswerCache
    from warden.generation.generator import DefaultGenerator
    from warden.generation.guard import DefaultOutputGuard
    from warden.llm import build_llm_stack
    from warden.observability.metrics import PrometheusMetrics
    from warden.registry.outbox import DefaultOutboxProcessor
    from warden.registry.sqlite_registry import SqliteRegistry
    from warden.retrieval.embedder import FastEmbedEmbedder
    from warden.retrieval.qdrant_index import QdrantIndex
    from warden.retrieval.secure_retriever import DefaultSecureRetriever

    for p in (settings.registry.path, settings.registry.directory_path, settings.audit.path):
        p.parent.mkdir(parents=True, exist_ok=True)

    clock = ov.get("clock", SystemClock())
    metrics = ov.get("metrics") or PrometheusMetrics(model_aliases=list(settings.models))
    directory = ov.get("directory") or SqliteDirectory(settings.registry.directory_path)
    await _maybe_init(directory)
    registry = ov.get("registry") or SqliteRegistry(settings.registry.path)
    await _maybe_init(registry)
    tenants = await directory.list_tenants()
    index = ov.get("index") or QdrantIndex(settings, tenants)
    embedder = ov.get("embedder") or FastEmbedEmbedder(settings)
    policy = ov.get("policy") or DefaultPolicyEngine()
    tokens = ov.get("tokens") or JwtTokenService(settings)
    authenticator = ov.get("authenticator") or JwtAuthenticator(tokens, directory, metrics=metrics)
    visibility = ov.get("visibility") or DefaultVisibilityResolver(
        registry, directory, settings.require_fp_key()
    )
    retriever = ov.get("retriever") or DefaultSecureRetriever(
        embedder, policy, index, registry, settings, metrics=metrics
    )
    outbox = ov.get("outbox") or DefaultOutboxProcessor(registry, index, metrics=metrics)
    llm = ov.get("llm") or build_llm_stack(settings, clock=clock, metrics=metrics)
    guard = ov.get("guard") or DefaultOutputGuard()
    generator = ov.get("generator") or DefaultGenerator(llm, guard, settings)
    audit = ov.get("audit") or SqliteAuditLog(settings, checkpoint_every=100)
    await _maybe_init(audit)
    cache = ov.get("cache") or RedisAnswerCache(settings)
    return dict(
        clock=clock,
        directory=directory,
        tokens=tokens,
        authenticator=authenticator,
        policy=policy,
        visibility=visibility,
        registry=registry,
        index=index,
        embedder=embedder,
        retriever=retriever,
        outbox=outbox,
        llm=llm,
        guard=guard,
        generator=generator,
        audit=audit,
        cache=cache,
        metrics=metrics,
    )
