"""DefaultQueryService — the request pipeline.

Order per request (CONTRACTS.md §5):
  1. visibility SNAPSHOT (epoch, directory version, readable {doc: acl_version}, HMAC fingerprint)
  2. cache lookup with a key derived from the snapshot; on hit, revalidate every context doc against the snapshot
  3. secure retrieval (index filter + authoritative registry recheck), then keep only hits whose doc is readable in
     the SNAPSHOT (so a cached answer is always consistent with the epoch it's keyed under)
  4. generation (authorized chunks only) + output guard
  5. cache write (same snapshot key; never for guard-blocked answers)
  6. audit append — FAIL CLOSED: if the event can't be written, the caller gets 503, not an answer
  7. a fresh, caller-specific trace (never cached, never contains other users' data)
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Sequence
from typing import Any

from warden.core import policy as core_policy
from warden.core.config import Settings
from warden.core.errors import AuditError, CacheError
from warden.core.models import (
    PLATFORM_TENANT,
    AuditEvent,
    CachedAnswer,
    Citation,
    ContextDoc,
    GenerationResult,
    Principal,
    QueryResult,
    QueryTrace,
    RetrievedChunk,
    Visibility,
    now_us,
)
from warden.core.protocols import (
    AnswerCache,
    AppMetrics,
    AuditLog,
    Generator,
    PolicyEngine,
    SecureRetriever,
    VisibilityResolver,
)
from warden.core.textutil import REFUSAL_TEXT, answer_cache_key, hmac_hex, normalize_query

log = logging.getLogger("warden.pipeline")

# Domain separation: query HMACs must never be usable as audit-chain hashes (same key, different tag).
QUERY_HMAC_TAG = "warden/v1/query"


def _ms(t0: float) -> int:
    return int(round((time.perf_counter() - t0) * 1000))


class DefaultQueryService:
    def __init__(
        self,
        *,
        settings: Settings,
        visibility: VisibilityResolver,
        retriever: SecureRetriever,
        generator: Generator,
        audit: AuditLog,
        cache: AnswerCache,
        metrics: AppMetrics,
        policy: PolicyEngine,
        health_checks: dict[str, Any] | None = None,
    ) -> None:
        self.s = settings
        self.visibility = visibility
        self.retriever = retriever
        self.generator = generator
        self.audit = audit
        self.cache = cache
        self.metrics = metrics
        self.policy = policy
        self._health = health_checks or {}
        self._audit_key = settings.require_audit_key()

    # ------------------------------------------------------------------ public
    async def run(self, principal: Principal, query: str, request_id: str) -> QueryResult:
        t_total = time.perf_counter()
        lat: dict[str, int] = {}
        top_k = self.s.retrieval.top_k
        model_alias = self.s.generation.answer_model

        if not principal.active:  # authenticator rejects these; principal_for() can still yield one
            result = self._result(principal, request_id, REFUSAL_TEXT, True, [], [], None, {}, lat)
            await self._audit_query(
                principal, request_id, query, None, result, "disabled", [], None, t_total, top_k
            )
            self.metrics.record_query("refused")
            return result

        # 1. visibility snapshot
        t = time.perf_counter()
        vis = await self.visibility.resolve(principal)
        lat["visibility"] = _ms(t)
        self.metrics.observe_stage("visibility", lat["visibility"] / 1000)

        key = answer_cache_key(
            namespace=self.s.cache.namespace,
            tenant_id=principal.tenant_id,
            acl_epoch=vis.epoch,
            visibility_fp=vis.fingerprint,
            policy_version=self.policy.version,
            prompt_version=self.s.generation.prompt_version,
            model=model_alias,
            top_k=top_k,
            normalized_query=normalize_query(query),
        )

        # 2. cache lookup + revalidation
        cache_status, cached = await self._cache_lookup(key, principal, vis, lat)

        hits: list[RetrievedChunk] = []
        gen: GenerationResult | None = None
        try:
            if cached is not None:
                answer, refused, citations = cached.answer, cached.refused, list(cached.citations)
                context_doc_ids = sorted(cached.context_doc_versions)
                model_used: str | None = cached.model
                tokens: dict[str, int] = {}
            else:
                # 3. secure retrieval + snapshot consistency
                t = time.perf_counter()
                retrieval = await self.retriever.retrieve(principal, query, top_k)
                lat["retrieve"] = _ms(t)
                self.metrics.observe_stage("retrieve", lat["retrieve"] / 1000)
                if retrieval.dropped:
                    self.metrics.record_recheck_dropped(len(retrieval.dropped))
                    await self._security_alert(
                        principal,
                        request_id,
                        "recheck_denied",
                        count=len(retrieval.dropped),
                        extra={"chunk_ids": list(retrieval.dropped)[:50]},
                    )
                hits = self._snapshot_consistent(retrieval.hits, vis)

                # 4. generation + guard
                t = time.perf_counter()
                gen = await self.generator.generate(query, hits)
                lat["generate"] = _ms(t)
                self.metrics.observe_stage("generate", lat["generate"] / 1000)
                if gen.guard.blocked:
                    self.metrics.record_guard_block()
                    await self._security_alert(
                        principal,
                        request_id,
                        "canary_leak",
                        count=len(gen.guard.unexpected_canaries),
                        extra={"canaries": list(gen.guard.unexpected_canaries)[:20]},
                    )
                answer, refused, citations = gen.answer, gen.refused, list(gen.citations)
                # the generator may trim context to its token budget: report/cache ONLY what the model saw
                if gen.context_chunk_ids:
                    in_ctx = set(gen.context_chunk_ids)
                    hits = [h for h in hits if h.chunk.chunk_id in in_ctx]
                context_doc_ids = sorted({h.chunk.doc_id for h in hits})
                model_used = gen.llm.model if gen.llm else None
                tokens = {}
                if gen.llm is not None:
                    u = gen.llm.usage
                    tokens = {
                        "prompt": u.prompt_tokens,
                        "reasoning": u.reasoning_tokens,
                        "output": u.output_tokens,
                    }
                    self.metrics.record_tokens(
                        gen.llm.model, u.prompt_tokens, u.reasoning_tokens, u.output_tokens
                    )

                # 5. cache write (same snapshot)
                await self._cache_write(key, principal, vis, gen, hits, cache_status, model_alias)
        except AuditError:
            raise
        except Exception as e:
            # audit the failed attempt (best effort), then surface the error (API maps it to 503/500)
            try:
                await self.audit.append(
                    AuditEvent(
                        tenant_id=principal.tenant_id,
                        event_type="query",
                        actor=principal.user_id,
                        request_id=request_id,
                        ts_us=now_us(),
                        details={
                            "error": type(e).__name__,
                            "query_hmac": hmac_hex(self._audit_key, QUERY_HMAC_TAG, query),
                            "query_len": len(query),
                            "policy_version": self.policy.version,
                        },
                    )
                )
            except AuditError:
                self.metrics.record_audit_failure()
            self.metrics.record_query("error")
            raise

        result = self._result(
            principal, request_id, answer, refused, citations, hits, model_used, tokens, lat
        )
        # 6. audit (fail closed)
        await self._audit_query(
            principal, request_id, query, vis, result, cache_status, context_doc_ids, gen, t_total, top_k
        )
        lat["total"] = _ms(t_total)
        result.trace.latency_ms["total"] = lat["total"]
        self.metrics.observe_stage("total", lat["total"] / 1000)
        self.metrics.record_query("refused" if refused else "answered")
        return result

    async def health(self) -> dict[str, Any]:
        checks: dict[str, Any] = {}
        for name, comp in {"audit": self.audit, "cache": self.cache, **self._health}.items():
            try:
                checks[name] = bool(await comp.healthy())
            except Exception:  # noqa: BLE001
                checks[name] = False
        return {"status": "ok" if all(checks.values()) else "degraded", "checks": checks}

    # ------------------------------------------------------------------ steps
    async def _cache_lookup(
        self, key: str, principal: Principal, vis: Visibility, lat: dict[str, int]
    ) -> tuple[str, CachedAnswer | None]:
        if not self.s.cache.enabled:
            self.metrics.record_cache("disabled")
            return "disabled", None
        t = time.perf_counter()
        try:
            entry = await self.cache.get(key)
        except CacheError:
            self.metrics.record_cache("error")
            return "error", None
        finally:
            lat["cache"] = _ms(t)
        if entry is None:
            self.metrics.record_cache("miss")
            return "miss", None
        valid = (
            entry.tenant_id == principal.tenant_id
            and entry.visibility_fp == vis.fingerprint
            and entry.acl_epoch == vis.epoch
            and all(vis.readable.get(d) == v for d, v in entry.context_doc_versions.items())
            and all(c.doc_id in vis.readable for c in entry.citations)
        )
        if not valid:
            self.metrics.record_cache("revalidation_failed")
            await self._security_alert(principal, "", "cache_revalidation_failed", count=1, extra={})
            return "miss", None
        self.metrics.record_cache("hit")
        return "hit", entry

    @staticmethod
    def _snapshot_consistent(hits: Sequence[RetrievedChunk], vis: Visibility) -> list[RetrievedChunk]:
        # hits carry the REGISTRY's acl_version (set by the retriever's recheck); require it to equal the snapshot's,
        # so a cached answer is always derived from exactly the ACL state its key (epoch, fingerprint) describes
        kept = [
            h
            for h in hits
            if h.chunk.tenant_id == vis.tenant_id and vis.readable.get(h.chunk.doc_id) == h.chunk.acl_version
        ]
        return [RetrievedChunk(chunk=h.chunk, score=h.score, rank=i + 1) for i, h in enumerate(kept)]

    async def _cache_write(
        self,
        key: str,
        principal: Principal,
        vis: Visibility,
        gen: GenerationResult,
        hits: Sequence[RetrievedChunk],
        cache_status: str,
        model_alias: str,
    ) -> None:
        if not self.s.cache.enabled or cache_status == "error" or gen.guard.blocked:
            return
        if gen.llm is not None and gen.llm.finish_reason not in ("stop", "end_turn"):
            return
        if not gen.refused and len(gen.answer) < self.s.cache.min_answer_chars:
            return
        entry = CachedAnswer(
            tenant_id=principal.tenant_id,
            visibility_fp=vis.fingerprint,
            acl_epoch=vis.epoch,
            answer=gen.answer,
            refused=gen.refused,
            citations=list(gen.citations),
            context_doc_versions={d: vis.readable[d] for d in {h.chunk.doc_id for h in hits}},
            model=gen.llm.model if gen.llm else model_alias,
            created_at_us=now_us(),
        )
        try:
            await self.cache.put(key, entry, self.s.cache.ttl_s)
        except CacheError:
            self.metrics.record_cache("error")

    def _result(
        self,
        principal: Principal,
        request_id: str,
        answer: str,
        refused: bool,
        citations: list[Citation],
        hits: Sequence[RetrievedChunk],
        model: str | None,
        tokens: dict[str, int],
        lat: dict[str, int],
    ) -> QueryResult:
        context_docs: list[ContextDoc] = []
        seen: set[str] = set()
        for h in hits:
            if h.chunk.doc_id in seen:
                continue
            seen.add(h.chunk.doc_id)
            dec = core_policy.evaluate(principal, h.chunk.acl)
            context_docs.append(
                ContextDoc(
                    doc_id=h.chunk.doc_id,
                    title=h.chunk.title,
                    classification=h.chunk.acl.classification,
                    score=round(h.score, 4),
                    access_reason=dec.label() if dec.allowed else "granted",
                )
            )
        trace = QueryTrace(
            request_id=request_id,
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            tenancy=self._tenancy(principal),
            policy_version=self.policy.version,
            access=principal.access_summary(),
            context_docs=context_docs,
            model=model,
            tokens=tokens,
            latency_ms=dict(lat),
        )
        return QueryResult(
            request_id=request_id, answer=answer, refused=refused, citations=citations, trace=trace
        )

    def _tenancy(self, principal: Principal) -> str:
        idx = getattr(self.retriever, "index", None)
        try:
            col = idx.collection_for(principal.tenant_id) if idx is not None else ""
        except Exception:  # noqa: BLE001
            col = ""
        return "siloed" if col and col != self.s.retrieval.pooled_collection else "pooled"

    # ------------------------------------------------------------------ audit
    async def _audit_query(
        self,
        principal: Principal,
        request_id: str,
        query: str,
        vis: Visibility | None,
        result: QueryResult,
        cache_status: str,
        context_doc_ids: list[str],
        gen: GenerationResult | None,
        t_total: float,
        top_k: int,
    ) -> None:
        details: dict[str, Any] = {
            "query_hmac": hmac_hex(self._audit_key, QUERY_HMAC_TAG, query),
            "query_len": len(query),
            "visibility_fp": vis.fingerprint[:16] if vis else "",
            "acl_epoch": vis.epoch if vis else -1,
            "policy_version": self.policy.version,
            "tenancy": result.trace.tenancy,
            "top_k": top_k,
            "context_doc_ids": context_doc_ids,
            "cited_doc_ids": sorted({c.doc_id for c in result.citations}),
            "cache": cache_status,
            "model": result.trace.model or "",
            "refused": result.refused,
            "answer_sha256": hashlib.sha256(result.answer.encode("utf-8")).hexdigest(),
            "latency_ms": _ms(t_total),
            "tokens_total": int(sum(result.trace.tokens.values())),
        }
        if self.s.audit.store_query_text:
            details["query_text"] = query
        t = time.perf_counter()
        try:
            await self.audit.append(
                AuditEvent(
                    tenant_id=principal.tenant_id,
                    event_type="query",
                    actor=principal.user_id,
                    request_id=request_id,
                    ts_us=now_us(),
                    details=details,
                )
            )
        except AuditError:
            self.metrics.record_audit_failure()
            raise
        finally:
            self.metrics.observe_audit_append(time.perf_counter() - t)

    async def _security_alert(
        self, principal: Principal, request_id: str, kind: str, *, count: int, extra: dict[str, Any]
    ) -> None:
        """Security alerts always go to the _platform chain (never a tenant chain)."""
        self.metrics.record_security_alert(kind)
        log.warning("security_alert kind=%s count=%d request_id=%s", kind, count, request_id)
        try:
            await self.audit.append(
                AuditEvent(
                    tenant_id=PLATFORM_TENANT,
                    event_type="security_alert",
                    actor="system",
                    request_id=request_id,
                    ts_us=now_us(),
                    details={
                        "kind": kind,
                        "tenant_id": principal.tenant_id,
                        "user_id": principal.user_id,
                        "request_id": request_id,
                        "count": count,
                        **extra,
                    },
                )
            )
        except AuditError:
            self.metrics.record_audit_failure()
            raise
