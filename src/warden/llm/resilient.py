"""ResilientLLMClient: limiter + retries + failover around a provider-level LLMClient (ported from TokenWise).

Per model in ``[req.model] + failover.chains[req.model]``:
  rewrite request → estimate/reserve tokens → limiter.acquire → inner call (with retries) → commit usage →
  sync provider headers → metrics.
Fail over on QuotaExhausted, RateLimited (local wait too long, or provider retry-after > max_queue_wait_s),
ProviderUnavailable after retries, EmptyCompletion (after one retry with doubled max_tokens), RequestTooLarge.
ProviderBadRequest propagates immediately. Streams never fail over once a delta was yielded.
"""

from __future__ import annotations

import contextlib
import random
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from warden.core.clock import SystemClock
from warden.core.config import Settings
from warden.core.errors import (
    AllModelsFailed,
    EmptyCompletion,
    LLMError,
    ProviderBadRequest,
    ProviderUnavailable,
    QuotaExhausted,
    RateLimited,
    RequestTooLarge,
)
from warden.core.models import (
    AttemptOutcome,
    AttemptRecord,
    LLMRequest,
    LLMResponse,
    RateLimitSnapshot,
    StreamChunk,
)
from warden.core.protocols import Clock, LLMClient, LLMMetricsSink
from warden.llm.ratelimit import LimiterRegistry, ModelLimiter, Reservation
from warden.llm.retry import with_retries
from warden.llm.tokens import TokenEstimator

EMPTY_RETRY_MAX_TOKENS = 4096
FAILOVER_ERRORS: tuple[type[LLMError], ...] = (
    QuotaExhausted,
    RateLimited,
    ProviderUnavailable,
    RequestTooLarge,
    EmptyCompletion,
)
NO_FAILOVER_ERRORS: tuple[type[LLMError], ...] = (ProviderBadRequest,)
# Hard guard on top of config: a small-tier request must never be silently upgraded to the big model.
FORBIDDEN_FAILOVER: frozenset[tuple[str, str]] = frozenset({("gpt-oss-20b", "gpt-oss-120b")})


def outcome_for(e: BaseException) -> AttemptOutcome:
    if isinstance(e, QuotaExhausted):
        return "quota_exhausted"
    if isinstance(e, RateLimited):
        return "rate_limited"
    if isinstance(e, RequestTooLarge):
        return "too_large"
    if isinstance(e, EmptyCompletion):
        return "empty"
    if isinstance(e, ProviderBadRequest):
        return "bad_request"
    return "unavailable"


class _NoopMetrics:
    def record_attempt(self, model: str, outcome: AttemptOutcome) -> None: ...
    def record_wait(self, model: str, seconds: float) -> None: ...
    def record_failover(self, from_model: str, to_model: str) -> None: ...
    def set_quota(self, snap: RateLimitSnapshot) -> None: ...
    def record_token_estimate(self, model: str, estimated: int, actual: int) -> None: ...


@dataclass
class _Run:
    attempts: list[AttemptRecord] = field(default_factory=list)
    wait_s: float = 0.0
    pending_backoff_s: float = 0.0
    hints: list[float] = field(default_factory=list)

    def on_retry(self, _i: int, _exc: BaseException | None, delay: float) -> None:
        if delay > 0:
            self.wait_s += delay
            self.pending_backoff_s += delay

    def take_backoff(self) -> float:
        b, self.pending_backoff_s = self.pending_backoff_s, 0.0
        return b


@dataclass
class _Opened:
    req: LLMRequest
    lim: ModelLimiter
    res: Reservation
    est_raw: int
    agen: AsyncIterator[StreamChunk]
    first: StreamChunk
    started: float
    wait_s: float


async def _aclose(agen: Any) -> None:
    close = getattr(agen, "aclose", None)
    if close is not None:
        with contextlib.suppress(Exception):  # closing a broken stream must not mask the real error
            await close()


class ResilientLLMClient:
    def __init__(
        self,
        inner: LLMClient,
        limiter: LimiterRegistry,
        estimator: TokenEstimator,
        settings: Settings,
        clock: Clock | None = None,
        metrics: LLMMetricsSink | None = None,
        *,
        rng: random.Random | None = None,
    ):
        self.inner = inner
        self.limiter = limiter
        self.estimator = estimator
        self.settings = settings
        self.clock: Clock = clock or SystemClock()
        self.metrics: LLMMetricsSink = metrics if metrics is not None else _NoopMetrics()
        self.rng = rng or random.Random()

    # ------------------------------------------------------------------ policy helpers
    def chain_for(self, model: str) -> list[str]:
        out = [model]
        for m in self.settings.failover.chains.get(model, []):
            if m in out or m not in self.settings.models or (model, m) in FORBIDDEN_FAILOVER:
                continue
            out.append(m)
        return out

    def rewrite_for(self, req: LLMRequest, model: str) -> LLMRequest:
        cfg = self.settings.models.get(model)
        effort = req.reasoning_effort if cfg is not None and cfg.supports_reasoning_effort else None
        if model == req.model and effort == req.reasoning_effort:
            return req
        return req.model_copy(update={"model": model, "reasoning_effort": effort})

    def _should_retry(self, e: BaseException) -> bool:
        if isinstance(e, RateLimited):
            if e.status_code is None:  # local limiter said "too long" → fail over instead
                return False
            if e.retry_after_s is not None and e.retry_after_s > self.settings.limiter.max_queue_wait_s:
                return False
        return True

    @staticmethod
    def _is_empty(resp: LLMResponse) -> bool:
        return resp.finish_reason == "length" and not resp.text.strip()

    def _hint(self, run: _Run, e: BaseException) -> None:
        if isinstance(e, RateLimited) and e.retry_after_s is not None:
            run.hints.append(max(0.0, e.retry_after_s))
        elif isinstance(e, QuotaExhausted) and e.resets_at is not None:
            run.hints.append(max(0.0, (e.resets_at - self.clock.wall()).total_seconds()))

    def _record(
        self,
        run: _Run,
        model: str,
        outcome: AttemptOutcome,
        *,
        status: int | None = None,
        wait_s: float = 0.0,
        latency_s: float = 0.0,
    ) -> None:
        run.attempts.append(
            AttemptRecord(
                model=model,
                outcome=outcome,
                status_code=status,
                wait_ms=wait_s * 1000.0,
                latency_ms=latency_s * 1000.0,
            )
        )
        self.metrics.record_attempt(model, outcome)

    def _record_err(self, run: _Run, model: str, e: LLMError, wait_s: float, latency_s: float) -> None:
        self._record(run, model, outcome_for(e), status=e.status_code, wait_s=wait_s, latency_s=latency_s)

    @staticmethod
    def _on_error(lim: ModelLimiter, e: BaseException) -> None:
        if isinstance(e, QuotaExhausted):
            lim.mark_exhausted(e.scope, e.resets_at)

    def _quota_view(self, lim: ModelLimiter, headers: RateLimitSnapshot | None) -> RateLimitSnapshot:
        snap = lim.snapshot()
        if headers is not None and headers.rpd_remaining is not None:
            rpd = (
                headers.rpd_remaining
                if snap.rpd_remaining is None
                else min(snap.rpd_remaining, headers.rpd_remaining)
            )
            snap = snap.model_copy(update={"rpd_remaining": rpd})
        return snap

    async def _acquire(self, req: LLMRequest, run: _Run) -> tuple[ModelLimiter, Reservation, int, float]:
        lim = self.limiter.get(req.model)
        est_raw = self.estimator.estimate_prompt_raw(req)
        reserve = self.estimator.estimate_request(req)
        backoff = run.take_backoff()
        try:
            res = await lim.acquire(reserve, self.settings.limiter.max_queue_wait_s)
        except LLMError as e:
            self._on_error(lim, e)
            self._record_err(run, req.model, e, backoff, 0.0)
            raise
        run.wait_s += res.wait_s
        self.metrics.record_wait(req.model, res.wait_s)
        return lim, res, est_raw, backoff + res.wait_s

    async def _settle_ok(self, lim: ModelLimiter, res: Reservation, resp: LLMResponse, est_raw: int) -> None:
        await lim.commit(res, resp.usage)
        headers = (
            resp.ratelimit if resp.ratelimit is not None and resp.ratelimit.source == "headers" else None
        )
        if headers is not None:
            lim.sync(headers)
        self.metrics.set_quota(self._quota_view(lim, headers))
        if not resp.usage.estimated and resp.usage.prompt_tokens > 0:
            self.metrics.record_token_estimate(lim.model, est_raw, resp.usage.prompt_tokens)

    def _finalize(self, resp: LLMResponse, model: str, run: _Run) -> LLMResponse:
        return resp.model_copy(
            update={
                "model": model,
                "attempts": list(run.attempts),
                "wait_ms": run.wait_s * 1000.0,
                "ratelimit": resp.ratelimit or self.limiter.snapshot(model),
            }
        )

    def _all_failed(self, req: LLMRequest, run: _Run, last: BaseException | None) -> AllModelsFailed:
        retry_after = min(run.hints) if run.hints else None
        tried = ", ".join(f"{a.model}:{a.outcome}" for a in run.attempts) or "none"
        err = AllModelsFailed(
            f"all models failed for {req.model} (attempts: {tried}); last error: {last}",
            model=req.model,
            attempts=list(run.attempts),
            retry_after_s=retry_after,
        )
        err.__cause__ = last
        return err

    # ------------------------------------------------------------------ complete
    async def _attempt(self, req: LLMRequest, run: _Run) -> LLMResponse:
        lim, res, est_raw, waited = await self._acquire(req, run)
        t1 = self.clock.now()
        try:
            resp = await self.inner.complete(req)
        except LLMError as e:
            lim.release(res)
            self._on_error(lim, e)
            self._record_err(run, req.model, e, waited, self.clock.now() - t1)
            raise
        except BaseException:
            lim.release(res)
            raise
        latency = self.clock.now() - t1
        await self._settle_ok(lim, res, resp, est_raw)
        if self._is_empty(resp):
            self._record(run, req.model, "empty", wait_s=waited, latency_s=latency)
            raise EmptyCompletion(
                f"{req.model}: finish_reason=length with empty text (max_tokens={req.max_tokens})",
                model=req.model,
            )
        self._record(run, req.model, "ok", wait_s=waited, latency_s=latency)
        return resp

    async def _complete_on(self, req: LLMRequest, run: _Run) -> LLMResponse:
        cur, doubled = req, False
        while True:
            try:
                return await with_retries(
                    partial(self._attempt, cur, run),
                    self.settings.retry,
                    self.clock,
                    on_attempt=run.on_retry,
                    should_retry=self._should_retry,
                    rng=self.rng,
                )
            except EmptyCompletion:
                if doubled or cur.max_tokens >= EMPTY_RETRY_MAX_TOKENS:
                    raise
                doubled = True
                cur = cur.model_copy(update={"max_tokens": min(cur.max_tokens * 2, EMPTY_RETRY_MAX_TOKENS)})

    async def complete(self, req: LLMRequest) -> LLMResponse:
        run = _Run()
        chain = self.chain_for(req.model)
        last: BaseException | None = None
        for i, model in enumerate(chain):
            if i > 0:
                self.metrics.record_failover(chain[i - 1], model)
            try:
                resp = await self._complete_on(self.rewrite_for(req, model), run)
            except NO_FAILOVER_ERRORS:
                raise
            except FAILOVER_ERRORS as e:
                last = e
                self._hint(run, e)
                continue
            return self._finalize(resp, model, run)
        raise self._all_failed(req, run, last)

    # ------------------------------------------------------------------ stream
    async def _open_attempt(self, req: LLMRequest, run: _Run) -> _Opened:
        lim, res, est_raw, waited = await self._acquire(req, run)
        t1 = self.clock.now()
        agen = self.inner.stream(req)
        try:
            first = await agen.__anext__()
        except StopAsyncIteration:
            lim.release(res)
            err = ProviderUnavailable(f"{req.model}: stream ended without a final chunk", model=req.model)
            self._record_err(run, req.model, err, waited, self.clock.now() - t1)
            raise err from None
        except LLMError as e:
            await _aclose(agen)
            lim.release(res)
            self._on_error(lim, e)
            self._record_err(run, req.model, e, waited, self.clock.now() - t1)
            raise
        except BaseException:
            await _aclose(agen)
            lim.release(res)
            raise
        if first.final is not None:
            await self._settle_ok(lim, res, first.final, est_raw)
            if self._is_empty(first.final):
                await _aclose(agen)
                self._record(run, req.model, "empty", wait_s=waited, latency_s=self.clock.now() - t1)
                raise EmptyCompletion(f"{req.model}: empty streamed completion (length)", model=req.model)
        return _Opened(req, lim, res, est_raw, agen, first, t1, waited)

    async def _open_on(self, req: LLMRequest, run: _Run) -> _Opened:
        cur, doubled = req, False
        while True:
            try:
                return await with_retries(
                    partial(self._open_attempt, cur, run),
                    self.settings.retry,
                    self.clock,
                    on_attempt=run.on_retry,
                    should_retry=self._should_retry,
                    rng=self.rng,
                )
            except EmptyCompletion:
                if doubled or cur.max_tokens >= EMPTY_RETRY_MAX_TOKENS:
                    raise
                doubled = True
                cur = cur.model_copy(update={"max_tokens": min(cur.max_tokens * 2, EMPTY_RETRY_MAX_TOKENS)})

    async def _drain(self, op: _Opened, run: _Run) -> AsyncIterator[StreamChunk]:
        model = op.req.model
        try:
            chunk = op.first
            while True:
                if chunk.final is not None:
                    if not op.res.settled:
                        await self._settle_ok(op.lim, op.res, chunk.final, op.est_raw)
                    self._record(run, model, "ok", wait_s=op.wait_s, latency_s=self.clock.now() - op.started)
                    yield StreamChunk(final=self._finalize(chunk.final, model, run))
                    return
                if chunk.delta:
                    yield chunk
                try:
                    chunk = await op.agen.__anext__()
                except StopAsyncIteration:
                    raise ProviderUnavailable(
                        f"{model}: stream ended without a final chunk", model=model
                    ) from None
        except LLMError as e:
            if not op.res.settled:
                await op.lim.commit(op.res, None)  # tokens were (probably) spent: keep the reservation
            self._on_error(op.lim, e)
            self._record_err(run, model, e, op.wait_s, self.clock.now() - op.started)
            raise
        finally:
            await _aclose(op.agen)
            if not op.res.settled:  # consumer went away mid-stream
                await op.lim.commit(op.res, None)

    async def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        run = _Run()
        chain = self.chain_for(req.model)
        last: BaseException | None = None
        for i, model in enumerate(chain):
            if i > 0:
                self.metrics.record_failover(chain[i - 1], model)
            try:
                opened = await self._open_on(self.rewrite_for(req, model), run)
            except NO_FAILOVER_ERRORS:
                raise
            except FAILOVER_ERRORS as e:
                last = e
                self._hint(run, e)
                continue
            async with contextlib.aclosing(self._drain(opened, run)) as drain:
                async for chunk in drain:
                    yield chunk
            return
        raise self._all_failed(req, run, last)

    async def aclose(self) -> None:
        await self.inner.aclose()
