from __future__ import annotations

import random
from collections.abc import AsyncIterator
from datetime import timedelta

import pytest

from tests.llm.helpers import FakeLLMClient, RecordingMetrics, llm_client_contract
from warden.core.clock import FakeClock
from warden.core.config import Settings
from warden.core.errors import (
    AllModelsFailed,
    EmptyCompletion,
    ProviderBadRequest,
    ProviderUnavailable,
    QuotaExhausted,
    RateLimited,
    RequestTooLarge,
)
from warden.core.models import (
    ChatMessage,
    LLMRequest,
    LLMResponse,
    RateLimitSnapshot,
    StreamChunk,
    Usage,
)
from warden.llm.ratelimit import LimiterRegistry
from warden.llm.resilient import ResilientLLMClient
from warden.llm.tokens import TokenEstimator


def _req(model: str = "gpt-oss-120b", effort: str | None = "medium", max_tokens: int = 1536) -> LLMRequest:
    return LLMRequest(
        model=model,
        messages=(
            ChatMessage(role="system", content="Be brief."),
            ChatMessage(role="user", content="What is a Pod?"),
        ),
        reasoning_effort=effort,
        max_tokens=max_tokens,
    )


def _stack(settings: Settings, inner, clock: FakeClock | None = None):
    clock = clock or FakeClock()
    metrics = RecordingMetrics()
    reg = LimiterRegistry(settings, clock)
    client = ResilientLLMClient(
        inner, reg, TokenEstimator(settings), settings, clock, metrics, rng=random.Random(0)
    )
    return client, reg, metrics, clock


def _models(fake: FakeLLMClient) -> list[str]:
    return [r.model for r in fake.requests]


# --------------------------------------------------------------------------- complete
async def test_success_path_commits_and_records(settings: Settings) -> None:
    fake = FakeLLMClient(latency_ms=0)
    client, reg, metrics, _ = _stack(settings, fake)
    resp = await client.complete(_req())
    assert resp.model == "gpt-oss-120b" and resp.reasoning_effort == "medium"
    assert [a.outcome for a in resp.attempts] == ["ok"]
    assert metrics.attempts == [("gpt-oss-120b", "ok")] and metrics.failovers == []
    assert metrics.quotas and metrics.quotas[-1].model == "gpt-oss-120b"
    assert metrics.estimates and metrics.estimates[0][0] == "gpt-oss-120b"
    assert resp.ratelimit is not None
    lim = reg.get("gpt-oss-120b")
    assert await lim.daily.get("gpt-oss-120b", lim.day()) == (1, resp.usage.total_tokens)
    assert lim.snapshot().rpd_remaining == 999


async def test_failover_order_and_effort_rewrite(settings: Settings) -> None:
    fake = FakeLLMClient(latency_ms=0, fail_plan=[QuotaExhausted("tpd", model="gpt-oss-120b")])
    client, reg, metrics, _ = _stack(settings, fake)
    resp = await client.complete(_req())
    assert _models(fake) == ["gpt-oss-120b", "qwen3.8-27b"]
    assert fake.requests[1].reasoning_effort is None  # qwen does not support effort
    assert fake.requests[1].max_tokens == 1536  # max_tokens kept
    assert resp.model == "qwen3.8-27b" and resp.reasoning_effort is None
    assert [(a.model, a.outcome) for a in resp.attempts] == [
        ("gpt-oss-120b", "quota_exhausted"),
        ("qwen3.8-27b", "ok"),
    ]
    assert metrics.failovers == [("gpt-oss-120b", "qwen3.8-27b")]
    assert reg.is_exhausted("gpt-oss-120b")  # marked → next request skips it without calling
    await client.complete(_req())
    assert _models(fake)[-1] == "qwen3.8-27b" and len(fake.requests) == 3


async def test_full_chain_order(settings: Settings) -> None:
    fake = FakeLLMClient(
        latency_ms=0,
        fail_plan=[QuotaExhausted("q", model="gpt-oss-120b"), QuotaExhausted("q", model="qwen3.8-27b")],
    )
    client, *_ = _stack(settings, fake)
    resp = await client.complete(_req())
    assert _models(fake) == ["gpt-oss-120b", "qwen3.8-27b", "gemini-3.5-flash-lite"]
    assert resp.model == "gemini-3.5-flash-lite"


async def test_unavailable_retried_then_failover(settings: Settings) -> None:
    n = settings.retry.max_attempts
    fake = FakeLLMClient(
        latency_ms=0, fail_plan=[ProviderUnavailable("500", model="gpt-oss-120b", status_code=500)] * n
    )
    client, _, metrics, clock = _stack(settings, fake)
    resp = await client.complete(_req())
    assert _models(fake) == ["gpt-oss-120b"] * n + ["qwen3.8-27b"]
    assert [a.outcome for a in resp.attempts] == ["unavailable"] * n + ["ok"]
    assert resp.wait_ms == pytest.approx(clock.now() * 1000.0)  # all waiting was backoff (virtual)
    assert resp.wait_ms > 0
    assert sum(a.wait_ms for a in resp.attempts) == pytest.approx(resp.wait_ms)


async def test_unavailable_then_recovers_on_same_model(settings: Settings) -> None:
    fake = FakeLLMClient(latency_ms=0, fail_plan=[ProviderUnavailable("timeout", model="gpt-oss-120b")])
    client, *_ = _stack(settings, fake)
    resp = await client.complete(_req())
    assert resp.model == "gpt-oss-120b" and _models(fake) == ["gpt-oss-120b"] * 2


async def test_provider_rate_limit_short_retry_after_is_retried(settings: Settings) -> None:
    fake = FakeLLMClient(
        latency_ms=0, fail_plan=[RateLimited("tpm", model="gpt-oss-120b", retry_after_s=2.0, scope="tpm")]
    )
    client, _, _, clock = _stack(settings, fake)
    resp = await client.complete(_req())
    assert resp.model == "gpt-oss-120b" and clock.now() >= 2.0 and resp.wait_ms >= 2000


async def test_provider_rate_limit_long_retry_after_fails_over(settings: Settings) -> None:
    fake = FakeLLMClient(
        latency_ms=0, fail_plan=[RateLimited("tpm", model="gpt-oss-120b", retry_after_s=40.0)]
    )
    client, _, _, clock = _stack(settings, fake)
    resp = await client.complete(_req())
    assert resp.model == "qwen3.8-27b" and clock.now() == 0


async def test_local_limiter_wait_too_long_fails_over(settings: Settings) -> None:
    fake = FakeLLMClient(latency_ms=0)
    client, reg, _, clock = _stack(settings, fake)
    reg.get("gpt-oss-120b").tpm.take(10000)  # deep deficit → wait far beyond max_queue_wait_s
    resp = await client.complete(_req())
    assert _models(fake) == ["qwen3.8-27b"]  # 120b never called
    assert resp.attempts[0].outcome == "rate_limited" and resp.attempts[0].model == "gpt-oss-120b"
    assert clock.now() == 0


async def test_local_limiter_short_wait_is_waited(settings: Settings) -> None:
    fake = FakeLLMClient(latency_ms=0)
    client, reg, metrics, clock = _stack(settings, fake)
    reg.get("gpt-oss-120b").tpm.take(8000)
    resp = await client.complete(_req(max_tokens=200))
    assert resp.model == "gpt-oss-120b" and 0 < clock.now() <= settings.limiter.max_queue_wait_s
    assert resp.wait_ms == pytest.approx(clock.now() * 1000)
    assert metrics.waits[-1][0] == "gpt-oss-120b" and metrics.waits[-1][1] > 0


async def test_never_20b_to_120b(settings: Settings) -> None:
    fake = FakeLLMClient(latency_ms=0, fail_plan=[QuotaExhausted("q", model="x")] * 10)
    client, *_ = _stack(settings, fake)
    with pytest.raises(AllModelsFailed):
        await client.complete(_req("gpt-oss-20b", "low", 768))
    assert "gpt-oss-120b" not in _models(fake)
    assert _models(fake) == ["gpt-oss-20b", "qwen3.8-27b", "gemini-3.5-flash-lite"]


async def test_never_20b_to_120b_even_if_misconfigured(make_settings) -> None:
    s = make_settings({"failover": {"chains": {"gpt-oss-20b": ["gpt-oss-120b", "qwen3.8-27b"]}}})
    client, *_ = _stack(s, FakeLLMClient(latency_ms=0))
    assert client.chain_for("gpt-oss-20b") == ["gpt-oss-20b", "qwen3.8-27b"]


async def test_bad_request_never_fails_over(settings: Settings) -> None:
    fake = FakeLLMClient(
        latency_ms=0, fail_plan=[ProviderBadRequest("400", model="gpt-oss-120b", status_code=400)]
    )
    client, _, metrics, _ = _stack(settings, fake)
    with pytest.raises(ProviderBadRequest):
        await client.complete(_req())
    assert _models(fake) == ["gpt-oss-120b"] and metrics.failovers == []
    assert metrics.attempts == [("gpt-oss-120b", "bad_request")]


async def test_all_models_failed_carries_attempts_and_retry_after(settings: Settings) -> None:
    clock = FakeClock()
    soon = clock.wall() + timedelta(seconds=90)
    fake = FakeLLMClient(
        latency_ms=0,
        fail_plan=[
            QuotaExhausted("q", model="gpt-oss-120b", resets_at=clock.wall() + timedelta(hours=3)),
            QuotaExhausted("q", model="qwen3.8-27b", resets_at=soon),
            RateLimited("r", model="gemini-3.5-flash-lite", retry_after_s=60.0),
        ],
    )
    client, *_ = _stack(settings, fake, clock)
    with pytest.raises(AllModelsFailed) as ei:
        await client.complete(_req())
    e = ei.value
    assert e.retry_after_s == pytest.approx(60.0)
    assert [a.outcome for a in e.attempts] == ["quota_exhausted", "quota_exhausted", "rate_limited"]
    assert e.status_code == 503 and e.model == "gpt-oss-120b"


async def test_request_too_large_fails_over_to_model_that_fits(settings: Settings) -> None:
    fake = FakeLLMClient(latency_ms=0)
    client, *_ = _stack(settings, fake)
    big = LLMRequest(
        model="gpt-oss-120b",
        messages=(ChatMessage(role="user", content="word " * 9000),),
        max_tokens=512,
    )
    resp = await client.complete(big)
    # 120b and qwen (8000 TPM) can never fit ~9.9k tokens; flash-lite (250k TPM) can
    assert _models(fake) == ["gemini-3.5-flash-lite"]
    assert [a.outcome for a in resp.attempts] == ["too_large", "too_large", "ok"]


async def test_http_413_fails_over(settings: Settings) -> None:
    fake = FakeLLMClient(
        latency_ms=0, fail_plan=[RequestTooLarge("413", model="gpt-oss-120b", status_code=413)]
    )
    client, *_ = _stack(settings, fake)
    assert (await client.complete(_req())).model == "qwen3.8-27b"


async def test_empty_completion_retry_doubles_max_tokens(settings: Settings) -> None:
    fake = FakeLLMClient(latency_ms=0, fail_plan=[EmptyCompletion("empty", model="gpt-oss-120b")])
    client, *_ = _stack(settings, fake)
    resp = await client.complete(_req(max_tokens=768))
    assert [r.max_tokens for r in fake.requests] == [768, 1536]
    assert resp.model == "gpt-oss-120b"


async def test_empty_completion_twice_fails_over_with_original_max_tokens(settings: Settings) -> None:
    fake = FakeLLMClient(latency_ms=0, fail_plan=[EmptyCompletion("e", model="gpt-oss-120b")] * 2)
    client, *_ = _stack(settings, fake)
    resp = await client.complete(_req(max_tokens=3000))
    assert [(r.model, r.max_tokens) for r in fake.requests] == [
        ("gpt-oss-120b", 3000),
        ("gpt-oss-120b", 4096),  # capped
        ("qwen3.8-27b", 3000),
    ]
    assert resp.model == "qwen3.8-27b"


class LengthThenOK(FakeLLMClient):
    """Returns finish_reason=length with empty text the first time (reasoning ate the budget)."""

    async def complete(self, req: LLMRequest) -> LLMResponse:
        resp = await super().complete(req)
        if len(self.requests) == 1:
            return resp.model_copy(update={"text": "", "finish_reason": "length"})
        return resp


async def test_detects_empty_length_response(settings: Settings) -> None:
    fake = LengthThenOK(latency_ms=0)
    client, *_ = _stack(settings, fake)
    resp = await client.complete(_req(max_tokens=768))
    assert [r.max_tokens for r in fake.requests] == [768, 1536]
    assert [a.outcome for a in resp.attempts] == ["empty", "ok"] and resp.text


async def test_header_snapshot_syncs_limiter(settings: Settings) -> None:
    class WithHeaders(FakeLLMClient):
        async def complete(self, req: LLMRequest) -> LLMResponse:
            resp = await super().complete(req)
            snap = RateLimitSnapshot(
                model=req.model, at=0, source="headers", tpm_remaining=1200, rpd_remaining=10
            )
            return resp.model_copy(update={"ratelimit": snap})

    client, reg, metrics, _ = _stack(settings, WithHeaders(latency_ms=0))
    resp = await client.complete(_req())
    assert reg.get("gpt-oss-120b").tpm.level <= 1200
    assert resp.ratelimit.source == "headers"
    assert metrics.quotas[-1].rpd_remaining == 10  # header rpd beats local count


async def test_contract(settings: Settings) -> None:
    client, *_ = _stack(settings, FakeLLMClient(latency_ms=0))
    await llm_client_contract(client, "gpt-oss-20b")


# --------------------------------------------------------------------------- stream
async def test_stream_success(settings: Settings) -> None:
    fake = FakeLLMClient(latency_ms=0, answer_fn=lambda r: "Pods run containers [1].")
    client, reg, metrics, _ = _stack(settings, fake)
    chunks = [c async for c in client.stream(_req())]
    assert "".join(c.delta for c in chunks) == "Pods run containers [1]."
    final = chunks[-1].final
    assert final.model == "gpt-oss-120b" and [a.outcome for a in final.attempts] == ["ok"]
    lim = reg.get("gpt-oss-120b")
    assert (await lim.daily.get("gpt-oss-120b", lim.day()))[0] == 1
    assert metrics.attempts == [("gpt-oss-120b", "ok")]


async def test_stream_failover_before_first_token(settings: Settings) -> None:
    fake = FakeLLMClient(latency_ms=0, fail_plan=[QuotaExhausted("q", model="gpt-oss-120b")])
    client, _, metrics, _ = _stack(settings, fake)
    chunks = [c async for c in client.stream(_req())]
    assert chunks[-1].final.model == "qwen3.8-27b"
    assert metrics.failovers == [("gpt-oss-120b", "qwen3.8-27b")]


class DiesMidStream(FakeLLMClient):
    async def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        self.requests.append(req)
        yield StreamChunk(delta="Partial")
        raise ProviderUnavailable("connection reset", model=req.model)


async def test_stream_no_failover_after_first_token(settings: Settings) -> None:
    fake = DiesMidStream(latency_ms=0)
    client, reg, metrics, _ = _stack(settings, fake)
    got: list[str] = []
    with pytest.raises(ProviderUnavailable):
        async for c in client.stream(_req()):
            got.append(c.delta)
    assert got == ["Partial"] and _models(fake) == ["gpt-oss-120b"] and metrics.failovers == []
    assert metrics.attempts == [("gpt-oss-120b", "unavailable")]
    lim = reg.get("gpt-oss-120b")
    assert lim._pending_req == 0 and (await lim.daily.get("gpt-oss-120b", lim.day()))[0] == 1


async def test_stream_bad_request_propagates(settings: Settings) -> None:
    fake = FakeLLMClient(latency_ms=0, fail_plan=[ProviderBadRequest("400", model="gpt-oss-120b")])
    client, *_ = _stack(settings, fake)
    with pytest.raises(ProviderBadRequest):
        _ = [c async for c in client.stream(_req())]


async def test_stream_all_failed(settings: Settings) -> None:
    fake = FakeLLMClient(latency_ms=0, fail_plan=[QuotaExhausted("q", model="x")] * 3)
    client, *_ = _stack(settings, fake)
    with pytest.raises(AllModelsFailed):
        _ = [c async for c in client.stream(_req())]


async def test_stream_empty_final_retries_with_more_tokens(settings: Settings) -> None:
    class EmptyStreamOnce(FakeLLMClient):
        async def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
            if not self.requests:
                self.requests.append(req)
                yield StreamChunk(
                    final=LLMResponse(
                        text="",
                        finish_reason="length",
                        model=req.model,
                        provider="fake",
                        usage=Usage(prompt_tokens=10, completion_tokens=768, reasoning_tokens=768),
                    )
                )
                return
            async for c in super().stream(req):
                yield c

    fake = EmptyStreamOnce(latency_ms=0)
    client, *_ = _stack(settings, fake)
    chunks = [c async for c in client.stream(_req(max_tokens=768))]
    assert [r.max_tokens for r in fake.requests] == [768, 1536]
    assert [a.outcome for a in chunks[-1].final.attempts] == ["empty", "ok"]


async def test_stream_consumer_abandons_releases_pending(settings: Settings) -> None:
    fake = FakeLLMClient(latency_ms=0, answer_fn=lambda r: "a b c d e")
    client, reg, *_ = _stack(settings, fake)
    gen = client.stream(_req())
    first = await gen.__anext__()
    assert first.delta == "a"
    await gen.aclose()
    assert reg.get("gpt-oss-120b")._pending_req == 0
