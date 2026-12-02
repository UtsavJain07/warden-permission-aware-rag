from __future__ import annotations

import json

import httpx
import respx

from tests.llm.helpers import (
    GROQ_429_TPM,
    GROQ_HEADERS,
    GROQ_URL,
    RecordingMetrics,
    chat_completion,
    groq_stream_events,
    llm_client_contract,
    stream_response,
)
from warden.core.clock import FakeClock, SystemClock
from warden.core.config import Settings
from warden.core.models import ChatMessage, LLMRequest
from warden.core.protocols import LLMClient
from warden.llm import build_llm_stack
from warden.llm.provider_client import ProviderRouterClient
from warden.llm.ratelimit import LimiterRegistry, MemoryDailyCounter, RedisDailyCounter
from warden.llm.resilient import ResilientLLMClient
from warden.llm.tokens import TokenEstimator


async def test_build_llm_stack_wiring(settings: Settings) -> None:
    client = build_llm_stack(settings)
    try:
        assert isinstance(client, ResilientLLMClient) and isinstance(client, LLMClient)
        assert isinstance(client.inner, ProviderRouterClient)
        assert isinstance(client.limiter, LimiterRegistry) and isinstance(client.estimator, TokenEstimator)
        assert isinstance(client.limiter.daily, MemoryDailyCounter)
        assert isinstance(client.clock, SystemClock)
    finally:
        await client.aclose()
    clock = FakeClock()
    client2 = build_llm_stack(settings, clock, RecordingMetrics(), redis=object())
    assert isinstance(client2.limiter.daily, RedisDailyCounter) and client2.clock is clock
    await client2.aclose()


def _router(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content).get("stream"):
        return stream_response(groq_stream_events(["Hi", " there"]), GROQ_HEADERS)
    return httpx.Response(200, json=chat_completion("Hi there"), headers=GROQ_HEADERS)


@respx.mock
async def test_full_stack_end_to_end_with_respx(settings: Settings) -> None:
    """build_llm_stack → limiter → ProviderRouterClient → OpenAICompatClient → (mocked) Groq."""
    respx.post(GROQ_URL).mock(side_effect=_router)
    metrics = RecordingMetrics()
    client = build_llm_stack(settings, FakeClock(), metrics)
    try:
        await llm_client_contract(client, "gpt-oss-20b")
        assert metrics.attempts == [("gpt-oss-20b", "ok"), ("gpt-oss-20b", "ok")]
        # Groq headers adopted by the limiter (remaining-tokens 7660 → bucket lowered)
        assert client.limiter.get("gpt-oss-20b").tpm.level <= 7660
        assert metrics.quotas and metrics.quotas[-1].rpd_remaining == 998  # min(local 998, header 999)
    finally:
        await client.aclose()


@respx.mock
async def test_full_stack_retries_groq_429_with_retry_after(settings: Settings) -> None:
    route = respx.post(GROQ_URL).mock(
        side_effect=[
            httpx.Response(429, json=GROQ_429_TPM, headers={"retry-after": "3"}),
            httpx.Response(200, json=chat_completion("ok"), headers=GROQ_HEADERS),
        ]
    )
    clock = FakeClock()
    client = build_llm_stack(settings, clock)
    try:
        req = LLMRequest(
            model="gpt-oss-20b", messages=(ChatMessage(role="user", content="hi"),), max_tokens=64
        )
        resp = await client.complete(req)
    finally:
        await client.aclose()
    assert route.call_count == 2 and resp.text == "ok" and resp.model == "gpt-oss-20b"
    assert [a.outcome for a in resp.attempts] == ["rate_limited", "ok"]
    assert clock.now() >= 3.0  # waited at least retry-after (virtual time)
