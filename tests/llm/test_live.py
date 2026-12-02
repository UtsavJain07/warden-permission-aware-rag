"""LIVE Groq calls (excluded by default; run with `-m live`). Budget: tests/llm/live_budget.py."""

from __future__ import annotations

import pytest

from tests.llm import live_budget
from warden.core.models import ChatMessage, LLMRequest
from warden.llm import build_llm_stack
from warden.llm.openai_compat import OpenAICompatClient
from warden.llm.tokens import TokenEstimator

pytestmark = pytest.mark.live

MODEL = live_budget.LIVE_MODEL


def _req(text: str, max_tokens: int = 256) -> LLMRequest:
    return LLMRequest(
        model=MODEL,
        messages=(
            ChatMessage(role="system", content="You are a terse assistant."),
            ChatMessage(role="user", content=text),
        ),
        reasoning_effort="low",
        max_tokens=max_tokens,
        purpose="smoke",
    )


async def test_live_groq_complete_raw_client() -> None:
    """1 call: OpenAICompatClient → Groq. Usage incl. reasoning, x-ratelimit headers, estimator accuracy."""
    live_budget.require(1)
    s = live_budget.live_settings()
    client = OpenAICompatClient(s, "groq")
    live_budget.instrument(client)
    req = _req("Reply with exactly one word: pong")
    try:
        resp = await client.complete(req)
    finally:
        await client.aclose()
    assert "pong" in resp.text.lower()
    assert resp.provider == "groq" and resp.model == MODEL and resp.reasoning_effort == "low"
    u = resp.usage
    assert u.prompt_tokens > 0 and u.completion_tokens > 0 and 0 <= u.reasoning_tokens <= u.completion_tokens
    assert not u.estimated  # Groq reports completion_tokens_details.reasoning_tokens
    snap = resp.ratelimit
    assert snap is not None and snap.source == "headers"
    assert snap.tpm_remaining is not None and snap.rpd_remaining is not None
    est = TokenEstimator(s).estimate_prompt_raw(req)
    assert abs(est - u.prompt_tokens) <= max(5, u.prompt_tokens // 10), (est, u.prompt_tokens)


async def test_live_full_stack_stream() -> None:
    """≤ 2 calls: build_llm_stack (limiter + retries) streaming from Groq."""
    live_budget.require(2)
    s = live_budget.live_settings()
    client = build_llm_stack(s)
    live_budget.instrument(client)
    try:
        chunks = [c async for c in client.stream(_req("Count from 1 to 5, separated by spaces."))]
    finally:
        await client.aclose()
    final = chunks[-1].final
    assert final is not None and sum(c.final is not None for c in chunks) == 1
    assert "".join(c.delta for c in chunks) == final.text and "3" in final.text
    assert final.model == MODEL and final.attempts and final.attempts[-1].outcome == "ok"
    assert final.usage.prompt_tokens > 0 and final.ttft_ms is not None
    lim = client.limiter.get(MODEL)
    assert (await lim.daily.get(MODEL, lim.day()))[0] >= 1
