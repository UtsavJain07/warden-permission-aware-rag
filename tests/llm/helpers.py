"""Payload builders + captured provider samples (live TokenWise calls, 2026-10-23) + fakes for the LLM tests."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from tests.conftest import ROOT
from warden.core.config import Settings, load_settings
from warden.core.models import (
    AttemptOutcome,
    AttemptRecord,
    ChatMessage,
    LLMRequest,
    LLMResponse,
    RateLimitSnapshot,
    StreamChunk,
    Usage,
)
from warden.core.protocols import LLMClient

FAKE_KEYS = {"GROQ_API_KEY": "test-key-groq", "GEMINI_API_KEY": "test-key-gemini"}


def fake_key_settings(monkeypatch: pytest.MonkeyPatch, overrides: dict | None = None) -> Settings:
    """Test-profile settings with DUMMY provider keys (env beats .env), so a request header shown in a failing
    assertion can never contain a real API key."""
    for k, v in FAKE_KEYS.items():
        monkeypatch.setenv(k, v)
    return load_settings("test", config_dir=ROOT / "config", overrides=overrides)


GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_COMPAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

# Captured from a real gpt-oss-20b response (t1.log)
GROQ_HEADERS = {
    "x-groq-region": "bom",
    "x-ratelimit-limit-requests": "1000",
    "x-ratelimit-limit-tokens": "8000",
    "x-ratelimit-remaining-requests": "999",
    "x-ratelimit-remaining-tokens": "7660",
    "x-ratelimit-reset-requests": "1m26.4s",
    "x-ratelimit-reset-tokens": "2.55s",
    "x-request-id": "req_01m5mc8verecytjb8vmf99gvny",
}

GROQ_429_TPM = {
    "error": {
        "message": "Rate limit reached for model `openai/gpt-oss-20b` in organization `org_x` service tier "
        "`on_demand` on tokens per minute (TPM): Limit 8000, Used 7406, Requested 1638. Please try again in "
        "7.83s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing",
        "type": "tokens",
        "code": "rate_limit_exceeded",
    }
}
GROQ_429_TPD = {
    "error": {
        "message": "Rate limit reached for model `openai/gpt-oss-20b` in organization `org_x` service tier "
        "`on_demand` on tokens per day (TPD): Limit 200000, Used 199500, Requested 1638. Please try again in "
        "9m48.2s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing",
        "type": "tokens",
        "code": "rate_limit_exceeded",
    }
}
GROQ_429_RPD = {
    "error": {
        "message": "Rate limit reached for model `openai/gpt-oss-120b` in organization `org_x` service tier "
        "`on_demand` on requests per day (RPD): Limit 1000, Used 1000, Requested 1. Please try again in 1m26.4s.",
        "type": "requests",
        "code": "rate_limit_exceeded",
    }
}
GROQ_413 = {
    "error": {
        "message": "Request too large for model `openai/gpt-oss-20b` in organization `org_x` service tier "
        "`on_demand` on tokens per minute (TPM): Limit 8000, Requested 9201, please reduce your message size "
        "and try again.",
        "type": "tokens",
        "code": "rate_limit_exceeded",
    }
}
GROQ_404 = {
    "error": {
        "message": "The model `no-such-model-xyz` does not exist or you do not have access to it.",
        "type": "invalid_request_error",
        "code": "model_not_found",
    }
}
GEMINI_404_LIST = [
    {
        "error": {
            "code": 404,
            "message": "models/no-such-model-xyz is not found for API version v1main, or is not supported for "
            "generateContent.",
            "status": "NOT_FOUND",
        }
    }
]


def gemini_429(per: str = "Day", retry: str = "36s") -> dict[str, Any]:
    return {
        "error": {
            "code": 429,
            "message": "You exceeded your current quota, please check your plan and billing details.",
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {
                            "quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                            "quotaId": f"GenerateRequestsPer{per}PerProjectPerModel-FreeTier",
                        }
                    ],
                },
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry},
            ],
        }
    }


def chat_completion(
    content: str = "391",
    *,
    reasoning: str | None = "Compute 17*23 = 391.",
    finish: str = "stop",
    usage: dict[str, Any] | None = None,
    model: str = "openai/gpt-oss-20b",
) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning is not None:
        msg["reasoning"] = reasoning
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1792759066,
        "model": model,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
        "usage": usage
        if usage is not None
        else {
            "completion_tokens": 20,
            "prompt_tokens": 84,
            "total_tokens": 104,
            "completion_tokens_details": {"reasoning_tokens": 10},
            "queue_time": 0.31,
            "prompt_time": 0.004,
            "completion_time": 0.02,
            "total_time": 0.026,
        },
        "x_groq": {"id": "req_1"},
    }


def _chunk(delta: dict[str, Any] | None, finish: str | None = None, **extra: Any) -> dict[str, Any]:
    c: dict[str, Any] = {
        "id": "chatcmpl-s",
        "object": "chat.completion.chunk",
        "created": 1792759084,
        "model": "openai/gpt-oss-20b",
        "choices": [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    c.update(extra)
    return c


def sse(events: list[dict[str, Any]], done: bool = True) -> str:
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
    return body + ("data: [DONE]\n\n" if done else "")


def groq_stream_events(contents: list[str] | None = None) -> list[dict[str, Any]]:
    """Mirrors t2.log: role chunk, reasoning deltas, content deltas, finish chunk with usage + x_groq.usage,
    then a final choices=[] chunk whose usage LACKS completion_tokens_details."""
    contents = contents if contents is not None else ["ConfigMap", ", Service", ", Deployment"]
    usage = {
        "completion_tokens": 22,
        "prompt_tokens": 79,
        "total_tokens": 101,
        "completion_tokens_details": {"reasoning_tokens": 7},
        "queue_time": 0.39,
    }
    ev = [
        _chunk({"role": "assistant", "content": ""}, x_groq={"id": "req_s"}),
        _chunk({"reasoning": "Need to give", "channel": "analysis"}),
        _chunk({"reasoning": " three names.", "channel": "analysis"}),
    ]
    ev += [_chunk({"content": c}) for c in contents]
    ev.append(_chunk({}, "stop", usage=usage, x_groq={"id": "req_s", "usage": usage}))
    ev.append(_chunk(None, usage={"completion_tokens": 22, "prompt_tokens": 79, "total_tokens": 101}))
    return ev


def stream_response(events: list[dict[str, Any]], headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(
        200, headers={"content-type": "text/event-stream", **(headers or {})}, text=sse(events)
    )


def request_json(call: Any) -> dict[str, Any]:
    return json.loads(call.request.content)


# --------------------------------------------------------------------------- fakes (ported from TokenWise testing)
class FakeLLMClient:
    """Answers with `answer_fn(req)`. `fail_plan` is a list of exceptions raised (in order) before successful
    answers resume. Records every request. Stream = one delta per word, then the final chunk."""

    def __init__(
        self,
        answer_fn: Callable[[LLMRequest], str] | None = None,
        latency_ms: float = 0.0,
        usage: Usage | None = None,
        fail_plan: list[Exception] | None = None,
        provider: str = "fake",
    ):
        self.answer_fn = answer_fn or (lambda req: "Fake answer based on the docs [1].")
        self.latency_ms = latency_ms
        self.usage = usage
        self.fail_plan = list(fail_plan or [])
        self.provider = provider
        self.requests: list[LLMRequest] = []

    def _usage_for(self, req: LLMRequest, text: str) -> Usage:
        if self.usage is not None:
            return self.usage
        prompt = sum(len(m.content) for m in req.messages) // 4 + 10
        out = max(1, len(text) // 4)
        reasoning = 8 if req.reasoning_effort else 0
        return Usage(prompt_tokens=prompt, completion_tokens=out + reasoning, reasoning_tokens=reasoning)

    async def complete(self, req: LLMRequest) -> LLMResponse:
        self.requests.append(req)
        if self.fail_plan:
            raise self.fail_plan.pop(0)
        if self.latency_ms:
            await asyncio.sleep(self.latency_ms / 1000.0)
        text = self.answer_fn(req)
        return LLMResponse(
            text=text,
            model=req.model,
            provider=self.provider,
            reasoning_effort=req.reasoning_effort,
            usage=self._usage_for(req, text),
            latency_ms=self.latency_ms,
            ttft_ms=self.latency_ms / 2,
            attempts=[AttemptRecord(model=req.model, outcome="ok", latency_ms=self.latency_ms)],
        )

    async def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        resp = await self.complete(req)
        words = resp.text.split(" ")
        for i, w in enumerate(words):
            yield StreamChunk(delta=w if i == 0 else " " + w)
        yield StreamChunk(final=resp)

    async def aclose(self) -> None:
        return None


class RecordingMetrics:
    """LLMMetricsSink that records every call."""

    def __init__(self) -> None:
        self.attempts: list[tuple[str, AttemptOutcome]] = []
        self.waits: list[tuple[str, float]] = []
        self.failovers: list[tuple[str, str]] = []
        self.quotas: list[RateLimitSnapshot] = []
        self.estimates: list[tuple[str, int, int]] = []

    def record_attempt(self, model: str, outcome: AttemptOutcome) -> None:
        self.attempts.append((model, outcome))

    def record_wait(self, model: str, seconds: float) -> None:
        self.waits.append((model, seconds))

    def record_failover(self, from_model: str, to_model: str) -> None:
        self.failovers.append((from_model, to_model))

    def set_quota(self, snap: RateLimitSnapshot) -> None:
        self.quotas.append(snap)

    def record_token_estimate(self, model: str, estimated: int, actual: int) -> None:
        self.estimates.append((model, estimated, actual))


async def llm_client_contract(client: LLMClient, model: str) -> None:
    """Behaviour every LLMClient must have (complete + stream shape)."""
    req = LLMRequest(model=model, messages=(ChatMessage(role="user", content="Say hi"),), max_tokens=32)
    resp = await client.complete(req)
    assert isinstance(resp, LLMResponse)
    assert isinstance(resp.text, str)
    assert resp.usage.prompt_tokens >= 0 and resp.usage.completion_tokens >= 0
    chunks: list[StreamChunk] = [c async for c in client.stream(req)]
    assert chunks, "stream must yield at least the final chunk"
    finals = [c for c in chunks if c.final is not None]
    assert len(finals) == 1 and chunks[-1].final is not None, "exactly one final chunk, and it is last"
    streamed = "".join(c.delta for c in chunks)
    assert streamed == chunks[-1].final.text
