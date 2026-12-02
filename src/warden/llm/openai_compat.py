"""LLMClient for OpenAI-compatible providers (Groq, Gemini OpenAI-compat endpoint)."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from typing import Any

import httpx
import openai
from openai import AsyncOpenAI

from warden.core.clock import SystemClock
from warden.core.config import ModelCfg, Settings
from warden.core.errors import LLMError, ProviderBadRequest, ProviderUnavailable
from warden.core.models import LLMRequest, LLMResponse, RateLimitSnapshot, StreamChunk, Usage
from warden.core.protocols import Clock
from warden.llm._common import (
    ThinkFilter,
    api_key_for_provider,
    merged_messages,
    strip_thinking,
    thinking_text,
)
from warden.llm.headers import classify_error, has_ratelimit_headers, parse_groq_headers
from warden.llm.tokens import TokenEstimator, count_tokens
from warden.llm.usage import as_dict, merge_stream_usage, usage_from_openai

_SCHEMA_NAME = re.compile(r"[^a-zA-Z0-9_-]")


def response_format_for(req: LLMRequest, cfg: ModelCfg) -> dict[str, Any] | None:
    if req.response_format != "json" or cfg.json_mode == "prompt":
        return None
    if cfg.json_mode == "json_schema" and req.json_schema:
        js = req.json_schema
        if "schema" in js and isinstance(js.get("schema"), dict):  # already {"name", "schema", ...}
            spec = {
                "name": js.get("name", "response"),
                "strict": js.get("strict", True),
                "schema": js["schema"],
            }
        else:
            name = _SCHEMA_NAME.sub("_", str(js.get("title", "response")))[:64] or "response"
            spec = {"name": name, "strict": True, "schema": js}
        return {"type": "json_schema", "json_schema": spec}
    return {"type": "json_object"}


def effort_param(req: LLMRequest, cfg: ModelCfg) -> str | None:
    if not cfg.supports_reasoning_effort or req.reasoning_effort is None:
        return None
    if cfg.effort_map:
        return cfg.effort_map.get(req.reasoning_effort)
    return req.reasoning_effort


def map_openai_error(e: Exception, model: str, wall: Any = None) -> LLMError:
    if isinstance(e, LLMError):
        return e
    if isinstance(e, openai.APIStatusError):
        return classify_error(e.status_code, e.body, e.response.headers, model, wall=wall)
    if isinstance(e, openai.APITimeoutError | httpx.TimeoutException):
        return ProviderUnavailable(f"{model}: timeout", model=model, status_code=None)
    if isinstance(e, openai.APIConnectionError | httpx.TransportError):
        return ProviderUnavailable(f"{model}: connection error: {e}", model=model, status_code=None)
    if isinstance(e, openai.APIError):  # e.g. an error event inside an SSE stream
        return classify_error(None, getattr(e, "body", None) or str(e), {}, model, wall=wall)
    return ProviderUnavailable(f"{model}: {type(e).__name__}: {e}", model=model, status_code=None)


class OpenAICompatClient:
    """One instance per provider (`kind: openai_compat`)."""

    def __init__(
        self,
        settings: Settings,
        provider_name: str,
        clock: Clock | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.settings = settings
        self.provider = settings.providers[provider_name]
        if self.provider.kind != "openai_compat":
            raise ValueError(f"provider {provider_name!r} is not openai_compat")
        self.clock: Clock = clock or SystemClock()
        self.estimator = TokenEstimator(settings)
        timeouts = [m.timeout_s for m in settings.models.values() if m.provider == provider_name]
        read_timeout = max(timeouts, default=60.0)
        self._http = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(read_timeout, connect=self.provider.connect_timeout_s)
        )
        self._client = AsyncOpenAI(
            api_key=api_key_for_provider(settings, self.provider) or "missing-api-key",
            base_url=self.provider.base_url,
            max_retries=0,
            http_client=self._http,
        )

    # ------------------------------------------------------------------ request building
    def _cfg(self, req: LLMRequest) -> ModelCfg:
        cfg = self.settings.models.get(req.model)
        if cfg is None or cfg.provider != self.provider.name:
            raise ProviderBadRequest(
                f"model {req.model!r} is not served by provider {self.provider.name!r}", model=req.model
            )
        return cfg

    def build_params(self, req: LLMRequest, cfg: ModelCfg) -> dict[str, Any]:
        msgs = merged_messages(req, cfg.supports_system_role)
        params: dict[str, Any] = {
            "model": cfg.id,
            "messages": [{"role": m.role, "content": m.content} for m in msgs],
            "temperature": req.temperature,
            self.provider.max_tokens_param: req.max_tokens,
        }
        eff = effort_param(req, cfg)
        if eff is not None:
            params["reasoning_effort"] = eff
        rf = response_format_for(req, cfg)
        if rf is not None:
            params["response_format"] = rf
        if cfg.extra_body:
            params["extra_body"] = dict(cfg.extra_body)
        return params

    def _snapshot(self, alias: str, headers: Any) -> RateLimitSnapshot | None:
        if not self.provider.sends_ratelimit_headers or not has_ratelimit_headers(headers):
            return None
        return parse_groq_headers(alias, headers, self.clock.now())

    def _fallback_usage(self, req: LLMRequest, text: str, reasoning: str | None) -> Usage:
        r = count_tokens(reasoning or "")
        return Usage(
            prompt_tokens=self.estimator.estimate_prompt_raw(req),
            completion_tokens=count_tokens(text) + r,
            reasoning_tokens=r,
            estimated=True,
        )

    # ------------------------------------------------------------------ LLMClient
    async def complete(self, req: LLMRequest) -> LLMResponse:
        cfg = self._cfg(req)
        params = self.build_params(req, cfg)
        t0 = self.clock.now()
        try:
            raw = await self._client.chat.completions.with_raw_response.create(
                **params, timeout=cfg.timeout_s
            )
            completion = raw.parse()
        except Exception as e:  # noqa: BLE001 — every provider failure becomes a typed LLMError
            raise map_openai_error(e, req.model, self.clock.wall()) from e
        latency_ms = (self.clock.now() - t0) * 1000.0
        if not completion.choices:
            raise ProviderUnavailable(
                f"{req.model}: response had no choices", model=req.model, status_code=200
            )
        choice = completion.choices[0]
        content = choice.message.content or ""
        extra = choice.message.model_extra or {}
        reasoning = extra.get("reasoning") or extra.get("reasoning_content") or None
        if cfg.strip_thinking:
            reasoning = reasoning or thinking_text(content)
            content = strip_thinking(content)
        if completion.usage is not None:
            usage = usage_from_openai(completion.usage, cfg, reasoning)
        else:
            usage = self._fallback_usage(req, content, reasoning)
        return LLMResponse(
            text=content,
            reasoning_text=reasoning,
            finish_reason=choice.finish_reason or "stop",
            model=req.model,
            provider=self.provider.name,
            reasoning_effort=req.reasoning_effort if effort_param(req, cfg) else None,
            usage=usage,
            latency_ms=latency_ms,
            ttft_ms=None,
            ratelimit=self._snapshot(req.model, raw.headers),
        )

    async def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        cfg = self._cfg(req)
        params = self.build_params(req, cfg)
        params["stream"] = True
        if cfg.supports_stream_usage:
            params["stream_options"] = {"include_usage": True}
        t0 = self.clock.now()
        try:
            raw = await self._client.chat.completions.with_raw_response.create(
                **params, timeout=cfg.timeout_s
            )
            stream = raw.parse()
        except Exception as e:  # noqa: BLE001
            raise map_openai_error(e, req.model, self.clock.wall()) from e
        snapshot = self._snapshot(req.model, raw.headers)
        filt = ThinkFilter() if cfg.strip_thinking else None
        parts: list[str] = []
        reasoning_parts: list[str] = []
        usage_d: dict[str, Any] | None = None
        groq_usage: dict[str, Any] | None = None
        finish: str | None = None
        ttft_ms: float | None = None
        try:
            async for chunk in stream:
                if chunk.usage is not None:
                    usage_d = merge_stream_usage(usage_d, chunk.usage)
                xg = (chunk.model_extra or {}).get("x_groq")
                if isinstance(xg, dict) and isinstance(xg.get("usage"), dict):
                    groq_usage = xg["usage"]
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                dx = choice.delta.model_extra or {}
                r = dx.get("reasoning") or dx.get("reasoning_content")
                if r:
                    reasoning_parts.append(r)
                if choice.delta.content:
                    text = filt.feed(choice.delta.content) if filt else choice.delta.content
                    if text:
                        if ttft_ms is None:
                            ttft_ms = (self.clock.now() - t0) * 1000.0
                        parts.append(text)
                        yield StreamChunk(delta=text)
                if choice.finish_reason:
                    finish = choice.finish_reason
            if filt:
                tail = filt.flush()
                if tail:
                    if ttft_ms is None:
                        ttft_ms = (self.clock.now() - t0) * 1000.0
                    parts.append(tail)
                    yield StreamChunk(delta=tail)
        except Exception as e:  # noqa: BLE001
            raise map_openai_error(e, req.model, self.clock.wall()) from e
        finally:
            await stream.close()
        text = "".join(parts)
        reasoning = "".join(reasoning_parts) or (filt.thinking if filt else None)
        if usage_d is None and groq_usage:
            usage_d = as_dict(groq_usage)
        elif usage_d is not None and groq_usage:
            usage_d = merge_stream_usage(groq_usage, usage_d)
        usage = (
            usage_from_openai(usage_d, cfg, reasoning)
            if usage_d
            else self._fallback_usage(req, text, reasoning)
        )
        yield StreamChunk(
            final=LLMResponse(
                text=text,
                reasoning_text=reasoning,
                finish_reason=finish or "stop",
                model=req.model,
                provider=self.provider.name,
                reasoning_effort=req.reasoning_effort if effort_param(req, cfg) else None,
                usage=usage,
                latency_ms=(self.clock.now() - t0) * 1000.0,
                ttft_ms=ttft_ms,
                ratelimit=snapshot,
            )
        )

    async def aclose(self) -> None:
        await self._client.close()
        await self._http.aclose()
