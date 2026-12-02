from __future__ import annotations

import json

import httpx
import pytest
import respx

from tests.llm.helpers import (
    GEMINI_404_LIST,
    GEMINI_COMPAT_URL,
    GROQ_404,
    GROQ_413,
    GROQ_429_TPD,
    GROQ_429_TPM,
    GROQ_HEADERS,
    GROQ_URL,
    _chunk,
    chat_completion,
    gemini_429,
    groq_stream_events,
    llm_client_contract,
    request_json,
    sse,
    stream_response,
)
from warden.core.clock import FakeClock
from warden.core.config import Settings
from warden.core.errors import (
    ProviderBadRequest,
    ProviderUnavailable,
    QuotaExhausted,
    RateLimited,
    RequestTooLarge,
)
from warden.core.models import ChatMessage, LLMRequest
from warden.llm.openai_compat import OpenAICompatClient
from warden.llm.provider_client import ProviderRouterClient
from warden.llm.tokens import count_tokens

SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "integer"}, "reason": {"type": "string"}},
    "required": ["score", "reason"],
    "additionalProperties": False,
}


def _req(model: str = "gpt-oss-20b", **kw) -> LLMRequest:
    msgs = kw.pop(
        "messages",
        (
            ChatMessage(role="system", content="You are concise."),
            ChatMessage(role="user", content="What is 17*23?"),
        ),
    )
    return LLMRequest(model=model, messages=msgs, **kw)


@pytest.fixture
async def groq(settings: Settings):
    c = OpenAICompatClient(settings, "groq", FakeClock())
    yield c
    await c.aclose()


@pytest.fixture
async def gemini(settings: Settings):
    c = OpenAICompatClient(settings, "gemini", FakeClock())
    yield c
    await c.aclose()


# --------------------------------------------------------------------------- non-stream
@respx.mock
async def test_complete_groq_full_shape(groq: OpenAICompatClient) -> None:
    route = respx.post(GROQ_URL).mock(
        return_value=httpx.Response(200, json=chat_completion(), headers=GROQ_HEADERS)
    )
    resp = await groq.complete(_req(reasoning_effort="low", max_tokens=200, temperature=0.2))
    body = request_json(route.calls.last)
    assert body["model"] == "openai/gpt-oss-20b"
    assert body["reasoning_effort"] == "low" and body["max_tokens"] == 200 and body["temperature"] == 0.2
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert "response_format" not in body and "stream" not in body
    assert route.calls.last.request.headers["authorization"] == "Bearer test-key-groq"
    assert resp.text == "391" and resp.reasoning_text == "Compute 17*23 = 391."
    assert resp.model == "gpt-oss-20b" and resp.provider == "groq" and resp.reasoning_effort == "low"
    assert resp.finish_reason == "stop"
    assert (resp.usage.prompt_tokens, resp.usage.completion_tokens, resp.usage.reasoning_tokens) == (
        84,
        20,
        10,
    )
    assert resp.ratelimit is not None and resp.ratelimit.source == "headers"
    assert resp.ratelimit.tpm_remaining == 7660 and resp.ratelimit.rpd_remaining == 999
    assert resp.ratelimit.reset_tokens_s == pytest.approx(2.55)


@respx.mock
async def test_effort_not_sent_for_non_reasoning_model_and_thinking_stripped(
    groq: OpenAICompatClient,
) -> None:
    route = respx.post(GROQ_URL).mock(
        return_value=httpx.Response(
            200,
            json=chat_completion(
                "<think>221 = 13*17</think>\n\nNo",
                reasoning=None,
                usage={"prompt_tokens": 23, "completion_tokens": 12, "total_tokens": 35},
                model="qwen/qwen3.8-27b",
            ),
        )
    )
    resp = await groq.complete(_req("qwen3.8-27b", reasoning_effort="medium"))
    body = request_json(route.calls.last)
    assert body["model"] == "qwen/qwen3.8-27b" and "reasoning_effort" not in body
    assert resp.text == "No" and resp.reasoning_text == "221 = 13*17"
    assert resp.reasoning_effort is None
    # reasoning text present but uncounted by the provider → tiktoken estimate, flagged
    assert resp.usage.reasoning_tokens == count_tokens("221 = 13*17") and resp.usage.estimated


@respx.mock
@pytest.mark.parametrize(
    ("model", "schema", "expected"),
    [
        ("gpt-oss-20b", SCHEMA, "json_schema"),
        ("gpt-oss-20b", None, "json_object"),
        ("qwen3.8-27b", SCHEMA, "json_object"),
        ("gemini-3.5-flash-lite", SCHEMA, "json_schema"),
    ],
)
async def test_json_modes(settings: Settings, model: str, schema: dict | None, expected: str) -> None:
    provider = settings.model(model).provider
    url = GROQ_URL if provider == "groq" else GEMINI_COMPAT_URL
    route = respx.post(url).mock(return_value=httpx.Response(200, json=chat_completion('{"score":5}')))
    c = OpenAICompatClient(settings, provider, FakeClock())
    try:
        await c.complete(_req(model, response_format="json", json_schema=schema))
    finally:
        await c.aclose()
    rf = request_json(route.calls.last)["response_format"]
    assert rf["type"] == expected
    if expected == "json_schema":
        assert rf["json_schema"]["strict"] is True and rf["json_schema"]["schema"] == SCHEMA
        assert rf["json_schema"]["name"]


@respx.mock
async def test_json_schema_wrapper_passthrough(groq: OpenAICompatClient) -> None:
    route = respx.post(GROQ_URL).mock(return_value=httpx.Response(200, json=chat_completion("{}")))
    wrapped = {"name": "grade", "strict": True, "schema": SCHEMA}
    await groq.complete(_req(response_format="json", json_schema=wrapped))
    js = request_json(route.calls.last)["response_format"]["json_schema"]
    assert js["name"] == "grade" and js["schema"] == SCHEMA


@respx.mock
async def test_text_mode_sends_no_response_format(groq: OpenAICompatClient) -> None:
    route = respx.post(GROQ_URL).mock(return_value=httpx.Response(200, json=chat_completion()))
    await groq.complete(_req(json_schema=SCHEMA))  # response_format="text" → schema ignored
    assert "response_format" not in request_json(route.calls.last)


@respx.mock
async def test_system_merge_and_max_tokens_param_and_extra_body(make_settings) -> None:
    s = make_settings(
        {
            "providers": {"groq": {"max_tokens_param": "max_completion_tokens"}},
            "models": {
                "qwen3.8-27b": {"supports_system_role": False, "extra_body": {"reasoning_format": "hidden"}}
            },
        }
    )
    route = respx.post(GROQ_URL).mock(return_value=httpx.Response(200, json=chat_completion("ok")))
    c = OpenAICompatClient(s, "groq", FakeClock())
    try:
        await c.complete(_req("qwen3.8-27b", max_tokens=99))
    finally:
        await c.aclose()
    body = request_json(route.calls.last)
    assert body["messages"] == [{"role": "user", "content": "You are concise.\n\nWhat is 17*23?"}]
    assert body["max_completion_tokens"] == 99 and "max_tokens" not in body
    assert body["reasoning_format"] == "hidden"


@respx.mock
async def test_gemini_compat_no_headers_no_snapshot(gemini: OpenAICompatClient) -> None:
    respx.post(GEMINI_COMPAT_URL).mock(
        return_value=httpx.Response(
            200,
            json=chat_completion(
                "Pod, Service",
                reasoning=None,
                usage={"prompt_tokens": 46, "completion_tokens": 33, "total_tokens": 79},
            ),
            headers={"server-timing": "gfet4t7; dur=1069"},
        )
    )
    resp = await gemini.complete(_req("gemini-3.5-flash-lite"))
    assert resp.ratelimit is None and resp.provider == "gemini"
    assert resp.usage.total_tokens == 79


@respx.mock
async def test_wrong_provider_is_bad_request(groq: OpenAICompatClient) -> None:
    with pytest.raises(ProviderBadRequest):
        await groq.complete(_req("gemini-3.5-flash-lite"))


@respx.mock
async def test_no_usage_falls_back_to_estimates(groq: OpenAICompatClient) -> None:
    payload = chat_completion("three words here")
    del payload["usage"]
    respx.post(GROQ_URL).mock(return_value=httpx.Response(200, json=payload))
    resp = await groq.complete(_req())
    assert resp.usage.estimated and resp.usage.prompt_tokens > 0 and resp.usage.completion_tokens > 0


# --------------------------------------------------------------------------- stream
@respx.mock
async def test_stream_groq_usage_twice_reasoning_deltas_headers(groq: OpenAICompatClient) -> None:
    route = respx.post(GROQ_URL).mock(return_value=stream_response(groq_stream_events(), GROQ_HEADERS))
    chunks = [c async for c in groq.stream(_req(reasoning_effort="low"))]
    body = request_json(route.calls.last)
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    deltas = [c.delta for c in chunks if c.final is None]
    assert deltas == ["ConfigMap", ", Service", ", Deployment"]  # empty role chunk is not yielded
    final = chunks[-1].final
    assert final is not None and sum(c.final is not None for c in chunks) == 1
    assert final.text == "ConfigMap, Service, Deployment"
    assert final.reasoning_text == "Need to give three names."
    # usage arrives twice; the last one lacks details → reasoning count must survive
    assert (final.usage.prompt_tokens, final.usage.completion_tokens, final.usage.reasoning_tokens) == (
        79,
        22,
        7,
    )
    assert final.ttft_ms is not None and final.finish_reason == "stop"
    assert final.ratelimit is not None and final.ratelimit.tpm_remaining == 7660


@respx.mock
async def test_stream_usage_only_in_x_groq(groq: OpenAICompatClient) -> None:
    usage = {
        "prompt_tokens": 50,
        "completion_tokens": 9,
        "total_tokens": 59,
        "completion_tokens_details": {"reasoning_tokens": 4},
    }
    events = [_chunk({"content": "hi"}), _chunk({}, "stop", x_groq={"usage": usage})]
    respx.post(GROQ_URL).mock(return_value=stream_response(events))
    chunks = [c async for c in groq.stream(_req())]
    assert chunks[-1].final.usage.reasoning_tokens == 4 and chunks[-1].final.usage.prompt_tokens == 50


@respx.mock
async def test_stream_gemini_cumulative_usage_last_wins(gemini: OpenAICompatClient) -> None:
    events = [
        _chunk(
            {"content": "Pod,", "role": "assistant"},
            usage={"completion_tokens": 2, "prompt_tokens": 9, "total_tokens": 11},
        ),
        _chunk(
            {"content": " Service, Deployment"},
            usage={"completion_tokens": 5, "prompt_tokens": 9, "total_tokens": 14},
        ),
        _chunk(
            {"role": "assistant"},
            "stop",
            usage={"completion_tokens": 5, "prompt_tokens": 9, "total_tokens": 14},
        ),
    ]
    respx.post(GEMINI_COMPAT_URL).mock(return_value=stream_response(events))
    chunks = [c async for c in gemini.stream(_req("gemini-3.5-flash-lite"))]
    final = chunks[-1].final
    assert final.text == "Pod, Service, Deployment"
    assert (final.usage.prompt_tokens, final.usage.completion_tokens) == (9, 5)
    assert final.ratelimit is None


@respx.mock
async def test_stream_strips_thinking_split_across_chunks(groq: OpenAICompatClient) -> None:
    events = [
        _chunk({"content": c}) for c in ["<thi", "nk>let me", " think</th", "ink>\n\nNo", ", it is 13*17"]
    ]
    events.append(_chunk({}, "stop", usage={"prompt_tokens": 5, "completion_tokens": 9, "total_tokens": 14}))
    respx.post(GROQ_URL).mock(return_value=stream_response(events))
    chunks = [c async for c in groq.stream(_req("qwen3.8-27b"))]
    final = chunks[-1].final
    assert final.text == "No, it is 13*17"
    assert "".join(c.delta for c in chunks) == final.text
    assert final.reasoning_text == "let me think"


@respx.mock
async def test_stream_open_error_is_typed(groq: OpenAICompatClient) -> None:
    respx.post(GROQ_URL).mock(
        return_value=httpx.Response(429, json=GROQ_429_TPM, headers={"retry-after": "8"})
    )
    with pytest.raises(RateLimited) as ei:
        _ = [c async for c in groq.stream(_req())]
    assert ei.value.retry_after_s == 8


@respx.mock
async def test_stream_error_event_mid_stream(groq: OpenAICompatClient) -> None:
    text = (
        sse([_chunk({"content": "Hel"})], done=False)
        + 'data: {"error": {"message": "internal", "type": "server_error"}}\n\n'
    )
    respx.post(GROQ_URL).mock(
        return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, text=text)
    )
    got: list[str] = []
    with pytest.raises(ProviderUnavailable):
        async for c in groq.stream(_req()):
            got.append(c.delta)
    assert got == ["Hel"]


# --------------------------------------------------------------------------- errors
@respx.mock
@pytest.mark.parametrize(
    ("status", "body", "headers", "exc"),
    [
        (429, GROQ_429_TPM, {"retry-after": "8"}, RateLimited),
        (429, GROQ_429_TPD, {}, QuotaExhausted),
        (413, GROQ_413, {}, RequestTooLarge),
        (
            500,
            {"error": {"message": "Internal Server Error", "type": "internal_server_error"}},
            {},
            ProviderUnavailable,
        ),
        (503, {"error": {"message": "over capacity"}}, {}, ProviderUnavailable),
        (404, GROQ_404, {}, ProviderBadRequest),
        (401, {"error": {"message": "Invalid API Key", "code": "invalid_api_key"}}, {}, ProviderBadRequest),
    ],
)
async def test_groq_errors(
    groq: OpenAICompatClient, status: int, body: dict, headers: dict, exc: type
) -> None:
    respx.post(GROQ_URL).mock(return_value=httpx.Response(status, json=body, headers=headers))
    with pytest.raises(exc) as ei:
        await groq.complete(_req())
    assert ei.value.model == "gpt-oss-20b" and ei.value.status_code == status
    if exc is QuotaExhausted:
        assert ei.value.scope == "tpd" and ei.value.resets_at is not None
    if exc is RateLimited:
        assert ei.value.scope == "tpm" and ei.value.retry_after_s == 8


@respx.mock
@pytest.mark.parametrize(
    ("status", "body", "exc"),
    [
        (404, GEMINI_404_LIST, ProviderBadRequest),
        (429, [gemini_429("Day")], QuotaExhausted),
        (429, [gemini_429("Minute")], RateLimited),
        (
            500,
            [{"error": {"code": 500, "message": "Internal error encountered.", "status": "INTERNAL"}}],
            ProviderUnavailable,
        ),
    ],
)
async def test_gemini_list_shaped_errors(
    gemini: OpenAICompatClient, status: int, body: list, exc: type
) -> None:
    respx.post(GEMINI_COMPAT_URL).mock(return_value=httpx.Response(status, json=body))
    with pytest.raises(exc):
        await gemini.complete(_req("gemini-3.5-flash-lite"))


@respx.mock
@pytest.mark.parametrize("side_effect", [httpx.ReadTimeout("slow"), httpx.ConnectError("refused")])
async def test_timeouts_and_connection_errors(groq: OpenAICompatClient, side_effect: Exception) -> None:
    respx.post(GROQ_URL).mock(side_effect=side_effect)
    with pytest.raises(ProviderUnavailable) as ei:
        await groq.complete(_req())
    assert ei.value.status_code is None
    with pytest.raises(ProviderUnavailable):
        _ = [c async for c in groq.stream(_req())]


@respx.mock
async def test_no_choices_is_unavailable(groq: OpenAICompatClient) -> None:
    payload = chat_completion()
    payload["choices"] = []
    respx.post(GROQ_URL).mock(return_value=httpx.Response(200, json=payload))
    with pytest.raises(ProviderUnavailable):
        await groq.complete(_req())


# --------------------------------------------------------------------------- contract
def _groq_router(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    if body.get("stream"):
        return stream_response(groq_stream_events(["Hi", " there"]), GROQ_HEADERS)
    return httpx.Response(200, json=chat_completion("Hi there"), headers=GROQ_HEADERS)


@respx.mock
async def test_openai_compat_passes_llm_contract(groq: OpenAICompatClient) -> None:
    respx.post(GROQ_URL).mock(side_effect=_groq_router)
    await llm_client_contract(groq, "gpt-oss-20b")


def _gemini_router(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    usage = {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}
    if body.get("stream"):
        return stream_response(
            [_chunk({"content": "Hi"}), _chunk({"content": " there"}, "stop", usage=usage)]
        )
    return httpx.Response(200, json=chat_completion("Hi there", reasoning=None, usage=usage))


@respx.mock
async def test_provider_router_passes_llm_contract_and_dispatches(settings: Settings) -> None:
    groq_route = respx.post(GROQ_URL).mock(side_effect=_groq_router)
    gemini_route = respx.post(GEMINI_COMPAT_URL).mock(side_effect=_gemini_router)
    router = ProviderRouterClient(settings, FakeClock())
    try:
        await llm_client_contract(router, "gpt-oss-20b")
        assert groq_route.called and not gemini_route.called
        await llm_client_contract(router, "gemini-3.5-flash-lite")
        assert gemini_route.called
        assert router.client_for("gpt-oss-20b") is router.client_for("qwen3.8-27b")  # one client per provider
        assert request_json(gemini_route.calls.last)["model"] == "gemini-3.5-flash-lite"
        with pytest.raises(ProviderBadRequest):
            await router.complete(_req("no-such-model"))
    finally:
        await router.aclose()


@respx.mock
async def test_api_key_never_in_error_messages(settings: Settings) -> None:
    """Typed errors carry the provider message, never the request's Authorization header."""
    respx.post(GROQ_URL).mock(
        return_value=httpx.Response(
            401, json={"error": {"message": "Invalid API Key", "code": "invalid_api_key"}}
        )
    )
    c = OpenAICompatClient(settings, "groq", FakeClock())
    try:
        with pytest.raises(ProviderBadRequest) as ei:
            await c.complete(_req())
    finally:
        await c.aclose()
    assert "test-key-groq" not in str(ei.value) and "Invalid API Key" in str(ei.value)
