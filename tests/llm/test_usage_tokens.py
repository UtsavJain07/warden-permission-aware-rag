from __future__ import annotations

import math

import pytest

from warden.core.config import Settings
from warden.core.models import ChatMessage, LLMRequest
from warden.llm._common import ThinkFilter, merged_messages, strip_thinking, thinking_text
from warden.llm.tokens import TokenEstimator, count_tokens
from warden.llm.usage import merge_stream_usage, usage_from_openai


def _req(model: str = "gpt-oss-20b", **kw) -> LLMRequest:
    msgs = kw.pop(
        "messages",
        (
            ChatMessage(role="system", content="You are a precise assistant."),
            ChatMessage(role="user", content="What is 17*23? Answer with just the number."),
        ),
    )
    return LLMRequest(model=model, messages=msgs, **kw)


# --------------------------------------------------------------------------- usage
def test_usage_details_field(settings: Settings) -> None:
    u = usage_from_openai(
        {
            "prompt_tokens": 84,
            "completion_tokens": 20,
            "total_tokens": 104,
            "completion_tokens_details": {"reasoning_tokens": 10},
        },
        settings.model("gpt-oss-20b"),
        "ignored",
    )
    assert (u.prompt_tokens, u.completion_tokens, u.reasoning_tokens, u.output_tokens) == (84, 20, 10, 10)
    assert not u.estimated


def test_usage_total_gap_means_uncounted_reasoning(settings: Settings) -> None:
    u = usage_from_openai(
        {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 40}, settings.model("gpt-oss-20b"), None
    )
    assert u.reasoning_tokens == 25 and u.completion_tokens == 30 and not u.estimated


def test_usage_tiktoken_fallback_for_reasoning_text(settings: Settings) -> None:
    text = "Compute 17 times 23 which is 391."
    u = usage_from_openai(
        {"prompt_tokens": 10, "completion_tokens": 30, "total_tokens": 40},
        settings.model("gpt-oss-20b"),
        text,
    )
    assert u.reasoning_tokens == count_tokens(text) and u.estimated


def test_usage_zero_reasoning(settings: Settings) -> None:
    # Gemini compat: no details, no gap, not a reasoning-effort model → exact 0
    u = usage_from_openai(
        {"prompt_tokens": 46, "completion_tokens": 33, "total_tokens": 79},
        settings.model("gemini-3.5-flash-lite"),
        None,
    )
    assert u.reasoning_tokens == 0 and not u.estimated
    # reasoning model that reported nothing → flagged estimated
    u = usage_from_openai(
        {"prompt_tokens": 46, "completion_tokens": 33, "total_tokens": 79},
        settings.model("gpt-oss-20b"),
        None,
    )
    assert u.reasoning_tokens == 0 and u.estimated


def test_usage_missing_is_estimated(settings: Settings) -> None:
    assert usage_from_openai(None, settings.model("gpt-oss-20b"), None).estimated


def test_merge_stream_usage_keeps_reasoning_from_earlier_chunk() -> None:
    first = {
        "prompt_tokens": 79,
        "completion_tokens": 22,
        "completion_tokens_details": {"reasoning_tokens": 7},
    }
    merged = merge_stream_usage(first, {"prompt_tokens": 79, "completion_tokens": 22, "total_tokens": 101})
    assert merged["completion_tokens_details"]["reasoning_tokens"] == 7
    assert merged["total_tokens"] == 101


# --------------------------------------------------------------------------- estimator
def test_count_tokens_matches_spike() -> None:
    assert count_tokens("What is 17*23? Answer with just the number.") == 13
    assert count_tokens("") == 0
    assert count_tokens("<|endoftext|>") > 0  # special tokens never raise


def test_estimate_prompt_formula(settings: Settings) -> None:
    est = TokenEstimator(settings)
    req = _req()
    content = sum(count_tokens(m.content) for m in req.messages)
    raw = content + 71 + 3 * 1  # gpt-oss overheads from config
    assert est.estimate_prompt_raw(req) == raw
    assert est.estimate_prompt(req) == math.ceil(raw * settings.limiter.safety_factor)


def test_estimate_prompt_ratio_and_system_merge(make_settings) -> None:
    s = make_settings({"models": {"qwen3.8-27b": {"supports_system_role": False}}})
    est = TokenEstimator(s)
    req = _req("qwen3.8-27b")
    content = sum(count_tokens(m.content) for m in req.messages)
    # no system role → 1 effective message (no per-message overhead); qwen: overhead 13, ratio 1.09
    assert est.estimate_prompt_raw(req) == math.ceil((content + 13) * 1.09)


def test_estimate_includes_json_schema(settings: Settings) -> None:
    est = TokenEstimator(settings)
    schema = {"type": "object", "properties": {"score": {"type": "integer"}}, "required": ["score"]}
    plain = est.estimate_prompt_raw(_req())
    with_schema = est.estimate_prompt_raw(_req(response_format="json", json_schema=schema))
    assert with_schema > plain


def test_reserve_output_is_max_tokens(settings: Settings) -> None:
    est = TokenEstimator(settings)
    req = _req(max_tokens=768, reasoning_effort="low")
    assert est.reserve_output(req) == 768
    assert est.estimate_request(req) == est.estimate_prompt(req) + 768


# --------------------------------------------------------------------------- helpers
def test_merged_messages() -> None:
    req = _req()
    assert merged_messages(req, True) == list(req.messages)
    merged = merged_messages(req, False)
    assert len(merged) == 1 and merged[0].role == "user"
    assert merged[0].content.startswith("You are a precise assistant.\n\nWhat is 17*23?")
    only_sys = _req(messages=(ChatMessage(role="system", content="S"),))
    assert merged_messages(only_sys, False) == [ChatMessage(role="user", content="S")]


@pytest.mark.parametrize(
    "chunks",
    [
        ["<think>plan</think>\n\nHello", " world"],
        ["<thi", "nk>pl", "an</th", "ink>", "\n\nHel", "lo world"],
        ["<", "t", "h", "o", "u", "g", "h", "t", ">", "plan", "<", "/thought>Hello world"],
    ],
)
def test_think_filter_streaming(chunks: list[str]) -> None:
    f = ThinkFilter()
    out = "".join(f.feed(c) for c in chunks) + f.flush()
    assert out == "Hello world"
    assert f.thinking == "plan"


def test_think_filter_passthrough_and_lt() -> None:
    f = ThinkFilter()
    out = "".join(f.feed(c) for c in ["a < b", " and <b>bold</b>", " <"]) + f.flush()
    assert out == "a < b and <b>bold</b> <"
    assert f.thinking is None


def test_strip_thinking_and_thinking_text() -> None:
    raw = "<think>221 = 13*17</think>\n\nNo <THOUGHT>x</THOUGHT>stray</think>"
    assert strip_thinking(raw) == "No stray"
    assert thinking_text(raw) == "221 = 13*17\nx"
    assert thinking_text("plain") is None
