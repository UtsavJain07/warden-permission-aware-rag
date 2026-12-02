"""Hard budget for LIVE provider calls (≤ 10 per session, Groq gpt-oss-20b only).

Every real HTTP request is counted by an httpx request hook on the provider client (so retries count too); once
the budget is spent the hook raises before anything is sent, and `require()` skips tests that could exceed it.
Live settings disable failover (no qwen / Gemini calls) and allow at most 2 attempts per request.
"""

from __future__ import annotations

import httpx
import pytest

from tests.conftest import ROOT
from warden.core.config import FailoverCfg, Settings, load_settings
from warden.core.protocols import LLMClient
from warden.llm.openai_compat import OpenAICompatClient
from warden.llm.resilient import ResilientLLMClient

MAX_LIVE_CALLS = 10
LIVE_MODEL = "gpt-oss-20b"
_state = {"used": 0}


def used() -> int:
    return _state["used"]


def require(n: int) -> None:
    if _state["used"] + n > MAX_LIVE_CALLS:
        pytest.skip(f"live budget: {_state['used']}/{MAX_LIVE_CALLS} used, this test may need {n}")


async def _count(request: httpx.Request) -> None:
    if _state["used"] >= MAX_LIVE_CALLS:
        raise RuntimeError("live LLM call budget exhausted")
    _state["used"] += 1


def instrument(client: LLMClient) -> None:
    """Attach the counting hook to the provider HTTP client(s) behind `client`."""
    if isinstance(client, ResilientLLMClient):
        client = client.inner.client_for(LIVE_MODEL)  # type: ignore[attr-defined]
    assert isinstance(client, OpenAICompatClient)
    hooks = client._http.event_hooks["request"]
    if _count not in hooks:
        hooks.append(_count)


def live_settings() -> Settings:
    """Test profile with the REAL keys from .env, no failover, max 2 attempts. Skips without a Groq key."""
    s = load_settings("test", config_dir=ROOT / "config", overrides={"retry": {"max_attempts": 2}})
    if s.groq_api_key is None or not s.groq_api_key.get_secret_value():
        pytest.skip("GROQ_API_KEY not configured")
    return s.model_copy(update={"failover": FailoverCfg(chains={})})
