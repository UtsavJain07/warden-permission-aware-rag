"""LLM layer (ported from TokenWise): provider clients, rate limiting, retries, failover, token estimation.

Use `build_llm_stack(settings, clock=None, metrics=None)` → an `LLMClient` (`ResilientLLMClient`).
"""

from warden.llm.factory import build_llm_stack
from warden.llm.openai_compat import OpenAICompatClient
from warden.llm.provider_client import ProviderRouterClient
from warden.llm.ratelimit import (
    DailyCounter,
    LimiterRegistry,
    MemoryDailyCounter,
    ModelLimiter,
    RedisDailyCounter,
    Reservation,
    TokenBucket,
)
from warden.llm.resilient import ResilientLLMClient
from warden.llm.tokens import TokenEstimator, count_tokens

__all__ = [
    "DailyCounter",
    "LimiterRegistry",
    "MemoryDailyCounter",
    "ModelLimiter",
    "OpenAICompatClient",
    "ProviderRouterClient",
    "RedisDailyCounter",
    "Reservation",
    "ResilientLLMClient",
    "TokenBucket",
    "TokenEstimator",
    "build_llm_stack",
    "count_tokens",
]
