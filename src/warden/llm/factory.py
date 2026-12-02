"""Wires the production LLM stack: ResilientLLMClient(ProviderRouterClient) + LimiterRegistry + TokenEstimator."""

from __future__ import annotations

from typing import Any

from warden.core.clock import SystemClock
from warden.core.config import Settings
from warden.core.protocols import Clock, LLMMetricsSink
from warden.llm.provider_client import ProviderRouterClient
from warden.llm.ratelimit import DailyCounter, LimiterRegistry, MemoryDailyCounter, RedisDailyCounter
from warden.llm.resilient import ResilientLLMClient
from warden.llm.tokens import TokenEstimator


def build_llm_stack(
    settings: Settings,
    clock: Clock | None = None,
    metrics: LLMMetricsSink | None = None,
    *,
    redis: Any | None = None,
) -> ResilientLLMClient:
    """The `LLMClient` the container uses for generation.

    `redis` (a redis.asyncio client) → daily RPD/TPD counters shared across processes (keys `wd:quota:*`);
    otherwise in-memory. The limiter registry and estimator stay reachable as `client.limiter` /
    `client.estimator` (health views, tests).
    """
    clock = clock or SystemClock()
    daily: DailyCounter = RedisDailyCounter(redis) if redis is not None else MemoryDailyCounter(clock)
    registry = LimiterRegistry(settings, clock, daily)
    estimator = TokenEstimator(settings)
    inner = ProviderRouterClient(settings, clock)
    return ResilientLLMClient(inner, registry, estimator, settings, clock, metrics)
