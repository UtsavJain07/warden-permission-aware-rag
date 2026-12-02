"""Dispatches each request to the client for its model's provider (no retries / limits here)."""

from __future__ import annotations

from collections.abc import AsyncIterator

from warden.core.clock import SystemClock
from warden.core.config import Settings
from warden.core.errors import ProviderBadRequest
from warden.core.models import LLMRequest, LLMResponse, StreamChunk
from warden.core.protocols import Clock, LLMClient
from warden.llm.openai_compat import OpenAICompatClient


class ProviderRouterClient:
    """One lazily-created `OpenAICompatClient` per provider (every Warden provider is `openai_compat`)."""

    def __init__(self, settings: Settings, clock: Clock | None = None):
        self.settings = settings
        self.clock: Clock = clock or SystemClock()
        self._clients: dict[str, LLMClient] = {}

    def client_for(self, model: str) -> LLMClient:
        cfg = self.settings.models.get(model)
        if cfg is None:
            raise ProviderBadRequest(f"unknown model alias {model!r}", model=model)
        prov = self.settings.providers.get(cfg.provider)
        if prov is None:
            raise ProviderBadRequest(
                f"model {model!r} references unknown provider {cfg.provider!r}", model=model
            )
        client = self._clients.get(prov.name)
        if client is None:
            if prov.kind != "openai_compat":
                raise ProviderBadRequest(f"provider kind {prov.kind!r} is not supported", model=model)
            client = OpenAICompatClient(self.settings, prov.name, self.clock)
            self._clients[prov.name] = client
        return client

    async def complete(self, req: LLMRequest) -> LLMResponse:
        return await self.client_for(req.model).complete(req)

    async def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        async for chunk in self.client_for(req.model).stream(req):
            yield chunk

    async def aclose(self) -> None:
        clients, self._clients = list(self._clients.values()), {}
        for c in clients:
            await c.aclose()
