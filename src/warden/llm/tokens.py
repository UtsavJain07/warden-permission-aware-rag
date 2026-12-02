"""Token estimation (tiktoken o200k_base) used for limiter reservations before a request is sent.

Ported from TokenWise; Warden has no router tiers / p90 output reservation, so the output reservation is always
`max_tokens` (Groq's admission check uses prompt + max_tokens; unused tokens are refunded on commit).
"""

from __future__ import annotations

import json
import math
from functools import lru_cache

import tiktoken

import warden  # noqa: F401  (sets TIKTOKEN_CACHE_DIR before tiktoken loads)
from warden.core.config import ModelCfg, Settings
from warden.core.models import LLMRequest


@lru_cache(maxsize=4)
def _encoding(name: str) -> tiktoken.Encoding:
    return tiktoken.get_encoding(name)


def count_tokens(text: str, encoding: str = "o200k_base") -> int:
    if not text:
        return 0
    return len(_encoding(encoding).encode(text, disallowed_special=()))


def effective_message_count(req: LLMRequest, cfg: ModelCfg) -> int:
    """Messages the provider actually sees (system is merged into the user turn when unsupported)."""
    if cfg.supports_system_role:
        return len(req.messages)
    return max(1, sum(1 for m in req.messages if m.role != "system"))


def uses_json_schema(req: LLMRequest, cfg: ModelCfg) -> bool:
    return req.response_format == "json" and cfg.json_mode == "json_schema" and bool(req.json_schema)


class TokenEstimator:
    """prompt ≈ (Σ content tokens + prompt_overhead + per_message_overhead·(n−1) [+ schema]) × ratio × safety."""

    def __init__(self, settings: Settings, encoding: str = "o200k_base"):
        self.settings = settings
        self.encoding = encoding
        _encoding(encoding)  # load eagerly so the first request does not pay for it

    def count(self, text: str) -> int:
        return count_tokens(text, self.encoding)

    def _cfg(self, model: str) -> ModelCfg | None:
        return self.settings.models.get(model)

    def estimate_prompt_raw(self, req: LLMRequest) -> int:
        """Best guess of provider-reported prompt_tokens (no safety factor) — used for the estimate-error metric."""
        content = sum(self.count(m.content) for m in req.messages)
        cfg = self._cfg(req.model)
        if cfg is None:
            return content
        n = effective_message_count(req, cfg)
        raw = content + cfg.prompt_overhead_tokens + cfg.per_message_overhead_tokens * max(0, n - 1)
        if uses_json_schema(req, cfg):
            raw += self.count(json.dumps(req.json_schema, separators=(",", ":")))
        return int(math.ceil(raw * cfg.token_estimate_ratio))

    def estimate_prompt(self, req: LLMRequest) -> int:
        """Conservative prompt estimate (× limiter.safety_factor) used for reservations."""
        return int(math.ceil(self.estimate_prompt_raw(req) * self.settings.limiter.safety_factor))

    def reserve_output(self, req: LLMRequest) -> int:
        return max(0, req.max_tokens)

    def estimate_request(self, req: LLMRequest) -> int:
        """Tokens to reserve against TPM: prompt estimate + output reservation."""
        return self.estimate_prompt(req) + self.reserve_output(req)
