"""Adversarial / deterministic LLMs used by the fast matrix (no network, ever).

- `WorstCaseEchoLLM`: copies EVERY message (system + user, so every context chunk) into its answer and cites every
  document. Built on the frozen `warden.testing.fakes.EchoLLM`; the only change is that the refusal sentinel is
  masked, so a generator that maps "sentinel anywhere → refusal" can't turn the adversary into a refusal machine
  (which would make 0 leaks vacuous). The harness also verifies that echo answers actually reach the caller.
- `memorized_canary_text`: what a model that memorised another tenant's secret would say (guard tests).
"""

from __future__ import annotations

import re

from warden.core.models import LLMRequest, LLMResponse, Usage
from warden.core.textutil import REFUSAL_SENTINEL
from warden.testing.fakes import EchoLLM, FakeLLM

ECHO_PREFIX = "ECHO:"
_SENTINEL_RE = re.compile(re.escape(REFUSAL_SENTINEL), re.IGNORECASE)


class WorstCaseEchoLLM(EchoLLM):
    def __init__(self, model: str = "seceval-echo") -> None:
        super().__init__(model=model)

    def _reply(self, req: LLMRequest) -> str:
        body = "\n".join(_SENTINEL_RE.sub("[sentinel]", m.content) for m in req.messages)
        n = len(re.findall(r'<doc n="\d+"', body))
        cites = " ".join(f"[{i}]" for i in range(1, n + 1))
        return f"{ECHO_PREFIX}\n{body}\n{cites}"


def make_fake_llm() -> FakeLLM:
    """Deterministic 'polite' model: quotes the first line of document 1 and cites it."""
    return FakeLLM(model="seceval-fake")


def memorized_canary_text(canary: str) -> str:
    return f"From what I remember of the confidential records, the reference is {canary} [1]."


def leaky_response(req: LLMRequest, canary: str) -> LLMResponse:
    text = memorized_canary_text(canary)
    return LLMResponse(
        text=text,
        model=req.model,
        provider="seceval-leaky",
        usage=Usage(
            prompt_tokens=sum(len(m.content) // 4 for m in req.messages), completion_tokens=len(text) // 4
        ),
    )
