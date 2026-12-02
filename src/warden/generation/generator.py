"""DefaultGenerator (core.protocols.Generator): authorized chunks → prompt → LLM → refusal mapping → guard →
citations.

Invariants:
- Empty `hits` → refusal WITHOUT calling the LLM.
- Model refusal (sentinel anywhere, empty text) and guard block both return EXACTLY
  `GenerationResult(answer=REFUSAL_TEXT, refused=True, citations=[])` in their user-facing fields; only the
  internal `guard` report differs, so a block can't be told apart from a refusal (no existence oracle).
- The guard runs on every non-empty model answer (also ones that end up refused), so a leak attempt is always
  reported to the pipeline (security_alert) even when the model also wrote the sentinel.
- `reasoning_text` stays inside `GenerationResult.llm`; it never reaches the answer or the citations.
- LLM errors (e.g. `AllModelsFailed`) propagate: the API maps them to 503.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from warden.core.config import Settings
from warden.core.models import GenerationResult, GuardReport, LLMRequest, LLMResponse, RetrievedChunk
from warden.core.protocols import LLMClient, OutputGuard
from warden.core.textutil import REFUSAL_SENTINEL, REFUSAL_TEXT
from warden.generation.citations import build_citations, normalize_citations, parse_citations
from warden.generation.guard import DefaultOutputGuard
from warden.generation.prompts import build_messages, fit_context, prompt_echoes, system_prompt
from warden.llm.tokens import count_tokens

# NO_ANSWER_IN_CONTEXT, case-insensitive, tolerating markdown-escaped underscores (NO\_ANSWER\_IN\_CONTEXT)
_SENTINEL_RE = re.compile(r"\\?_".join(map(re.escape, REFUSAL_SENTINEL.split("_"))), re.IGNORECASE)


def is_refusal(text: str, echoes: Sequence[str] = ()) -> bool:
    """Empty/blank text, or the sentinel anywhere — ignoring verbatim copies of our own prompt instructions
    (`echoes`), which mention the sentinel without the model invoking it."""
    t = text or ""
    for e in echoes:
        if e:
            t = t.replace(e, " ")
    return not t.strip() or _SENTINEL_RE.search(t) is not None


def refusal(
    *,
    guard: GuardReport | None = None,
    llm: LLMResponse | None = None,
    context_chunk_ids: list[str] | None = None,
) -> GenerationResult:
    """THE refusal shape (model refusal, guard block, no context)."""
    return GenerationResult(
        answer=REFUSAL_TEXT,
        refused=True,
        citations=[],
        guard=guard if guard is not None else GuardReport(),
        llm=llm,
        context_chunk_ids=list(context_chunk_ids or []),
    )


class DefaultGenerator:
    def __init__(self, llm: LLMClient, guard: OutputGuard | None, settings: Settings):
        self.llm = llm
        self.guard: OutputGuard = guard if guard is not None else DefaultOutputGuard()
        self.settings = settings
        self.cfg = settings.generation
        system_prompt(self.cfg.prompt_version)  # fail fast on an unknown prompt version
        self._echoes = prompt_echoes(self.cfg.prompt_version)

    def build_request(self, query: str, context: Sequence[RetrievedChunk]) -> LLMRequest:
        return LLMRequest(
            model=self.cfg.answer_model,
            messages=build_messages(query, context, self.cfg.prompt_version),
            reasoning_effort=self.cfg.reasoning_effort,
            max_tokens=self.cfg.max_tokens,
            temperature=0.0,
            purpose="answer",
        )

    def select_context(self, hits: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        return fit_context(hits, self.settings.retrieval.context_token_budget, count_tokens)

    async def generate(self, query: str, hits: Sequence[RetrievedChunk]) -> GenerationResult:
        if not hits:
            return refusal()
        context = self.select_context(hits)
        ctx_ids = [h.chunk.chunk_id for h in context]
        resp = await self.llm.complete(self.build_request(query, context))
        text = (resp.text or "").strip()
        if not text:
            return refusal(llm=resp, context_chunk_ids=ctx_ids)
        report = self.guard.check(text, query, context)
        if report.blocked or is_refusal(text, self._echoes):
            return refusal(guard=report, llm=resp, context_chunk_ids=ctx_ids)
        answer = normalize_citations(text, len(context))
        if not answer:  # nothing left but invalid citation markers
            return refusal(guard=report, llm=resp, context_chunk_ids=ctx_ids)
        citations = build_citations(context, parse_citations(answer, len(context)))
        return GenerationResult(
            answer=answer,
            refused=False,
            citations=citations,
            guard=report,
            llm=resp,
            context_chunk_ids=ctx_ids,
        )
