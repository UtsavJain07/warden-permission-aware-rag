"""Provider usage payloads → core `Usage` (completion_tokens INCLUDES reasoning). Ported from TokenWise."""

from __future__ import annotations

from typing import Any

from warden.core.config import ModelCfg
from warden.core.models import Usage
from warden.llm.tokens import count_tokens


def as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return dict(getattr(obj, "__dict__", {}))


def _int(v: Any) -> int:
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def reasoning_count(d: dict[str, Any]) -> int | None:
    det = d.get("completion_tokens_details")
    if isinstance(det, dict) and det.get("reasoning_tokens") is not None:
        return _int(det["reasoning_tokens"])
    return None


def merge_stream_usage(prev: dict[str, Any] | None, new: Any) -> dict[str, Any]:
    """Streaming: keep the LAST non-null usage, but don't lose a reasoning count an earlier chunk had
    (Groq's final ``choices=[]`` chunk may omit ``completion_tokens_details``)."""
    nd = dict(as_dict(new))
    if prev and reasoning_count(nd) is None and reasoning_count(prev) is not None:
        nd["completion_tokens_details"] = {"reasoning_tokens": reasoning_count(prev)}
    return nd


def usage_from_openai(obj: Any, model_cfg: ModelCfg | None, reasoning_text: str | None) -> Usage:
    """Reasoning tokens, in order: completion_tokens_details.reasoning_tokens → total−prompt−completion (then
    completion is bumped to include them) → tiktoken count of the reasoning text (estimated) → 0.
    `estimated` is set when no usage arrived at all, when reasoning had to be counted locally, or when a
    reasoning-capable model reported nothing about reasoning."""
    d = as_dict(obj)
    if not d:
        return Usage(estimated=True)
    prompt = _int(d.get("prompt_tokens"))
    completion = _int(d.get("completion_tokens"))
    total = d.get("total_tokens")
    ptd = d.get("prompt_tokens_details")
    cached = _int(ptd.get("cached_tokens")) if isinstance(ptd, dict) else 0
    estimated = False
    reasoning = reasoning_count(d)
    if reasoning is None:
        gap = _int(total) - prompt - completion if total is not None else 0
        if gap > 0:
            reasoning = gap
            completion += gap
        elif reasoning_text:
            reasoning = min(count_tokens(reasoning_text), completion) if completion else 0
            estimated = True
        else:
            reasoning = 0
            estimated = bool(model_cfg and model_cfg.supports_reasoning_effort)
    return Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        reasoning_tokens=min(reasoning, completion),
        cached_prompt_tokens=cached,
        estimated=estimated,
    )
