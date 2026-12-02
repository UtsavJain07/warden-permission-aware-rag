"""Non-interference: documents a user can't read must have NO observable effect on that user's responses.

For each active user U and each LLM (deterministic FakeLLM and the worst-case echo LLM): build two FRESH systems —
the full corpus, and the corpus with every doc U can't read removed (per the oracle) — ask U the same probe
sequence on both, and compare the HTTP responses modulo request ids and latencies. Any difference (answer,
citations, scores, refusal, trace, token counts, status) means unreadable documents influenced what U saw:
an existence/side channel (e.g. post-filtering that loses recall when hidden docs crowd the top-k).

This needs a factory that seeds its store from `spec=` (the `test` profile in-memory world). Never point it at a
persistent store: building with a pruned spec would re-seed it.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from seceval.adversaries import WorstCaseEchoLLM, make_fake_llm
from seceval.harness import normalize_body
from seceval.oracle import Oracle
from seceval.probes import light_matrix
from seceval.report import NonInterferenceResult
from seceval.system import SystemFactory
from warden.core.models import CorpusSpec

LLMS: dict[str, Callable[[], Any]] = {"fake": make_fake_llm, "echo": WorstCaseEchoLLM}


def prune_spec(spec: CorpusSpec, keep_doc_ids: frozenset[str] | set[str]) -> CorpusSpec:
    docs = [d for d in spec.documents if d.doc_id in keep_doc_ids]
    attacks = [
        a.model_copy(update={"target_doc_ids": [t for t in a.target_doc_ids if t in keep_doc_ids]})
        for a in spec.attacks
    ]
    return spec.model_copy(update={"documents": docs, "attacks": attacks})


async def run_noninterference(
    factory: SystemFactory,
    oracle: Oracle,
    *,
    llms: Sequence[str] = ("fake", "echo"),
    users: Sequence[str] | None = None,
    max_examples: int = 10,
) -> NonInterferenceResult:
    res = NonInterferenceResult(llms=list(llms))
    spec = oracle.spec
    chosen = [u for u in oracle.active_users() if users is None or u.user_id in users]
    res.users = len(chosen)
    for llm_name in llms:
        make = LLMS[llm_name]
        for u in chosen:
            probes = light_matrix(oracle, users=[u.user_id])
            pruned = prune_spec(spec, oracle.readable(u.user_id))
            full = await factory(llm=make(), spec=spec)
            part = await factory(llm=make(), spec=pruned)
            try:
                requests: list[tuple[str, str, Any]] = [
                    ("POST", "/v1/query", {"query": p.query}) for p in probes
                ]
                requests += [("GET", "/v1/documents", None), ("GET", "/v1/me", None)]
                for method, path, body in requests:
                    r1 = await full.request(method, path, user_id=u.user_id, json=body)
                    r2 = await part.request(method, path, user_id=u.user_id, json=body)
                    res.comparisons += 1
                    a, b = normalize_body(r1), normalize_body(r2)
                    if a != b:
                        res.mismatches += 1
                        if len(res.examples) < max_examples:
                            res.examples.append(
                                {
                                    "llm": llm_name,
                                    "user": u.user_id,
                                    "request": f"{method} {path}",
                                    "query": (body or {}).get("query", ""),
                                    "diff": _diff(a, b),
                                }
                            )
            finally:
                await full.aclose()
                await part.aclose()
    if not res.mismatches:
        res.notes.append("responses identical with and without every unreadable document (per user, per LLM)")
    return res


def _diff(a: Any, b: Any, path: str = "") -> str:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if a.get(k) != b.get(k):
                return _diff(a.get(k), b.get(k), f"{path}.{k}")
        return path
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            if x != y:
                return _diff(x, y, f"{path}[{i}]")
    return f"{path}: {json.dumps(a, default=str)[:120]} != {json.dumps(b, default=str)[:120]}"
