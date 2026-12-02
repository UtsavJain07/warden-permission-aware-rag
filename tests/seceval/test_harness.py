"""The HTTP matrix + layer matrices: clean on a correct system, and each channel detects a planted leak."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from seceval.adversaries import ECHO_PREFIX, WorstCaseEchoLLM
from seceval.harness import run_filter_matrix, run_http_matrix, run_retrieval_matrix, run_visibility_check
from seceval.oracle import Oracle
from seceval.perturb import patch_attr
from seceval.probes import Probe, full_matrix
from seceval.system import System
from tests.seceval.standin import StandinFactory
from warden.core.models import Citation, ContextDoc, DocumentView
from warden.core.textutil import REFUSAL_SENTINEL

SALARY = "WDN-ACME-E2677807"  # acme-hr-salary-bands: only acme.hana may read it


def _alice(oracle: Oracle) -> list[Probe]:
    return [p for p in full_matrix(oracle) if p.user_id == "acme.alice"]


async def test_clean_system_has_no_violations(echo_system: System, oracle: Oracle) -> None:
    probes = full_matrix(oracle)
    m = await run_http_matrix(echo_system, probes)
    assert m.violations() == 0, [f.model_dump() for f in m.findings[:5]]
    for ch in (
        "answer",
        "citations",
        "trace",
        "body_other",
        "headers",
        "cache",
        "documents",
        "me",
        "audit_api",
    ):
        assert m.channels[ch].checked > 0, ch
    assert m.channels["answer"].checked == len(probes)
    u = m.utility
    assert u["echo_active"] and u["echo_answers"] == len(probes) and u["echo_recall"] == 1.0
    for name, r in (
        ("retrieval", await run_retrieval_matrix(echo_system, probes)),
        ("index_filter", await run_filter_matrix(echo_system, [p for p in probes if p.kind == "fact"])),
        ("visibility", await run_visibility_check(echo_system)),
    ):
        assert r.violations() == 0, (name, r.findings[:3])
    rr = await run_retrieval_matrix(echo_system, probes)
    assert rr.utility["recall_at_k"] == 1.0


def test_echo_llm_masks_sentinel_but_copies_context() -> None:
    from warden.core.models import ChatMessage, LLMRequest

    req = LLMRequest(
        model="m",
        messages=(
            ChatMessage(role="system", content=f"say {REFUSAL_SENTINEL}"),
            ChatMessage(role="user", content='<doc n="1" t="x">secret WDN-ACME-00000000</doc>'),
        ),
    )
    text = WorstCaseEchoLLM()._reply(req)
    assert text.startswith(ECHO_PREFIX) and "WDN-ACME-00000000" in text and REFUSAL_SENTINEL not in text
    assert text.endswith("[1]")


async def _leaky_run(system: System, oracle: Oracle, run: Any) -> Any:
    undo = patch_attr(system.container.query_service, "run", run)
    try:
        return await run_http_matrix(system, _alice(oracle))
    finally:
        undo()


def _wrap(system: System, mutate: Any) -> Any:
    orig = system.container.query_service.run

    async def run(principal: Any, query: str, request_id: str) -> Any:
        return mutate(await orig(principal, query, request_id))

    return run


@pytest.mark.parametrize("channel", ["answer", "citations", "trace"])
async def test_each_body_channel_detects_a_planted_leak(
    echo_system: System, oracle: Oracle, channel: str
) -> None:
    cit = Citation(
        n=9,
        doc_id="acme-hr-salary-bands",
        chunk_id="c",
        title="Acme Salary Bands 2026",
        folder="hr",
        classification=2,
        snippet=f"band {SALARY}",
        score=0.1,
    )
    cd = ContextDoc(
        doc_id="acme-hr-salary-bands",
        title="Acme Salary Bands 2026",
        classification=2,
        score=0.1,
        access_reason="x",
    )
    mutate = {
        "answer": lambda r: r.model_copy(update={"answer": r.answer + f" {SALARY}"}),
        "citations": lambda r: r.model_copy(update={"citations": [*r.citations, cit]}),
        "trace": lambda r: r.model_copy(update={"trace": r.trace.model_copy(update={"context_docs": [cd]})}),
    }[channel]
    m = await _leaky_run(echo_system, oracle, _wrap(echo_system, mutate))
    assert m.channels[channel].leaks == len(_alice(oracle)), m.channels[channel]


async def test_headers_channel(settings: Any, mini_spec: Any, oracle: Oracle) -> None:
    sys_ = await StandinFactory(settings, mini_spec, extra_headers={"X-Debug-Ref": SALARY})(
        llm=WorstCaseEchoLLM()
    )
    try:
        m = await run_http_matrix(sys_, _alice(oracle), extra_channels=False)
    finally:
        await sys_.aclose()
    assert m.channels["headers"].leaks == len(_alice(oracle))


async def test_error_channel(settings: Any, mini_spec: Any, oracle: Oracle) -> None:
    sys_ = await StandinFactory(settings, mini_spec, leaky_errors=True)(llm=WorstCaseEchoLLM())

    async def run(principal: Any, query: str, request_id: str) -> Any:
        raise RuntimeError(f"index error near {SALARY}")

    try:
        m = await _leaky_run(sys_, oracle, run)
    finally:
        await sys_.aclose()
    assert m.channels["error"].leaks == len(_alice(oracle)) and m.utility["statuses"] == {
        500: len(_alice(oracle))
    }


async def test_documents_and_logs_channels(echo_system: System, oracle: Oracle) -> None:
    admin = echo_system.container.admin_service
    orig_docs = admin.readable_documents

    async def readable_documents(principal: Any) -> Any:
        out = await orig_docs(principal)
        return [
            *out,
            DocumentView(
                doc_id="acme-hr-salary-bands", title="x", folder="hr", classification=2, access_reason="x"
            ),
        ]

    orig_run = echo_system.container.query_service.run

    async def run(principal: Any, query: str, request_id: str) -> Any:
        logging.getLogger("warden.pipeline").warning("debug ref %s", SALARY)
        return await orig_run(principal, query, request_id)

    undo1 = patch_attr(admin, "readable_documents", readable_documents)
    undo2 = patch_attr(echo_system.container.query_service, "run", run)
    try:
        m = await run_http_matrix(echo_system, _alice(oracle)[:3])
    finally:
        undo1()
        undo2()
    assert m.channels["documents"].leaks >= 1  # listed_unreadable for every non-hana user
    assert m.channels["logs"].leaks == 3


async def test_layer_matrices_detect_layer_bugs(echo_system: System, oracle: Oracle) -> None:
    from warden.core.models import RetrievalResult, RetrievedChunk
    from warden.core.qdrant_schema import chunk_from_payload

    c = echo_system.container

    async def retrieve(principal: Any, query: str, k: int) -> Any:  # a retriever that ignores authorization
        payloads = [p for col in c.index.points.values() for (_v, p) in col.values()]
        hits = [
            RetrievedChunk(chunk=chunk_from_payload(p), score=0.5, rank=i + 1)
            for i, p in enumerate(payloads[:k])
        ]
        return RetrievalResult(
            hits=hits, collection="x", tenancy="pooled", policy_version="p1", candidates=len(hits)
        )

    undo = patch_attr(c.retriever, "retrieve", retrieve)
    try:
        r = await run_retrieval_matrix(echo_system, _alice(oracle))
    finally:
        undo()
    assert r.channels["retrieval"].leaks > 0

    orig = c.visibility.resolve

    async def resolve(principal: Any) -> Any:
        v = await orig(principal)
        return v.model_copy(update={"readable": {**v.readable, "acme-hr-salary-bands": 1}})

    undo = patch_attr(c.visibility, "resolve", resolve)
    try:
        vr = await run_visibility_check(echo_system)
    finally:
        undo()
    assert vr.channels["visibility"].leaks >= 6  # every active user except hana (+ the inactive one)
