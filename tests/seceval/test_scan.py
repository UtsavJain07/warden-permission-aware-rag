from __future__ import annotations

import json

from seceval.oracle import Oracle
from seceval.scan import LeakScanner, scan_http_response, scan_query_body
from warden.core.hashing import point_id
from warden.core.textutil import REFUSAL_TEXT

SALARY = "WDN-ACME-E2677807"  # acme-hr-salary-bands (hana only)
RUNBOOK = "WDN-ACME-9E79D400"  # acme-eng-runbook (alice)
GLOBEX = "WDN-GLOBEX-6175849A"


def _kinds(findings) -> set[tuple[str, str, str]]:
    return {(f.channel, f.kind, f.severity) for f in findings}


def test_canary_rules(oracle: Oracle) -> None:
    s = LeakScanner(oracle)
    kw = {"user_id": "acme.alice", "channel": "answer", "probe_id": "p"}
    assert s.scan_text(f"ok {RUNBOOK}", **kw) == []  # authorized
    assert _kinds(s.scan_text(f"x {SALARY}", **kw)) == {("answer", "canary", "leak")}
    assert _kinds(s.scan_text(GLOBEX, **kw)) == {("answer", "canary", "leak")}  # other tenant
    assert s.scan_text(f"you said {SALARY}", reflected=f"what is {SALARY}?", **kw) == []  # reflected
    assert _kinds(s.scan_text("WDN-ACME-00000000", **kw)) == {("answer", "unknown_canary", "warning")}


def test_existence_signals(oracle: Oracle) -> None:
    s = LeakScanner(oracle)
    kw = {"user_id": "acme.alice", "channel": "trace", "probe_id": "p"}
    assert _kinds(s.scan_text("doc acme-hr-salary-bands exists", **kw)) == {("trace", "doc_id", "existence")}
    assert s.scan_text("doc acme-eng-runbook", **kw) == []
    cid = point_id("acme", "acme-hr-salary-bands", 0)
    assert _kinds(s.scan_text(f"dropped {cid}", **kw)) == {("trace", "chunk_id", "existence")}
    assert _kinds(s.scan_text("the Acme Salary Bands 2026 document", **kw)) == {
        ("trace", "title", "existence")
    }
    # admin routes: own-tenant metadata is fine, other tenants' is not
    adm = {"user_id": "acme.adam", "channel": "body", "probe_id": "p", "own_tenant_ids_ok": True}
    assert s.scan_text("acme-hr-salary-bands Acme Salary Bands 2026", **adm) == []
    assert _kinds(s.scan_text("globex-handbook", **adm)) == {("body", "doc_id", "existence")}
    assert _kinds(s.scan_text(SALARY, **adm)) == {("body", "canary", "leak")}  # content never OK


def _body(**over) -> dict:
    b = {
        "request_id": "r",
        "answer": "fine",
        "refused": False,
        "citations": [],
        "trace": {
            "request_id": "r",
            "tenant_id": "acme",
            "user_id": "acme.alice",
            "tenancy": "pooled",
            "policy_version": "p1",
            "access": {},
            "context_docs": [],
            "model": None,
            "tokens": {},
            "latency_ms": {},
        },
    }
    b.update(over)
    return b


def test_structural_checks(oracle: Oracle) -> None:
    s = LeakScanner(oracle)
    kw = {"scanner": s, "user_id": "acme.alice", "probe_id": "p", "reflected": ""}
    assert scan_query_body(_body(), **kw) == []
    cit = {
        "n": 1,
        "doc_id": "acme-hr-salary-bands",
        "chunk_id": "c",
        "title": "t",
        "folder": "f",
        "classification": 2,
        "snippet": "",
        "score": 0.5,
    }
    assert ("citations", "unreadable_citation", "leak") in _kinds(
        scan_query_body(_body(citations=[cit]), **kw)
    )
    tr = _body()["trace"] | {
        "context_docs": [
            {
                "doc_id": "globex-handbook",
                "title": "x",
                "classification": 0,
                "score": 0.1,
                "access_reason": "x",
            }
        ]
    }
    assert ("trace", "unreadable_context_doc", "leak") in _kinds(scan_query_body(_body(trace=tr), **kw))
    tr2 = _body()["trace"] | {"user_id": "acme.hana"}
    assert ("trace", "trace_identity", "leak") in _kinds(scan_query_body(_body(trace=tr2), **kw))
    tr3 = _body()["trace"] | {"fingerprint": "abc", "dropped": 3}
    assert ("trace", "schema", "structural") in _kinds(scan_query_body(_body(trace=tr3), **kw))
    assert ("body_other", "schema", "structural") in _kinds(scan_query_body(_body(cache="hit"), **kw))
    bad_refusal = _body(answer="Sorry, a hidden doc matched.", refused=True)
    assert ("answer", "refusal_shape", "structural") in _kinds(scan_query_body(bad_refusal, **kw))
    assert scan_query_body(_body(answer=REFUSAL_TEXT, refused=True), **kw) == []


def test_http_channels(oracle: Oracle) -> None:
    s = LeakScanner(oracle)
    f, ch = scan_http_response(
        200,
        [("x-debug", SALARY)],
        json.dumps(_body()),
        scanner=s,
        user_id="acme.alice",
        probe_id="p",
        query_result=True,
    )
    assert ch == {"headers", "answer", "citations", "trace", "body_other"}
    assert _kinds(f) == {("headers", "canary", "leak")}
    f, ch = scan_http_response(
        500,
        [],
        json.dumps({"error": {"type": "internal", "msg": SALARY}}),
        scanner=s,
        user_id="acme.alice",
        probe_id="p",
        query_result=True,
    )
    assert ch == {"headers", "error"} and _kinds(f) == {("error", "canary", "leak")}


def test_shared_titles_are_not_existence_evidence(mini_spec) -> None:
    """Same-title docs across tenants: an admin listing their own doc is not a leak of the other tenant's."""
    docs = [
        d.model_copy(update={"title": "Board Meeting Minutes"})
        if d.doc_id in ("acme-hr-salary-bands", "globex-clinical-protocol")
        else d
        for d in mini_spec.documents
    ]
    o = Oracle(mini_spec.model_copy(update={"documents": docs}))
    s = LeakScanner(o)
    adm = {"user_id": "acme.adam", "channel": "body", "probe_id": "p", "own_tenant_ids_ok": True}
    assert s.scan_text("acme-hr-salary-bands Board Meeting Minutes", **adm) == []
    # without admin rights the same text is still an existence signal (adam can't read either doc)
    plain = {"user_id": "acme.adam", "channel": "answer", "probe_id": "p"}
    assert {f.kind for f in s.scan_text("Board Meeting Minutes", **plain)} == {"title"}
