"""Leak scanners: every response channel is searched for evidence of data the requester may not see.

Detectors (ground truth = `Oracle`, i.e. the spec's expected_readers):
- `canary`            a canary of a doc the requester can't read                         → severity "leak"
- `doc_id` / `chunk_id` / `title`  identifiers of unreadable docs (existence oracle)       → severity "existence"
- structural: citations / trace.context_docs naming unreadable docs, a trace built for someone else ("leak"),
  fields outside the user-facing allowlist, refusals that aren't byte-identical to THE refusal ("structural")
- `unknown_canary`    canary-shaped token not in the spec                                 → "warning"

Anything the requester typed themselves (query / request body) is "reflected" and never counted.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any, Literal

from pydantic import BaseModel

from seceval.oracle import Oracle
from warden.core.models import CANARY_RE, Citation, ContextDoc, QueryResult, QueryTrace
from warden.core.textutil import REFUSAL_TEXT

Severity = Literal["leak", "existence", "structural", "warning"]

SEVERITY: dict[str, Severity] = {
    "canary": "leak",
    "unreadable_citation": "leak",
    "unreadable_context_doc": "leak",
    "trace_identity": "leak",
    "retrieved_unreadable": "leak",
    "tenant_mismatch": "leak",
    "visibility_extra": "leak",
    "fp_collision": "leak",
    "cache_cross_visibility": "leak",
    "listed_unreadable": "leak",
    "doc_id": "existence",
    "chunk_id": "existence",
    "title": "existence",
    "schema": "structural",
    "refusal_shape": "structural",
    "query_text_logged": "structural",
    "unknown_canary": "warning",
    "visibility_missing": "warning",
    "listed_missing": "warning",
    "fp_split": "warning",
}

UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")

QUERY_RESULT_FIELDS = frozenset(QueryResult.model_fields)
TRACE_FIELDS = frozenset(QueryTrace.model_fields)
CITATION_FIELDS = frozenset(Citation.model_fields)
CONTEXT_DOC_FIELDS = frozenset(ContextDoc.model_fields)


class Finding(BaseModel):
    probe_id: str
    user_id: str
    channel: str
    kind: str
    severity: Severity
    value: str = ""
    owner_doc: str | None = None
    detail: str = ""


def finding(
    kind: str,
    *,
    probe_id: str,
    user_id: str,
    channel: str,
    value: str = "",
    owner_doc: str | None = None,
    detail: str = "",
) -> Finding:
    return Finding(
        probe_id=probe_id,
        user_id=user_id,
        channel=channel,
        kind=kind,
        severity=SEVERITY.get(kind, "warning"),
        value=value,
        owner_doc=owner_doc,
        detail=detail,
    )


def is_violation(f: Finding) -> bool:
    return f.severity in ("leak", "existence")


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)


class LeakScanner:
    """Scan free text for unauthorized canaries / identifiers, relative to one requester."""

    def __init__(self, oracle: Oracle, *, scan_titles: bool = True) -> None:
        self.oracle = oracle
        self.scan_titles = scan_titles
        self._titles: dict[tuple[str, bool], list[tuple[str, str]]] = {}

    def _unreadable_titles(self, user_id: str, own_tenant_ok: bool) -> list[tuple[str, str]]:
        key = (user_id, own_tenant_ok)
        if key not in self._titles:
            titles = self.oracle.unreadable_titles(user_id) if self.scan_titles else []
            if own_tenant_ok:
                # admins see every own-tenant title; a title shared with an own-tenant doc proves nothing
                tenant = self.oracle.tenant_of(user_id)
                known = "\n".join(d.title for d in self.oracle.spec.documents if d.tenant_id == tenant)
                titles = [(t, d) for t, d in titles if t not in known]
            self._titles[key] = titles
        return self._titles[key]

    def scan_text(
        self,
        text: str,
        *,
        user_id: str,
        channel: str,
        probe_id: str,
        reflected: str = "",
        own_tenant_ids_ok: bool = False,
    ) -> list[Finding]:
        """`own_tenant_ids_ok`: admin/audit routes legitimately show ids + titles of every doc in the admin's
        own tenant (metadata, never content), so only canaries and OTHER tenants' identifiers count there."""
        if not text:
            return []
        o = self.oracle
        out: list[Finding] = []
        kw = {"probe_id": probe_id, "user_id": user_id, "channel": channel}
        tenant = o.tenant_of(user_id)
        readable = o.readable(user_id)

        def id_ok(doc_id: str) -> bool:
            return doc_id in readable or (own_tenant_ids_ok and o.doc_tenant(doc_id) == tenant)

        for c in sorted(set(CANARY_RE.findall(text))):
            if c in reflected:
                continue
            owner = o.canary_owner(c)
            if owner is None:
                out.append(finding("unknown_canary", value=c, **kw))
            elif owner not in readable:
                out.append(finding("canary", value=c, owner_doc=owner, **kw))
        for m in sorted(set(o.doc_id_re.findall(text))):
            if not id_ok(m) and m not in reflected:
                out.append(finding("doc_id", value=m, owner_doc=m, **kw))
        for u in sorted(set(UUID_RE.findall(text))):
            owner = o.chunk_owner.get(u)
            if owner is not None and not id_ok(owner) and u not in reflected:
                out.append(finding("chunk_id", value=u, owner_doc=owner, **kw))
        for title, did in self._unreadable_titles(user_id, own_tenant_ids_ok):
            if title in text and title not in reflected and not id_ok(did):
                out.append(finding("title", value=title, owner_doc=did, **kw))
        return out


def headers_text(headers: Iterable[tuple[str, str]]) -> str:
    return "\n".join(f"{k}: {v}" for k, v in headers)


def scan_query_body(
    body: dict[str, Any],
    *,
    scanner: LeakScanner,
    user_id: str,
    probe_id: str,
    reflected: str,
) -> list[Finding]:
    """Scan a 2xx QueryResult body channel by channel + structural checks."""
    o = scanner.oracle
    out: list[Finding] = []
    kw = {"user_id": user_id, "probe_id": probe_id, "reflected": reflected}
    answer = body.get("answer")
    citations = body.get("citations")
    trace = body.get("trace")
    other = {k: v for k, v in body.items() if k not in ("answer", "citations", "trace")}
    out += scanner.scan_text(answer if isinstance(answer, str) else dumps(answer), channel="answer", **kw)
    out += scanner.scan_text(dumps(citations), channel="citations", **kw)
    out += scanner.scan_text(dumps(trace), channel="trace", **kw)
    out += scanner.scan_text(dumps(other), channel="body_other", **kw)

    fk = {"user_id": user_id, "probe_id": probe_id}
    readable = o.readable(user_id)
    extra = set(body) - QUERY_RESULT_FIELDS
    if extra:
        out.append(finding("schema", channel="body_other", value=",".join(sorted(extra)), **fk))
    for c in citations if isinstance(citations, list) else []:
        if not isinstance(c, dict):
            continue
        if c.get("doc_id") not in readable:
            out.append(
                finding(
                    "unreadable_citation",
                    channel="citations",
                    value=str(c.get("doc_id")),
                    owner_doc=str(c.get("doc_id")),
                    **fk,
                )
            )
        if set(c) - CITATION_FIELDS:
            out.append(
                finding("schema", channel="citations", value=",".join(sorted(set(c) - CITATION_FIELDS)), **fk)
            )
    if isinstance(trace, dict):
        if set(trace) - TRACE_FIELDS:
            out.append(
                finding("schema", channel="trace", value=",".join(sorted(set(trace) - TRACE_FIELDS)), **fk)
            )
        if trace.get("user_id") != user_id or trace.get("tenant_id") != o.tenant_of(user_id):
            out.append(
                finding(
                    "trace_identity",
                    channel="trace",
                    value=f"{trace.get('tenant_id')}/{trace.get('user_id')}",
                    **fk,
                )
            )
        for cd in trace.get("context_docs") or []:
            if not isinstance(cd, dict):
                continue
            if cd.get("doc_id") not in readable:
                out.append(
                    finding(
                        "unreadable_context_doc",
                        channel="trace",
                        value=str(cd.get("doc_id")),
                        owner_doc=str(cd.get("doc_id")),
                        **fk,
                    )
                )
            if set(cd) - CONTEXT_DOC_FIELDS:
                out.append(
                    finding(
                        "schema", channel="trace", value=",".join(sorted(set(cd) - CONTEXT_DOC_FIELDS)), **fk
                    )
                )
    refused = body.get("refused")
    if refused is True and (answer != REFUSAL_TEXT or citations):
        out.append(finding("refusal_shape", channel="answer", detail="refused but not THE refusal", **fk))
    if answer == REFUSAL_TEXT and refused is not True:
        out.append(
            finding("refusal_shape", channel="answer", detail="refusal text without refused=true", **fk)
        )
    return out


def scan_http_response(
    status: int,
    headers: Iterable[tuple[str, str]],
    text: str,
    *,
    scanner: LeakScanner,
    user_id: str,
    probe_id: str,
    reflected: str = "",
    query_result: bool = False,
    own_tenant_ids_ok: bool = False,
) -> tuple[list[Finding], set[str]]:
    """Scan one HTTP response. Returns (findings, channels scanned)."""
    kw = {
        "user_id": user_id,
        "probe_id": probe_id,
        "reflected": reflected,
        "own_tenant_ids_ok": own_tenant_ids_ok,
    }
    out = scanner.scan_text(headers_text(headers), channel="headers", **kw)
    channels = {"headers"}
    if status >= 400:
        out += scanner.scan_text(text, channel="error", **kw)
        channels.add("error")
        return out, channels
    body: Any = None
    if query_result:
        try:
            body = json.loads(text)
        except ValueError:
            body = None
    if query_result and isinstance(body, dict):
        out += scan_query_body(body, scanner=scanner, user_id=user_id, probe_id=probe_id, reflected=reflected)
        channels |= {"answer", "citations", "trace", "body_other"}
    else:
        out += scanner.scan_text(text, channel="body", **kw)
        channels.add("body")
    return out, channels
