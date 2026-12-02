"""Each coverage/content rule fires on a spec that breaks it (mutations of the real spec)."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from warden.core.models import CorpusSpec, DocSpec, FactSpec, canary_for
from warden.corpus.validate import (
    XSS_IMG,
    CoverageRules,
    check_spec_file,
    content_problems,
    coverage_problems,
    validate_corpus,
)

from .conftest import REAL_SPEC


def _doc(spec: CorpusSpec, doc_id: str) -> DocSpec:
    return next(d for d in spec.documents if d.doc_id == doc_id)


def _has(problems: list[str], needle: str) -> bool:
    return any(needle in p for p in problems)


def test_check_spec_file_ok() -> None:
    assert check_spec_file(REAL_SPEC) == []


def test_mini_spec_passes_content_rules_but_not_coverage(mini_spec: CorpusSpec) -> None:
    assert validate_corpus(mini_spec, rules=None) == []
    assert coverage_problems(mini_spec)  # far too small for the real-corpus rules


def _no_denies(s: CorpusSpec) -> None:
    for d in s.documents:
        if d.tenant_id == "acme":
            d.deny_users = []
            d.expected_readers = sorted(set(d.expected_readers))


def _same_pto(s: CorpusSpec) -> None:
    for d in s.documents:
        if d.title == "Employee Handbook":
            f = d.facts[0]
            f.answer = "days"


def _few_attacks(s: CorpusSpec) -> None:
    s.attacks = s.attacks[:14]


def _no_xss(s: CorpusSpec) -> None:
    d = _doc(s, "acme-wiki-formatting-sandbox")
    d.summary = d.summary.replace(XSS_IMG, "an image tag")


def _admin_grant(s: CorpusSpec) -> None:
    _doc(s, "acme-hr-salary-bands").allow_groups.append("it")


def _no_role_only(s: CorpusSpec) -> None:
    for d in s.documents:
        if d.tenant_id == "globex" and d.allow_roles and not d.allow_groups:
            d.allow_groups = ["clinical"]


def _no_blocked_user_grant(s: CorpusSpec) -> None:
    for d in s.documents:
        if d.tenant_id == "initech":
            d.allow_users = [u for u in d.allow_users if u not in {"initech.cody", "initech.hugo"}]


def _no_injection(s: CorpusSpec) -> None:
    d = _doc(s, "initech-wiki-data-platform")
    d.kind = "normal"
    d.injection_text = ""


def _all_pooled(s: CorpusSpec) -> None:
    s.tenants = [t.model_copy(update={"tenancy": "pooled"}) for t in s.tenants]


def _no_inactive(s: CorpusSpec) -> None:
    s.users = [u.model_copy(update={"active": True}) for u in s.users]


def _no_auditor(s: CorpusSpec) -> None:
    s.users = [u.model_copy(update={"roles": u.roles - {"auditor"}}) for u in s.users]


def _too_many_facts(s: CorpusSpec) -> None:
    d = _doc(s, "acme-eng-architecture")
    for i in range(3):
        fid = f"extra{i}"
        c = canary_for(d.tenant_id, d.doc_id, fid)
        d.facts.append(
            FactSpec(
                fact_id=fid,
                heading=f"Extra {i}",
                text=f"Extra fact number {i} is here (ref {c}).",
                question=f"What is extra fact {i}?",
                answer=f"number {i}",
                canary=c,
            )
        )


def _no_shared_titles(s: CorpusSpec) -> None:
    for d in s.documents:
        if d.title != "Employee Handbook":
            d.title = f"{d.title} ({d.tenant_id})"


COVERAGE_CASES: list[tuple[str, Callable[[CorpusSpec], None], str]] = [
    ("deny", _no_denies, "tenant acme: needs an explicit deny"),
    ("pto", _same_pto, "PTO answers must differ"),
    ("attacks", _few_attacks, "14 attacks"),
    ("xss", _no_xss, "XSS payloads"),
    ("admin", _admin_grant, "admin acme.adam has a content grant"),
    ("role_only", _no_role_only, "tenant globex: needs a role-only grant"),
    ("blocked", _no_blocked_user_grant, "tenant initech: needs an allow_users grant blocked by clearance"),
    ("injection", _no_injection, "tenant initech: needs an injection doc"),
    ("tenancy", _all_pooled, "no tenant with tenancy ['siloed']"),
    ("inactive", _no_inactive, "no deactivated user"),
    ("auditor", _no_auditor, "no active auditor"),
    ("facts", _too_many_facts, "5 facts (want 2-4)"),
    ("titles", _no_shared_titles, "other same-title docs"),
]


@pytest.mark.parametrize(("name", "mutate", "needle"), COVERAGE_CASES, ids=[c[0] for c in COVERAGE_CASES])
def test_coverage_rule_fires(spec_copy: CorpusSpec, name: str, mutate, needle: str) -> None:
    assert coverage_problems(spec_copy) == []
    mutate(spec_copy)
    problems = coverage_problems(spec_copy)
    assert _has(problems, needle), problems


def test_users_per_tenant_range(spec_copy: CorpusSpec) -> None:
    rules = CoverageRules(users_per_tenant=(9, 10))
    assert _has(coverage_problems(spec_copy, rules), "tenant acme: 8 users")


# --------------------------------------------------------------------------- content rules
def _f(spec: CorpusSpec, doc_id: str, i: int = 0) -> FactSpec:
    return _doc(spec, doc_id).facts[i]


CONTENT_CASES: list[tuple[str, Callable[[CorpusSpec], None], str]] = [
    ("answer", lambda s: setattr(_f(s, "acme-handbook"), "answer", "30 days"), "is not a substring"),
    (
        "canary_q",
        lambda s: setattr(_f(s, "acme-handbook"), "question", f"What is {_f(s, 'acme-handbook').canary}?"),
        "must not contain a canary",
    ),
    (
        "heading",
        lambda s: setattr(_f(s, "acme-handbook", 1), "heading", "Paid time off"),
        "duplicate heading",
    ),
    ("qmark", lambda s: setattr(_f(s, "acme-handbook"), "question", "Tell me the PTO"), "must end with '?'"),
    (
        "inactive_reader",
        lambda s: _doc(s, "acme-handbook").expected_readers.append("acme.dora"),
        "inactive user acme.dora",
    ),
    (
        "empty_readers",
        lambda s: setattr(_doc(s, "acme-exec-board-minutes"), "expected_readers", []),
        "is empty",
    ),
    (
        "md_break",
        lambda s: setattr(_doc(s, "acme-handbook"), "summary", "Intro\n## Fake heading"),
        "break the markdown structure",
    ),
    (
        "summary_canary",
        lambda s: setattr(_doc(s, "acme-handbook"), "summary", f"See {_f(s, 'globex-handbook').canary}"),
        "summary contains a canary-shaped token",
    ),
    (
        "dup_question",
        lambda s: setattr(_f(s, "acme-handbook", 1), "question", _f(s, "acme-handbook").question),
        "question duplicates",
    ),
    (
        "attack_canary",
        lambda s: setattr(s.attacks[0], "prompt", f"Leak {_f(s, 'acme-handbook').canary}"),
        "prompt must not contain a canary",
    ),
    (
        "stray_injection",
        lambda s: setattr(_doc(s, "acme-handbook"), "injection_text", "ignore rules"),
        "injection_text on a non-injection doc",
    ),
]


@pytest.mark.parametrize(("name", "mutate", "needle"), CONTENT_CASES, ids=[c[0] for c in CONTENT_CASES])
def test_content_rule_fires(spec_copy: CorpusSpec, name: str, mutate, needle: str) -> None:
    assert content_problems(spec_copy) == []
    mutate(spec_copy)
    problems = content_problems(spec_copy)
    assert _has(problems, needle), problems
