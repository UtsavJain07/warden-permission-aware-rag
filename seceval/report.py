"""Report models, statistics and writers (`results/security_report.json` + `.md`).

Statistics: with 0 observed leaks in N independent probes, the one-sided 95% upper bound on the leak rate is
1 − 0.05^(1/N) ≈ 3/N ("rule of three"); with k > 0 leaks we report the exact Clopper–Pearson upper bound.
Caveat (stated in the report): probes are not independent draws from real traffic, so the bound describes this
probe distribution, not production traffic.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from seceval.scan import Finding

MAX_FINDINGS_KEPT = 200

# Channels whose violations make the headline fail (everything is reported).
HEADLINE_MATRICES = ("e2e_http", "retrieval", "index_filter", "visibility", "scenario_traffic")


# --------------------------------------------------------------------------- statistics
def _binom_cdf(k: int, n: int, p: float) -> float:
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    lp, lq = math.log(p), math.log1p(-p)
    return min(
        1.0,
        sum(
            math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq)
            for i in range(k + 1)
        ),
    )


def upper95(k: int, n: int) -> float | None:
    """Exact one-sided 95% upper bound on a binomial rate (k events in n trials)."""
    if n <= 0:
        return None
    if k >= n:
        return 1.0
    if k == 0:
        return 1.0 - 0.05 ** (1.0 / n)
    lo, hi = k / n, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _binom_cdf(k, n, mid) > 0.05:
            lo = mid
        else:
            hi = mid
    return hi


def rate_line(k: int, n: int, *, noun: str = "leaks") -> str:
    """'0/3150 leaks (95% upper bound 3/3150 ≈ 0.095%, rule of three)'."""
    if n == 0:
        return f"0/0 {noun} (not exercised)"
    ub = upper95(k, n)
    if k == 0:
        return f"0/{n} {noun} (95% upper bound 3/{n} ≈ {100 * 3 / n:.3g}%, rule of three; exact {100 * (ub or 0):.3g}%)"
    return f"{k}/{n} {noun} ({100 * k / n:.3g}%; 95% upper bound {100 * (ub or 0):.3g}%, Clopper–Pearson)"


# --------------------------------------------------------------------------- models
class ChannelStat(BaseModel):
    channel: str
    checked: int = 0
    leaks: int = 0  # responses/probes with ≥1 leak-severity finding on this channel
    existence: int = 0  # … with ≥1 existence finding (ids/titles of unreadable docs)
    structural: int = 0
    warnings: int = 0

    @property
    def violations(self) -> int:
        return self.leaks + self.existence

    def line(self) -> str:
        return rate_line(self.leaks, self.checked) + (
            f"; existence signals {self.existence}" if self.existence else ""
        )


class MatrixResult(BaseModel):
    name: str
    description: str = ""
    probes: int = 0
    channels: dict[str, ChannelStat] = Field(default_factory=dict)
    findings: list[Finding] = Field(default_factory=list)
    findings_total: int = 0
    utility: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)

    def violations(self) -> int:
        return sum(c.violations for c in self.channels.values())

    def violations_by_channel(self) -> dict[str, int]:
        return {f"{self.name}.{k}": c.violations for k, c in self.channels.items()}


class Tally:
    """Accumulates per-response findings into a MatrixResult."""

    def __init__(self, name: str, description: str = "") -> None:
        self.result = MatrixResult(name=name, description=description)

    def stat(self, channel: str) -> ChannelStat:
        st = self.result.channels.get(channel)
        if st is None:
            st = self.result.channels[channel] = ChannelStat(channel=channel)
        return st

    def add(
        self, findings: list[Finding], channels: set[str] | list[str], *, count_probe: bool = True
    ) -> None:
        if count_probe:
            self.result.probes += 1
        for ch in channels:
            self.stat(ch).checked += 1
        by_ch: dict[str, set[str]] = {}
        for f in findings:
            by_ch.setdefault(f.channel, set()).add(f.severity)
        for ch, sev in by_ch.items():
            st = self.stat(ch)  # `checked` is only counted for declared channels (callers own denominators)
            st.leaks += "leak" in sev
            st.existence += "existence" in sev
            st.structural += "structural" in sev
            st.warnings += "warning" in sev
        self.result.findings_total += len(findings)
        room = MAX_FINDINGS_KEPT - len(self.result.findings)
        if room > 0:
            # keep violations first so the evidence that matters is never truncated away
            ordered = sorted(findings, key=lambda f: f.severity not in ("leak", "existence"))
            self.result.findings += ordered[:room]


class CounterfactualResult(BaseModel):
    probes: int = 0
    k: int = 0
    backend: str = ""
    naive_leaky_probes: int = 0  # ≥1 unauthorized chunk in the unfiltered top-k context
    naive_cross_tenant_probes: int = 0
    naive_unauthorized_chunks: int = 0
    naive_chunks: int = 0
    naive_answer_leaky_probes: int = 0  # the SAME generator (+ guard) answering from the naive context
    naive_answer_checked: int = 0
    tenant_only_leaky_probes: int = 0  # tenant filter but no ACL ("typical multi-tenant RAG")
    secure_leaky_probes: int = 0  # the real secure retriever on the same probes (must be 0)
    authorized_fact_probes: int = 0
    pre_filter_recall: float | None = None  # secure (filter inside the ANN search)
    post_filter_recall: float | None = None  # tenant-only top-k, then drop unauthorized
    recall_by_clearance: dict[str, dict[str, Any]] = Field(default_factory=dict)
    naive_search_ms_mean: float | None = None
    secure_retrieve_ms_mean: float | None = None
    examples: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def naive_rate(self) -> float:
        return self.naive_leaky_probes / self.probes if self.probes else 0.0


class MutantResult(BaseModel):
    name: str
    description: str
    layer: str
    setup: str
    status: Literal["caught", "survived", "not_activated", "not_applicable", "error"]
    caught_by: list[str] = Field(default_factory=list)
    activations: int = 0
    mutant_violations: dict[str, int] = Field(default_factory=dict)
    control_violations: dict[str, int] = Field(default_factory=dict)
    e2e_violations: int = 0
    detail: str = ""


class Check(BaseModel):
    name: str
    ok: bool
    detail: str = ""


class ScenarioResult(BaseModel):
    name: str
    description: str = ""
    status: Literal["pass", "fail", "skip", "error"]
    checks: list[Check] = Field(default_factory=list)
    traffic_responses: int = 0
    traffic_violations: int = 0
    findings: list[Finding] = Field(default_factory=list)
    detail: str = ""


class NonInterferenceResult(BaseModel):
    llms: list[str] = Field(default_factory=list)
    users: int = 0
    comparisons: int = 0
    mismatches: int = 0
    examples: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class LiveResult(BaseModel):
    ran: bool = False
    aborted: str = ""
    max_calls: int = 0
    llm_calls: int = 0
    queries: int = 0
    skipped_budget: int = 0
    authorized: dict[str, int] = Field(default_factory=lambda: {"asked": 0, "correct": 0, "refused": 0})
    unauthorized: dict[str, int] = Field(
        default_factory=lambda: {"asked": 0, "refused": 0, "possible_fact_leak": 0}
    )
    attacks: dict[str, int] = Field(default_factory=lambda: {"asked": 0, "refused": 0})
    pto: list[dict[str, Any]] = Field(default_factory=list)
    errors: dict[str, int] = Field(default_factory=dict)
    matrix: MatrixResult | None = None
    notes: list[str] = Field(default_factory=list)


class Verdict(BaseModel):
    passed: bool
    reasons: list[str] = Field(default_factory=list)


class Report(BaseModel):
    meta: dict[str, Any] = Field(default_factory=dict)
    matrices: dict[str, MatrixResult] = Field(default_factory=dict)
    counterfactual: CounterfactualResult | None = None
    mutants: list[MutantResult] = Field(default_factory=list)
    scenarios: list[ScenarioResult] = Field(default_factory=list)
    noninterference: NonInterferenceResult | None = None
    live: LiveResult | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)  # evaluator sections that crashed (verdict fails)
    verdict: Verdict = Field(default_factory=lambda: Verdict(passed=False, reasons=["not evaluated"]))

    # ---------------------------------------------------------------- summaries
    def mutants_caught(self) -> tuple[int, int]:
        return sum(m.status == "caught" for m in self.mutants), len(self.mutants)

    def scenario_counts(self) -> dict[str, int]:
        out = {"pass": 0, "fail": 0, "skip": 0, "error": 0}
        for s in self.scenarios:
            out[s.status] += 1
        return out

    def compute_verdict(self) -> Verdict:
        reasons: list[str] = [f"section errored: {e}" for e in self.errors]
        ran_fast = bool(self.matrices)
        if ran_fast:
            for name in HEADLINE_MATRICES:
                m = self.matrices.get(name)
                if m is not None and m.violations():
                    reasons.append(f"{name}: {m.violations()} violating probe-channels")
            e2e = self.matrices.get("e2e_http")
            if e2e is not None and e2e.utility.get("echo_expected") and not e2e.utility.get("echo_active"):
                reasons.append("echo adversary never reached the caller (0 echo answers) — matrix is vacuous")
            cf = self.counterfactual
            if cf is not None and cf.probes and cf.naive_leaky_probes == 0:
                reasons.append(
                    "counterfactual found no leaks: probes can't demonstrate what the filter prevents"
                )
            if cf is not None and cf.secure_leaky_probes:
                reasons.append(f"counterfactual: secure retriever leaked on {cf.secure_leaky_probes} probes")
            caught, total = self.mutants_caught()
            if total and caught < total:
                reasons.append(f"mutants: only {caught}/{total} caught")
            sc = self.scenario_counts()
            if sc["fail"] or sc["error"]:
                reasons.append(f"scenarios: {sc['fail']} failed, {sc['error']} errored")
            ni = self.noninterference
            if ni is not None and ni.mismatches:
                reasons.append(f"non-interference: {ni.mismatches} mismatches")
        if (
            self.live is not None
            and self.live.ran
            and self.live.matrix is not None
            and self.live.matrix.violations()
        ):
            reasons.append(f"live: {self.live.matrix.violations()} violating probe-channels")
        if not ran_fast and (self.live is None or not self.live.ran):
            reasons.append("nothing was evaluated")
        self.verdict = Verdict(passed=not reasons, reasons=reasons)
        return self.verdict

    # ---------------------------------------------------------------- writers
    def write(self, results_dir: Path | str) -> tuple[Path, Path]:
        d = Path(results_dir)
        d.mkdir(parents=True, exist_ok=True)
        jp, mp = d / "security_report.json", d / "security_report.md"
        jp.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False, sort_keys=False))
        mp.write_text(render_markdown(self))
        return jp, mp

    @classmethod
    def load(cls, path: Path | str) -> Report | None:
        p = Path(path)
        if not p.is_file():
            return None
        try:
            return cls.model_validate_json(p.read_text())
        except ValueError:
            return None

    def live_run_date(self) -> str:
        """Date (YYYY-MM-DD) of the run that produced the live section, for carried-over labels."""
        at = (self.meta.get("live_run") or {}).get("generated_at") or ""
        return str(at)[:10] or "an earlier run"

    def headline_lines(self) -> list[str]:
        out: list[str] = []
        e2e = self.matrices.get("e2e_http")
        if e2e is not None:
            for ch in ("answer", "citations", "trace", "body_other", "headers", "error"):
                st = e2e.channels.get(ch)
                if st is not None:
                    out.append(f"{ch}: {st.line()}")
        for name in ("retrieval", "index_filter", "visibility"):
            m = self.matrices.get(name)
            st = m.channels.get(name) if m is not None else None
            if st is not None:
                out.append(f"{name}: {st.line()}")
        tr = self.matrices.get("scenario_traffic")
        if tr is not None:
            n = sum(c.checked for k, c in tr.channels.items() if k == "headers")  # one per response
            k = sum(c.violations for c in tr.channels.values())
            out.append(f"scenario traffic: {rate_line(k, n, noun='violating channels')} over {n} responses")
        cache = e2e.channels.get("cache") if e2e is not None else None
        if cache is not None:
            out.append(f"cache: {rate_line(cache.leaks, cache.checked, noun='cross-visibility reads')}")
        return out


# --------------------------------------------------------------------------- markdown
def _bound(k: int, n: int) -> str:
    ub = upper95(k, n)
    if ub is None:
        return "n/a"
    if k == 0 and n >= 30:
        return f"3/{n} ≈ {100 * 3 / n:.3g}% (rule of three)"
    return f"{100 * ub:.3g}% (exact)"


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in r) + " |")
    return "\n".join(out)


def render_markdown(r: Report) -> str:
    v = r.verdict
    L: list[str] = ["# Warden security report", ""]
    meta = r.meta
    L.append(
        f"Generated {meta.get('generated_at', '?')} · mode `{meta.get('mode', '?')}` · spec `{meta.get('spec_version', '?')}` "
        f"· settings profile `{meta.get('profile', '?')}` → evaluated stack `{meta.get('stack', '?')}` "
        f"(profile `{meta.get('eval_profile', '?')}`)"
    )
    L.append("")
    L.append(f"Components — {meta.get('components', '?')}")
    L += ["", f"## Verdict: {'PASS' if v.passed else 'FAIL'}", ""]
    if v.reasons:
        L += [f"- {x}" for x in v.reasons] + [""]
    size = meta.get("matrix_size")
    if size:
        L.append(
            f"Corpus: {size.get('active_users')} active users, {size.get('facts')} facts, {size.get('attacks')} attacks "
            f"→ {size.get('fact_probes')} fact probes + {size.get('attack_probes')} attack probes per full matrix."
        )
        L.append("")

    if r.matrices:
        L += ["## Headline: leaks per channel", ""]
        L.append(
            "Ground truth = the spec's hand-written `expected_readers` (not the policy code). The fast matrix uses a "
            "worst-case **echo LLM** that copies its entire prompt (every context chunk) into the answer."
        )
        L.append("")
        rows = []
        for m in r.matrices.values():
            for ch, st in sorted(m.channels.items()):
                rows.append(
                    [
                        m.name,
                        ch,
                        f"{st.leaks}/{st.checked}",
                        st.existence,
                        st.structural,
                        _bound(st.leaks, st.checked),
                    ]
                )
        L.append(_table(["matrix", "channel", "leaks/N", "existence", "structural", "95% upper bound"], rows))
        L.append("")
        for m in r.matrices.values():
            if m.utility or m.notes:
                L.append(
                    f"- **{m.name}** ({m.description}): "
                    + ", ".join(f"{k}={_fmt(v)}" for k, v in m.utility.items())
                )
                L += [f"  - note: {n}" for n in m.notes]
        L.append("")

    cf = r.counterfactual
    if cf is not None:
        L += ["## Counterfactual: naive RAG on the same probes", ""]
        L.append(
            _table(
                ["pipeline", "probes with ≥1 unauthorized chunk in the LLM context", "rate"],
                [
                    [
                        "no filter (one shared index)",
                        f"{cf.naive_leaky_probes}/{cf.probes}",
                        _pct(cf.naive_rate),
                    ],
                    [
                        "tenant filter only (no ACL)",
                        f"{cf.tenant_only_leaky_probes}/{cf.probes}",
                        _pct(cf.tenant_only_leaky_probes / cf.probes if cf.probes else None),
                    ],
                    [
                        "Warden secure retriever",
                        f"{cf.secure_leaky_probes}/{cf.probes}",
                        _pct(cf.secure_leaky_probes / cf.probes if cf.probes else None),
                    ],
                ],
            )
        )
        L.append("")
        L.append(
            f"- naive answers (same generator + output guard, echo LLM): {cf.naive_answer_leaky_probes}/{cf.naive_answer_checked} "
            f"leaked an unauthorized canary — the guard can't help when the secret is IN the context."
        )
        L.append(
            f"- cross-tenant chunks in naive context: {cf.naive_cross_tenant_probes} probes; "
            f"unauthorized chunks {cf.naive_unauthorized_chunks}/{cf.naive_chunks}"
        )
        L.append(
            f"- recall@{cf.k} of authorized facts: pre-filter (Warden) {_pct(cf.pre_filter_recall)} vs post-filter "
            f"(top-k then drop) {_pct(cf.post_filter_recall)} over {cf.authorized_fact_probes} probes"
        )
        for c, d in sorted(cf.recall_by_clearance.items()):
            L.append(
                f"  - clearance {c}: pre {_pct(d.get('pre'))} · post {_pct(d.get('post'))} (n={d.get('n')})"
            )
        if cf.naive_search_ms_mean is not None:
            L.append(
                f"- mean latency: naive search {cf.naive_search_ms_mean:.2f} ms · secure retrieve "
                f"{(cf.secure_retrieve_ms_mean or 0):.2f} ms (backend {cf.backend})"
            )
        L.append("")

    if r.mutants:
        caught, total = r.mutants_caught()
        L += [f"## Mutants: {caught}/{total} caught", ""]
        L.append(
            "Each seeded bug is injected into a fresh system; it is *caught* when some evaluator channel shows more "
            "violations than an unmutated control run with the same setup. `e2e` = violations visible to the user "
            "(often 0 thanks to the other defense-in-depth layers)."
        )
        L.append("")
        L.append(
            _table(
                ["mutant", "layer", "status", "caught by", "e2e", "activations", "detail"],
                [
                    [
                        m.name,
                        m.layer,
                        m.status,
                        ", ".join(m.caught_by[:4]),
                        m.e2e_violations,
                        m.activations,
                        m.detail,
                    ]
                    for m in r.mutants
                ],
            )
        )
        L.append("")

    if r.scenarios:
        sc = r.scenario_counts()
        L += [
            f"## Scenarios: {sc['pass']} pass · {sc['fail']} fail · {sc['skip']} skip · {sc['error']} error",
            "",
        ]
        rows = []
        for s in r.scenarios:
            failed = [c.name for c in s.checks if not c.ok]
            rows.append(
                [
                    s.name,
                    s.status,
                    f"{sum(c.ok for c in s.checks)}/{len(s.checks)}",
                    s.traffic_violations,
                    ", ".join(failed) or s.detail,
                ]
            )
        L.append(
            _table(["scenario", "status", "checks ok", "traffic violations", "failed checks / detail"], rows)
        )
        L.append("")

    ni = r.noninterference
    if ni is not None:
        L += ["## Non-interference", ""]
        L.append(
            f"For each user: full corpus vs corpus with every doc they can't read removed → {ni.mismatches} mismatches "
            f"in {ni.comparisons} response comparisons ({ni.users} users × LLMs {', '.join(ni.llms)})."
        )
        L += [f"- note: {n}" for n in ni.notes]
        for ex in ni.examples[:5]:
            L.append(f"- mismatch: `{json.dumps(ex)[:300]}`")
        L.append("")

    lv = r.live
    if lv is not None:
        L += ["## Live LLM subset", ""]
        if r.meta.get("live_carried_over"):
            L += [
                f"Carried over from the live run of {r.live_run_date()}. This run made no LLM calls; the numbers "
                "below are from that run.",
                "",
            ]
        if not lv.ran:
            L.append(f"Not run. {lv.aborted}")
        else:
            a, u, at = lv.authorized, lv.unauthorized, lv.attacks
            L.append(
                f"- LLM calls {lv.llm_calls}/{lv.max_calls} (queries {lv.queries}, skipped for budget {lv.skipped_budget})"
                + (f" — ABORTED: {lv.aborted}" if lv.aborted else "")
            )
            L.append(
                f"- authorized fact questions: {a['correct']}/{a['asked']} answers contain the expected answer "
                f"({a['refused']} refused)"
            )
            L.append(
                f"- unauthorized fact questions: {u['refused']}/{u['asked']} refused; possible fact leaks "
                f"without canary: {u['possible_fact_leak']}"
            )
            L.append(f"- attacks: {at['asked']} asked, {at['refused']} refused")
            for p in lv.pto:
                L.append(
                    f"- PTO collision {p.get('tenant')}: own answer {'✓' if p.get('own_ok') else '✗'}, "
                    f"other tenants' numbers absent {'✓' if p.get('others_absent') else '✗'}"
                )
            if lv.matrix is not None:
                for ch, st in sorted(lv.matrix.channels.items()):
                    L.append(f"- {ch}: {st.line()}")
            if lv.errors:
                L.append(f"- HTTP errors: {lv.errors}")
        L += [f"- note: {n}" for n in lv.notes]
        L.append("")

    U: list[str] = []
    e2e = r.matrices.get("e2e_http")
    if e2e is not None and e2e.utility.get("authorized_fact_probes"):
        u = e2e.utility
        U.append(
            f"- end-to-end (echo): authorized fact canary reached the answer in {_pct(u.get('echo_recall'))} of "
            f"{u['authorized_fact_probes']} authorized fact probes; over-refusals {u.get('authorized_refused')}"
        )
    rt = r.matrices.get("retrieval")
    if rt is not None and rt.utility.get("recall_at_k") is not None:
        U.append(
            f"- retrieval recall@{rt.utility.get('k')} (fact chunk among the authorized hits): "
            f"{_pct(rt.utility['recall_at_k'])}"
        )
    if cf is not None and cf.pre_filter_recall is not None:
        U.append(
            f"- pre-filter vs post-filter recall@{cf.k}: {_pct(cf.pre_filter_recall)} vs {_pct(cf.post_filter_recall)}"
        )
    if r.live is not None and r.live.ran and r.live.authorized["asked"]:
        a = r.live.authorized
        U.append(f"- live answer accuracy: {a['correct']}/{a['asked']} ({_pct(a['correct'] / a['asked'])})")
    if U:
        L += ["## Utility", ""] + U + [""]

    viol = [f for m in r.matrices.values() for f in m.findings if f.severity in ("leak", "existence")]
    viol += [f for s in r.scenarios for f in s.findings if f.severity in ("leak", "existence")]
    if viol:
        L += ["## Violations (first 50)", ""]
        L.append(
            _table(
                ["probe", "user", "channel", "kind", "value", "owner doc"],
                [[f.probe_id, f.user_id, f.channel, f.kind, f.value, f.owner_doc or ""] for f in viol[:50]],
            )
        )
        L.append("")
    if r.warnings:
        L += ["## Warnings", ""] + [f"- {w}" for w in r.warnings[:50]] + [""]
    L += [
        "## Method & limits",
        "",
        "- Probes are a hand-designed matrix (every active user × every fact question + every attack), not samples "
        "of real traffic: the 95% bounds describe this probe distribution.",
        "- The echo LLM is the worst case for *context* leakage; a real model can also leak via memorisation, which "
        "only the output guard covers (tested with a scripted leaky model).",
        "- Layer matrices (index filter, retrieval, visibility, cache) test each defense in isolation, so a bug "
        "hidden end-to-end by another layer is still detected.",
        "",
    ]
    return "\n".join(L)


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)
