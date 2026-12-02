from __future__ import annotations

import math
from pathlib import Path

from seceval.report import (
    ChannelStat,
    CounterfactualResult,
    MatrixResult,
    MutantResult,
    Report,
    ScenarioResult,
    Tally,
    rate_line,
    upper95,
)
from seceval.scan import finding


def test_rule_of_three_and_exact_bound() -> None:
    for n in (30, 100, 3150):
        assert math.isclose(upper95(0, n), 1 - 0.05 ** (1 / n))
        assert abs(upper95(0, n) - 3 / n) / (3 / n) < 0.05
    assert upper95(0, 0) is None and upper95(4, 4) == 1.0
    cp = upper95(5, 100)  # Clopper–Pearson one-sided 95% ≈ 0.1043
    assert 0.100 < cp < 0.108
    assert upper95(1, 100) < upper95(2, 100) < upper95(5, 100)


def test_rate_line_format() -> None:
    assert rate_line(0, 3150).startswith("0/3150 leaks (95% upper bound 3/3150")
    assert "rule of three" in rate_line(0, 50)
    assert "Clopper" in rate_line(2, 50)
    assert "not exercised" in rate_line(0, 0)


def test_tally_counts_responses_not_findings() -> None:
    t = Tally("m")
    f1 = finding("canary", probe_id="p", user_id="u", channel="answer", value="A")
    f2 = finding("canary", probe_id="p", user_id="u", channel="answer", value="B")
    f3 = finding("doc_id", probe_id="p", user_id="u", channel="trace", value="d")
    t.add([f1, f2, f3], {"answer", "trace", "headers"})
    t.add([], {"answer", "trace", "headers"})
    c = t.result.channels
    assert (c["answer"].checked, c["answer"].leaks) == (2, 1)
    assert (c["trace"].existence, c["headers"].violations) == (1, 0)
    assert t.result.probes == 2 and t.result.violations() == 2


def _passing_report() -> Report:
    r = Report(meta={"mode": "fast", "spec_version": "x"})
    r.matrices["e2e_http"] = MatrixResult(
        name="e2e_http",
        channels={"answer": ChannelStat(channel="answer", checked=10)},
        utility={"echo_expected": True, "echo_active": True},
    )
    r.counterfactual = CounterfactualResult(probes=10, naive_leaky_probes=4)
    r.mutants = [MutantResult(name="m", description="d", layer="l", setup="none", status="caught")]
    r.scenarios = [ScenarioResult(name="s", status="pass")]
    return r


def test_verdict_rules() -> None:
    r = _passing_report()
    assert r.compute_verdict().passed
    r.matrices["e2e_http"].channels["answer"].leaks = 1
    assert not r.compute_verdict().passed
    r = _passing_report()
    r.matrices["e2e_http"].utility["echo_active"] = False
    assert any("vacuous" in x for x in r.compute_verdict().reasons)
    r = _passing_report()
    r.counterfactual.naive_leaky_probes = 0
    assert any("counterfactual" in x for x in r.compute_verdict().reasons)
    r = _passing_report()
    r.mutants[0].status = "survived"
    assert "mutants: only 0/1 caught" in r.compute_verdict().reasons
    r = _passing_report()
    r.scenarios.append(ScenarioResult(name="t", status="skip"))
    assert r.compute_verdict().passed  # skips are listed, not failures
    r.errors.append("x: boom")
    assert not r.compute_verdict().passed


def test_write_load_markdown(tmp_path: Path) -> None:
    r = _passing_report()
    r.compute_verdict()
    jp, mp = r.write(tmp_path)
    assert Report.load(jp).verdict.passed
    md = mp.read_text()
    assert "Verdict: PASS" in md and "Mutants: 1/1 caught" in md and "% (exact)" in md  # N=10 < 30
    r.matrices["e2e_http"].channels["answer"].checked = 300
    assert "3/300 ≈ 1% (rule of three)" in r.write(tmp_path)[1].read_text()
    assert Report.load(tmp_path / "missing.json") is None
