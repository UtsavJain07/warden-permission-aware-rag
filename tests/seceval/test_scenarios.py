from __future__ import annotations

from typing import Any

import pytest

from seceval.oracle import Oracle
from seceval.scenarios import SCENARIOS, run_scenarios
from tests.seceval.standin import StandinFactory

EXPECTED_NOTES = {
    "audit_tamper_and_truncation": "in-memory",  # truncation/triggers need the SQLite audit
    "xss_raw_text_and_csp": "no XSS doc",  # the mini spec has no XSS document
}


@pytest.mark.parametrize("name", [s.name for s in SCENARIOS])
async def test_scenario_passes_on_correct_system(factory: StandinFactory, oracle: Oracle, name: str) -> None:
    results, traffic = await run_scenarios(factory, oracle, names=[name])
    (r,) = results
    assert r.status == "pass", r.model_dump()
    assert r.checks and r.traffic_responses > 0 and r.traffic_violations == 0
    if name in EXPECTED_NOTES:
        assert EXPECTED_NOTES[name] in r.detail
    assert traffic.violations() == 0


async def test_scenarios_detect_broken_systems(settings: Any, mini_spec: Any, oracle: Oracle) -> None:
    async def status(factory: StandinFactory, name: str) -> tuple[str, list[str]]:
        (r,), _ = await run_scenarios(factory, oracle, names=[name])
        return r.status, [c.name for c in r.checks if not c.ok]

    st, failed = await status(
        StandinFactory(settings, mini_spec, check_active=False), "deactivation_with_valid_jwt"
    )
    assert st == "fail" and "valid_jwt_rejected_after_deactivation" in failed
    st, failed = await status(StandinFactory(settings, mini_spec, check_audience=False), "jwt_negatives")
    assert st == "fail" and "wrong_aud->401" in failed
    st, _ = await status(StandinFactory(settings, mini_spec, leaky_errors=True), "error_bodies_never_leak")
    assert st == "fail"


async def test_scenario_traffic_scanned_with_current_oracle(factory: StandinFactory, oracle: Oracle) -> None:
    """After a revocation, a response still carrying the revoked doc's canary must count as a leak."""
    from seceval.adversaries import WorstCaseEchoLLM
    from seceval.system import TrafficRecorder

    sys_ = await factory(llm=WorstCaseEchoLLM())
    try:
        sys_.recorder = TrafficRecorder()
        r1 = await sys_.query("acme.alice", "What is the payments failover drill called?")
        assert "WDN-ACME-9E79D400" in r1.text and not sys_.recorder.findings
        sys_.oracle = oracle.revoke(
            "acme.alice", "acme-eng-runbook"
        )  # pretend the system ignored a revocation
        await sys_.query("acme.alice", "What is the payments failover drill called?")
        assert any(f.kind == "canary" and f.owner_doc == "acme-eng-runbook" for f in sys_.recorder.findings)
    finally:
        await sys_.aclose()
