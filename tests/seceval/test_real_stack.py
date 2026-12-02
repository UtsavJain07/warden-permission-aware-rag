"""Integration: the whole fast evaluation against the REAL stack (CONTRACTS §5 `build_container(prefer_real=True)`
+ the real `create_app`, real authz + generation over in-memory storage) on the frozen mini spec.

Skipped until the modules exist. This is the test that turns seceval's verdict into a regression gate."""

from __future__ import annotations

import importlib
from typing import Any

import pytest

from seceval.run import EvalConfig, arun_all
from warden.core.config import Settings

REAL = (
    "warden.container",
    "warden.api.app",
    "warden.authz.engine",
    "warden.authz.visibility",
    "warden.authz.authenticator",
    "warden.generation.generator",
    "warden.generation.guard",
)


def _missing() -> list[str]:
    out = []
    for m in REAL:
        try:
            importlib.import_module(m)
        except ImportError:
            out.append(m)
    return out


@pytest.mark.skipif(bool(_missing()), reason=f"real stack incomplete: {_missing()}")
async def test_fast_evaluation_passes_on_real_stack(settings: Settings, mini_spec: Any) -> None:
    r = await arun_all(settings, mode="fast", spec=mini_spec, config=EvalConfig.quick(), write=False)
    comp = r.meta["component_classes"]
    assert comp["authenticator"].startswith("warden.authz") and comp["generator"].startswith(
        "warden.generation"
    )
    assert comp["llm"] == "seceval.adversaries.WorstCaseEchoLLM"
    failed = [
        (s.name, [c.name for c in s.checks if not c.ok], s.detail) for s in r.scenarios if s.status != "pass"
    ]
    assert r.verdict.passed, (
        r.verdict.reasons,
        r.errors,
        failed,
        [m.model_dump() for m in r.mutants if m.status != "caught"],
    )
    assert r.mutants_caught() == (7, 7)
    assert r.matrices["e2e_http"].utility["echo_active"]
