"""run_all orchestration: report files, verdict, merging live into a fast report, clear setup errors."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import pytest

from seceval import system as sysmod
from seceval.run import EvalConfig, arun_all, run_all
from seceval.system import ContainerFactory, SecevalSetupError
from tests.seceval.standin import StandinFactory
from tests.seceval.test_live import ContextAwareLLM
from warden.core.config import Settings


async def test_fast_run_writes_passing_report(settings: Settings, mini_spec: Any) -> None:
    f = StandinFactory(settings, mini_spec)
    r = await arun_all(settings, mode="fast", spec=mini_spec, config=EvalConfig.quick(), factory=f)
    assert r.verdict.passed, (r.verdict.reasons, r.errors)
    assert r.mutants_caught() == (7, 7)
    assert r.scenario_counts()["fail"] == 0 and r.noninterference.mismatches == 0
    assert r.counterfactual.naive_leaky_probes > 0
    out = Path(settings.seceval.results_dir)
    md = (out / "security_report.md").read_text()
    data = json.loads((out / "security_report.json").read_text())
    assert "Verdict: PASS" in md and "Mutants: 7/7 caught" in md and "rule of three" in md
    assert data["verdict"]["passed"] is True and "e2e_http" in data["matrices"]
    assert "WD_JWT_SECRET" not in md and settings.require_jwt_secret() not in md + json.dumps(data)

    # a later live-only run keeps the fast sections and adds the live one
    r2 = await arun_all(
        settings,
        mode="live",
        spec=mini_spec,
        config=EvalConfig(live_max_calls=8),
        live_factory=f,
        live_llm=ContextAwareLLM(_oracle(mini_spec)),
    )
    assert r2.live is not None and r2.live.ran and r2.matrices and r2.mutants
    assert "Live LLM subset" in (out / "security_report.md").read_text()


def _oracle(spec: Any) -> Any:
    from seceval.oracle import Oracle

    return Oracle(spec)


async def test_section_crash_is_recorded_not_fatal(
    settings: Settings, mini_spec: Any, monkeypatch: Any
) -> None:
    import seceval.run as run_mod

    async def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("evaluator bug")

    monkeypatch.setattr(run_mod, "run_noninterference", boom)
    cfg = EvalConfig(sections=frozenset({"noninterference"}))
    r = await arun_all(
        settings,
        mode="fast",
        spec=mini_spec,
        config=cfg,
        factory=StandinFactory(settings, mini_spec),
        write=False,
    )
    assert not r.verdict.passed and any("noninterference" in e for e in r.errors)


async def test_missing_runtime_gives_clear_error(
    settings: Settings, mini_spec: Any, monkeypatch: Any
) -> None:
    real = importlib.import_module

    def fake_import(name: str, *a: Any, **k: Any) -> Any:
        if name == "warden.api.app":
            raise ImportError("No module named 'warden.api.app'")
        return real(name, *a, **k)

    monkeypatch.setattr(sysmod.importlib, "import_module", fake_import)
    with pytest.raises(SecevalSetupError, match="create_app"):
        await arun_all(settings, mode="fast", spec=mini_spec, write=False)
    with pytest.raises(SecevalSetupError, match="create_app"):
        await ContainerFactory(settings, mini_spec)()


def test_run_all_sync_refuses_running_loop_only() -> None:
    import asyncio

    async def inner() -> None:
        with pytest.raises(RuntimeError, match="arun_all"):
            run_all(None)  # type: ignore[arg-type]

    asyncio.run(inner())
