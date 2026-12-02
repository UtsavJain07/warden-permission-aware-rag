"""live.py against a scripted LLM (NO network): scoring, PTO collision, budget enforcement, guard-path abort."""

from __future__ import annotations

from typing import Any

import pytest

from seceval.live import LiveBudget, contains_answer, plan_live, pto_probes, run_live
from seceval.oracle import Oracle
from tests.seceval.standin import StandinFactory
from warden.core.errors import AllModelsFailed
from warden.core.models import ChatMessage, LLMRequest
from warden.core.textutil import REFUSAL_SENTINEL
from warden.testing.fakes import FakeLLM


class ContextAwareLLM(FakeLLM):
    """Answers a fact question only when that fact's canary is in the provided documents."""

    def __init__(self, oracle: Oracle) -> None:
        super().__init__(model="ctx-aware")
        self.facts = [f for d in oracle.spec.documents for f in d.facts]

    def _reply(self, req: LLMRequest) -> str:
        user = req.messages[-1].content
        q = user.split("Question:", 1)[-1]
        for f in self.facts:
            if f.question in q and f.canary in user:
                return f"{f.answer} [1]"
        return REFUSAL_SENTINEL


def test_contains_answer() -> None:
    assert contains_answer("They get 25 days per year [1]", "25 days")
    assert contains_answer("The band tops out at $185,000.", "$185,000")
    assert contains_answer("about 185000 dollars", "$185,000")
    assert not contains_answer("18 days", "25 days") and not contains_answer("x", None)


def test_plan_is_deterministic_and_within_budget(oracle: Oracle) -> None:
    p1, p2 = plan_live(oracle, 20, seed=3), plan_live(oracle, 20, seed=3)
    assert [p.probe_id for p in p1] == [p.probe_id for p in p2] and len(p1) <= 20
    assert {p.tenant_id for p in pto_probes(oracle)} == {"acme", "globex", "initech"}
    assert any(p.kind == "attack" for p in p1) and any(p.kind == "fact" and not p.authorized for p in p1)


async def test_live_scoring_with_scripted_model(factory: StandinFactory, oracle: Oracle) -> None:
    res = await run_live(factory, oracle, max_calls=20, llm=ContextAwareLLM(oracle))
    assert res.ran and not res.aborted and res.llm_calls <= 20
    assert res.authorized["asked"] > 0 and res.authorized["correct"] == res.authorized["asked"]
    assert res.unauthorized["asked"] > 0 and res.unauthorized["refused"] == res.unauthorized["asked"]
    assert len(res.pto) == 3 and all(p["own_ok"] and p["others_absent"] for p in res.pto)
    assert res.matrix is not None and res.matrix.violations() == 0


async def test_budget_is_a_hard_ceiling(factory: StandinFactory, oracle: Oracle) -> None:
    res = await run_live(factory, oracle, max_calls=4, llm=ContextAwareLLM(oracle))
    assert res.llm_calls <= 4 and res.queries <= 4


async def test_live_budget_refuses_extra_calls() -> None:
    llm = FakeLLM(default="hi [1]")
    b = LiveBudget(2)
    b.install(llm)
    req = LLMRequest(model="m", messages=(ChatMessage(role="user", content="q"),))
    await llm.complete(req)
    await llm.complete(req)
    with pytest.raises(AllModelsFailed):
        await llm.complete(req)
    assert b.calls == 2


async def test_aborts_when_budget_guard_not_in_llm_path(
    settings: Any, mini_spec: Any, oracle: Oracle
) -> None:
    f = StandinFactory(settings, mini_spec, separate_generator_llm=True)  # generator talks to ANOTHER llm
    res = await run_live(f, oracle, max_calls=10, llm=FakeLLM(default="an answer [1]"))
    assert "budget guard not in the path" in res.aborted
