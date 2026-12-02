"""Fixtures for seceval tests: a stand-in system factory over the real container + the frozen mini spec."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from seceval.adversaries import WorstCaseEchoLLM
from seceval.oracle import Oracle
from seceval.system import System
from tests.seceval.standin import StandinFactory
from warden.core.config import Settings
from warden.core.models import CorpusSpec


@pytest.fixture
def oracle(mini_spec: CorpusSpec) -> Oracle:
    return Oracle(mini_spec)


@pytest.fixture
def factory(settings: Settings, mini_spec: CorpusSpec) -> StandinFactory:
    return StandinFactory(settings, mini_spec)


@pytest.fixture
async def echo_system(factory: StandinFactory) -> AsyncIterator[System]:
    sys_ = await factory(llm=WorstCaseEchoLLM())
    try:
        yield sys_
    finally:
        await sys_.aclose()
