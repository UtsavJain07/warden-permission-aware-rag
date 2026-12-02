"""LLM test fixtures.

`settings` is overridden so unit tests use DUMMY provider keys (env beats .env): request headers asserted or shown
in a failing test can never contain a real API key. Live tests build their own settings (real keys from .env).
"""

from __future__ import annotations

import pytest

from tests.llm.helpers import fake_key_settings
from warden.core.config import Settings


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    return fake_key_settings(monkeypatch)


@pytest.fixture
def make_settings(monkeypatch: pytest.MonkeyPatch):
    """Factory: test settings (dummy keys) with config overrides."""

    def _make(overrides: dict | None = None) -> Settings:
        return fake_key_settings(monkeypatch, overrides)

    return _make


def pytest_terminal_summary(terminalreporter) -> None:  # noqa: ANN001
    from tests.llm import live_budget

    if live_budget.used():
        terminalreporter.write_line(
            f"live LLM calls used this session: {live_budget.used()}/{live_budget.MAX_LIVE_CALLS}"
        )
