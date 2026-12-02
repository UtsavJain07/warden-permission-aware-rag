from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from warden.core.protocols import Registry
from warden.registry.sqlite_registry import SqliteRegistry
from warden.testing.fakes import InMemoryRegistry


@pytest.fixture(params=["memory", "sqlite"])
async def registry(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[Registry]:
    """The SAME behavioural tests run against the in-memory fake and the real SQLite registry."""
    reg: Registry = (
        InMemoryRegistry() if request.param == "memory" else SqliteRegistry(tmp_path / "reg.sqlite")
    )
    await reg.init()
    yield reg
    await reg.aclose()


@pytest.fixture
async def sqlite_registry(tmp_path: Path) -> AsyncIterator[SqliteRegistry]:
    reg = SqliteRegistry(tmp_path / "registry.sqlite")
    await reg.init()
    yield reg
    await reg.aclose()
