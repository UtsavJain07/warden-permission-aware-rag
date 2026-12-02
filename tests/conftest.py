"""Shared fixtures (frozen). Packages add fixtures in their own tests/<pkg>/conftest.py."""

from __future__ import annotations

import os
import socket
import uuid
from pathlib import Path

import pytest

import warden  # noqa: F401  (sets model cache env vars)

# Tests never depend on real secrets: provide dummy >=32-char values when .env/env lacks them.
for _k in ("WD_JWT_SECRET", "WD_AUDIT_KEY", "WD_FP_KEY", "WD_OPS_TOKEN"):
    os.environ.setdefault(_k, f"test-{_k.lower()}-" + "x" * 40)

from warden.core.config import Settings, load_settings  # noqa: E402
from warden.core.models import CorpusSpec  # noqa: E402
from warden.core.spec import load_spec  # noqa: E402
from warden.testing.world import FakeWorld, build_fake_world  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MINI_SPEC = ROOT / "tests" / "fixtures" / "mini_spec.yaml"


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


QDRANT_UP = _port_open(6343)
REDIS_UP = _port_open(6389)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if QDRANT_UP and REDIS_UP:
        return
    skip = pytest.mark.skip(reason="docker services down (qdrant :6343 / redis :6389) — run `make up`")
    for it in items:
        if "integration" in it.keywords:
            it.add_marker(skip)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Test-profile settings with every file path inside tmp_path and unique Qdrant collection names."""
    run = uuid.uuid4().hex[:8]
    return load_settings(
        "test",
        config_dir=ROOT / "config",
        overrides={
            "registry": {
                "path": str(tmp_path / "registry.sqlite"),
                "directory_path": str(tmp_path / "directory.sqlite"),
            },
            "audit": {
                "path": str(tmp_path / "audit.sqlite"),
                "checkpoint_path": str(tmp_path / "audit_ckpt.jsonl"),
            },
            "retrieval": {
                "pooled_collection": f"test_{run}_pooled",
                "silo_collection_prefix": f"test_{run}_silo",
            },
            "cache": {"namespace": f"test{run}"},
            "corpus": {"docs_dir": str(tmp_path / "docs")},
            "seceval": {"results_dir": str(tmp_path / "results")},
        },
    )


@pytest.fixture(scope="session")
def mini_spec() -> CorpusSpec:
    return load_spec(MINI_SPEC)


@pytest.fixture
async def world(mini_spec: CorpusSpec) -> FakeWorld:
    return await build_fake_world(mini_spec)
