from __future__ import annotations

from pathlib import Path

import pytest

from warden.core.models import CorpusSpec
from warden.core.spec import load_spec

ROOT = Path(__file__).resolve().parents[2]
REAL_SPEC = ROOT / "data" / "corpus" / "spec.yaml"
REAL_DOCS = ROOT / "data" / "corpus" / "docs"


@pytest.fixture(scope="session")
def real_spec() -> CorpusSpec:
    return load_spec(REAL_SPEC)


@pytest.fixture
def spec_copy(real_spec: CorpusSpec) -> CorpusSpec:
    """A deep copy safe to mutate in a test."""
    return real_spec.model_copy(deep=True)
