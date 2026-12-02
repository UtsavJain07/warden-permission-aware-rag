from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from warden.core.config import Settings
from warden.core.models import CorpusSpec
from warden.core.spec import load_spec
from warden.corpus.render import render_corpus
from warden.testing.fakes import FakeEmbedder, InMemoryDirectory, InMemoryRegistry, InMemoryVectorIndex

ROOT = Path(__file__).resolve().parents[2]
REAL_SPEC = ROOT / "data" / "corpus" / "spec.yaml"
REAL_DOCS = ROOT / "data" / "corpus" / "docs"


@pytest.fixture(scope="session")
def real_spec() -> CorpusSpec:
    return load_spec(REAL_SPEC)


@pytest.fixture
def spec(real_spec: CorpusSpec) -> CorpusSpec:
    return real_spec.model_copy(deep=True)


@dataclass
class Stack:
    directory: InMemoryDirectory
    registry: InMemoryRegistry
    index: InMemoryVectorIndex
    embedder: FakeEmbedder

    def kwargs(self) -> dict:
        return {
            "directory": self.directory,
            "registry": self.registry,
            "index": self.index,
            "embedder": self.embedder,
        }


@pytest.fixture
def stack() -> Stack:
    return Stack(InMemoryDirectory(), InMemoryRegistry(), InMemoryVectorIndex(), FakeEmbedder())


@pytest.fixture
async def rendered(settings: Settings, spec: CorpusSpec) -> CorpusSpec:
    """The real spec rendered (template mode) into the per-test tmp docs dir."""
    await render_corpus(settings, spec)
    return spec
