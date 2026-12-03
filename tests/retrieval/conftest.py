from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest
from qdrant_client import AsyncQdrantClient

from tests.registry.helpers import copy_records
from warden.core.config import Settings, load_settings
from warden.core.models import CorpusSpec
from warden.core.protocols import Registry
from warden.registry.sqlite_registry import SqliteRegistry
from warden.retrieval.embedder import FastEmbedEmbedder
from warden.retrieval.qdrant_index import QdrantIndex
from warden.testing.world import FakeWorld

ROOT = Path(__file__).resolve().parents[2]
TENANTS = ("acme", "globex", "initech")


@pytest.fixture(scope="session")
def fastembed() -> Iterator[FastEmbedEmbedder]:
    """One real embedder for the whole session (ONNX model in .cache/fastembed, downloaded if missing)."""
    emb = FastEmbedEmbedder(load_settings("test", config_dir=ROOT / "config"))
    yield emb
    emb.close()


@pytest.fixture(params=["memory", "sqlite"])
async def reg(request: pytest.FixtureRequest, world: FakeWorld, tmp_path: Path) -> AsyncIterator[Registry]:
    """The world's registry contents, in the in-memory fake OR a real SqliteRegistry."""
    if request.param == "memory":
        yield world.registry
        return
    sql = SqliteRegistry(tmp_path / "retrieval.sqlite")
    await copy_records(world.registry, sql, TENANTS)
    yield sql
    await sql.aclose()


@pytest.fixture
async def sql_registry(world: FakeWorld, tmp_path: Path) -> AsyncIterator[SqliteRegistry]:
    sql = SqliteRegistry(tmp_path / "retrieval-int.sqlite")
    await copy_records(world.registry, sql, TENANTS)
    yield sql
    await sql.aclose()


def _assert_test_collections(settings: Settings) -> None:
    # never touch real collections from tests
    assert settings.retrieval.pooled_collection.startswith("test_")
    assert settings.silo_collection("x").startswith("test_")


@pytest.fixture
async def qindex(settings: Settings, mini_spec: CorpusSpec) -> AsyncIterator[QdrantIndex]:
    """A real QdrantIndex on per-test collections (unique names from the settings fixture), dropped afterwards."""
    _assert_test_collections(settings)
    idx = QdrantIndex(settings, mini_spec.tenants)
    await idx.ensure_collections(mini_spec.tenants)
    try:
        yield idx
    finally:
        await idx.drop_collections()
        await idx.aclose()


@pytest.fixture
async def loaded(qindex: QdrantIndex, world: FakeWorld) -> QdrantIndex:
    """qindex + every chunk of the mini spec (FakeEmbedder vectors: deterministic and fast)."""
    for t in TENANTS:
        chunks = [c for c in world.chunks if c.tenant_id == t]
        vecs = await world.embedder.embed([c.embed_text() for c in chunks], "passage")
        assert await qindex.upsert_chunks(t, chunks, vecs) == len(chunks)
    return qindex


@pytest.fixture
async def raw(settings: Settings) -> AsyncIterator[AsyncQdrantClient]:
    """An independent raw client for assertions / tampering."""
    c = AsyncQdrantClient(url=settings.qdrant_url, check_compatibility=False)
    try:
        yield c
    finally:
        await c.close()
