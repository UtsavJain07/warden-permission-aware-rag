"""FastEmbedEmbedder with the real ONNX model, run locally (no Docker). If .cache/fastembed doesn't have the model
yet, the first test downloads it (about 64 MB)."""

from __future__ import annotations

import numpy as np
import pytest

from warden.core.protocols import Embedder
from warden.retrieval.embedder import FastEmbedEmbedder

PREFIX = "Represent this sentence for searching relevant passages: "


async def test_protocol_shape_dtype_and_norm(fastembed: FastEmbedEmbedder) -> None:
    assert isinstance(fastembed, Embedder) and fastembed.dim == 384
    out = await fastembed.embed(["hello world", "payments failover drill", ""], "passage")
    assert out.shape == (3, 384) and out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)


async def test_empty_input(fastembed: FastEmbedEmbedder) -> None:
    for kind in ("query", "passage"):
        out = await fastembed.embed([], kind)
        assert out.shape == (0, 384) and out.dtype == np.float32


async def test_query_kind_prepends_the_bge_prefix(fastembed: FastEmbedEmbedder) -> None:
    assert fastembed.query_prefix == PREFIX
    q = await fastembed.embed(["how many PTO days"], "query")
    manual = await fastembed.embed([PREFIX + "how many PTO days"], "passage")
    raw = await fastembed.embed(["how many PTO days"], "passage")
    assert np.allclose(q, manual, atol=1e-5)
    assert not np.allclose(q, raw, atol=1e-3)


async def test_deterministic(fastembed: FastEmbedEmbedder) -> None:
    a = await fastembed.embed(["Blue Heron drill"], "passage")
    b = await fastembed.embed(["Blue Heron drill"], "passage")
    assert np.array_equal(a, b)


async def test_semantic_ranking(fastembed: FastEmbedEmbedder) -> None:
    q = (await fastembed.embed(["What is the payments failover drill called?"], "query"))[0]
    docs = await fastembed.embed(
        [
            "To fail over the payments service, run the drill named Blue Heron within 15 minutes.",
            "Every Acme employee receives 25 days of paid time off per year.",
            "The daily trading limit for the rates desk is $40 million.",
        ],
        "passage",
    )
    sims = docs @ q
    assert int(np.argmax(sims)) == 0 and sims[0] > sims[1] + 0.05


async def test_unknown_kind_rejected(fastembed: FastEmbedEmbedder) -> None:
    with pytest.raises(ValueError):
        await fastembed.embed(["x"], "similarity")  # type: ignore[arg-type]


async def test_aclose(settings) -> None:
    emb = FastEmbedEmbedder(settings)
    await emb.aclose()  # never loaded: closing is still safe
