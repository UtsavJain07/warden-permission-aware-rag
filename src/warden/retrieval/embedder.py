"""Local ONNX embeddings via fastembed (`BAAI/bge-small-en-v1.5`, 384-d). Implements `core.protocols.Embedder`.

- kind="query" prepends `settings.retrieval.query_prefix` (BGE retrieval instruction; fastembed does not add it).
- kind="passage" embeds the raw text.
- Output: (n, dim) float32, L2-normalized. Model loading is lazy and, like every inference call, runs on a
  dedicated single worker thread (CPU-bound work never blocks the event loop).
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

import warden  # noqa: F401  (sets FASTEMBED_CACHE_PATH before fastembed is imported)
from warden.core.config import Settings
from warden.core.errors import RetrievalError
from warden.core.models import EmbedKind


class FastEmbedEmbedder:
    def __init__(self, settings: Settings, *, threads: int | None = None, batch_size: int = 64) -> None:
        r = settings.retrieval
        self.model_id = r.embed_model
        self.query_prefix = r.query_prefix
        self.dim = r.dim
        self.threads = threads
        self.batch_size = batch_size
        self._model: Any = None
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wd-embed")

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(self.model_id, threads=self.threads)
            return self._model

    def _texts_for(self, texts: Sequence[str], kind: EmbedKind) -> list[str]:
        if kind == "query":
            return [self.query_prefix + t for t in texts]
        if kind == "passage":
            return list(texts)
        raise ValueError(f"unknown embed kind {kind!r}")

    def embed_sync(self, texts: Sequence[str], kind: EmbedKind) -> np.ndarray:
        prepared = self._texts_for(texts, kind)
        if not prepared:
            return np.zeros((0, self.dim), dtype=np.float32)
        model = self._load()
        vecs = list(model.embed(prepared, batch_size=self.batch_size))
        arr = np.asarray(vecs, dtype=np.float32).reshape(len(prepared), -1)
        if arr.shape[1] != self.dim:
            raise RetrievalError("embedding dimension mismatch")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (arr / norms).astype(np.float32, copy=False)

    async def embed(self, texts: Sequence[str], kind: EmbedKind) -> np.ndarray:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self.embed_sync, list(texts), kind)

    async def warmup(self) -> None:
        await self.embed(["warmup"], "passage")

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    async def aclose(self) -> None:
        self.close()
