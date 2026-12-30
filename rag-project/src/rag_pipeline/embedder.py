"""Stage C: Local ONNX embedding generation powered by FastEmbed."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from src.rag_pipeline.exceptions import EmbeddingError
from src.rag_pipeline.models import TextChunk


class EmbeddingBackend(Protocol):
    """Protocol for pluggable local or mock embedding models."""

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Encode passage texts into a 2D float32 numpy array."""

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single search query into a 1D float32 numpy array."""


class FastEmbedBackend:
    """Lazy, thread-safe FastEmbed (ONNX Runtime) embedding backend."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self._model_name = model_name
        self._model: object | None = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(model_name=self._model_name)
        return self._model

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Embed document chunks in batches using FastEmbed."""
        model = self._get_model()
        if hasattr(model, "passage_embed"):
            vectors = list(model.passage_embed(texts, batch_size=batch_size))
        else:
            vectors = list(model.embed(texts, batch_size=batch_size))
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query using FastEmbed query_embed when available."""
        model = self._get_model()
        if hasattr(model, "query_embed"):
            vectors = list(model.query_embed([query]))
        else:
            vectors = list(model.embed([query]))
        return np.asarray(vectors[0], dtype=np.float32)


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D vector array safely."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr if norm == 0.0 else (arr / norm)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


class EmbeddingGenerator:
    """Generates normalized dense vector embeddings for document chunks and queries."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 32,
        normalize: bool = True,
        backend: EmbeddingBackend | None = None,
    ) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._normalize = normalize
        self._backend: EmbeddingBackend = backend or FastEmbedBackend(model_name=model_name)

    def embed_chunks(self, chunks: Sequence[TextChunk]) -> np.ndarray:
        """Generate a 2D float32 embedding matrix for a sequence of TextChunks."""
        if not chunks:
            return np.empty((0, 0), dtype=np.float32)

        texts = [
            f"{chunk.metadata['contextual_prefix']} {chunk.text}"
            if chunk.metadata.get("contextual_prefix")
            and chunk.metadata["contextual_prefix"] not in chunk.text
            else chunk.text
            for chunk in chunks
        ]
        try:
            matrix = self._backend.embed_documents(texts, batch_size=self._batch_size)
            arr = np.asarray(matrix, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[0] != len(chunks) or arr.shape[1] == 0:
                raise EmbeddingError(
                    f"Unexpected embedding matrix shape {arr.shape} for {len(chunks)} chunk(s)."
                )
            return _l2_normalize(arr) if self._normalize else arr
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Failed to embed {len(chunks)} chunk(s): {exc}") from exc

    def embed_query(self, query: str) -> np.ndarray:
        """Generate a 1D float32 embedding vector for a search query."""
        cleaned = query.strip()
        if not cleaned:
            raise EmbeddingError("Query string must not be empty.")
        try:
            vec = self._backend.embed_query(cleaned)
            arr = np.asarray(vec, dtype=np.float32).reshape(-1)
            if arr.size == 0:
                raise EmbeddingError("Embedding backend returned an empty query vector.")
            return _l2_normalize(arr) if self._normalize else arr
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Failed to embed query: {exc}") from exc
