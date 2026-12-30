"""Configuration for text cleaning, intelligent chunking, embeddings, and vector storage."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from src.rag_pipeline.exceptions import RAGPipelineError

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class RAGPipelineConfig:
    """Immutable configuration for Stage B-D RAG ingestion and retrieval."""

    project_root: Path = _PROJECT_ROOT
    vector_store_dir: Path = _PROJECT_ROOT / "vector_store"
    logs_dir: Path = _PROJECT_ROOT / "logs"
    chunk_size: int = 450
    chunk_overlap: int = 90
    min_chunk_size: int = 60
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 32
    normalize_embeddings: bool = True
    remove_repeated_headers: bool = True
    enable_hybrid_search: bool = True
    enable_reranker: bool = True
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    min_relevance_score: float = 0.08
    enable_parent_context: bool = True
    enable_faithfulness_guardrail: bool = True
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise RAGPipelineError("chunk_size must be greater than 0.")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise RAGPipelineError(
                "chunk_overlap must be >= 0 and strictly less than chunk_size."
            )
        if self.min_chunk_size < 0 or self.min_chunk_size > self.chunk_size:
            raise RAGPipelineError(
                "min_chunk_size must be between 0 and chunk_size."
            )
        if self.embedding_batch_size <= 0:
            raise RAGPipelineError("embedding_batch_size must be greater than 0.")

    @classmethod
    def from_env(cls) -> RAGPipelineConfig:
        """Build pipeline configuration from environment variables."""
        project_root = Path(
            os.getenv("RAG_PROJECT_ROOT", str(_PROJECT_ROOT))
        ).resolve()
        vector_store_dir = Path(
            os.getenv("RAG_VECTOR_STORE_DIR", str(project_root / "vector_store"))
        ).resolve()
        logs_dir = Path(
            os.getenv("RAG_LOGS_DIR", str(project_root / "logs"))
        ).resolve()
        chunk_size = int(os.getenv("RAG_CHUNK_SIZE", "450"))
        chunk_overlap = int(os.getenv("RAG_CHUNK_OVERLAP", "90"))
        min_chunk_size = int(os.getenv("RAG_MIN_CHUNK_SIZE", "60"))
        embedding_model = (
            os.getenv("RAG_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip()
            or "BAAI/bge-small-en-v1.5"
        )
        embedding_batch_size = int(os.getenv("RAG_EMBEDDING_BATCH_SIZE", "32"))
        normalize_embeddings = os.getenv(
            "RAG_NORMALIZE_EMBEDDINGS", "true"
        ).strip().lower() not in {"0", "false", "no", "off"}
        remove_repeated_headers = os.getenv(
            "RAG_REMOVE_REPEATED_HEADERS", "true"
        ).strip().lower() not in {"0", "false", "no", "off"}
        enable_hybrid_search = os.getenv(
            "RAG_ENABLE_HYBRID_SEARCH", "true"
        ).strip().lower() not in {"0", "false", "no", "off"}
        enable_reranker = os.getenv(
            "RAG_ENABLE_RERANKER", "true"
        ).strip().lower() not in {"0", "false", "no", "off"}
        reranker_model = (
            os.getenv("RAG_RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2").strip()
            or "Xenova/ms-marco-MiniLM-L-6-v2"
        )
        min_relevance_score = float(os.getenv("RAG_MIN_RELEVANCE_SCORE", "0.08"))
        enable_parent_context = os.getenv(
            "RAG_ENABLE_PARENT_CONTEXT", "true"
        ).strip().lower() not in {"0", "false", "no", "off"}
        enable_faithfulness_guardrail = os.getenv(
            "RAG_ENABLE_FAITHFULNESS_GUARDRAIL", "true"
        ).strip().lower() not in {"0", "false", "no", "off"}
        log_level = os.getenv("RAG_LOG_LEVEL", "INFO").upper()

        return cls(
            project_root=project_root,
            vector_store_dir=vector_store_dir,
            logs_dir=logs_dir,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            min_chunk_size=min_chunk_size,
            embedding_model=embedding_model,
            embedding_batch_size=embedding_batch_size,
            normalize_embeddings=normalize_embeddings,
            remove_repeated_headers=remove_repeated_headers,
            enable_hybrid_search=enable_hybrid_search,
            enable_reranker=enable_reranker,
            reranker_model=reranker_model,
            min_relevance_score=min_relevance_score,
            enable_parent_context=enable_parent_context,
            enable_faithfulness_guardrail=enable_faithfulness_guardrail,
            log_level=log_level,
        )
