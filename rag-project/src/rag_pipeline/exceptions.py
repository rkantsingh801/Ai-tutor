"""Custom exceptions for the RAG ingestion, embedding, and vector store pipeline."""


class RAGPipelineError(Exception):
    """Base exception for all Stage B-D RAG pipeline errors."""


class ValidationError(RAGPipelineError):
    """Raised when an input document payload fails schema validation."""


class CleaningError(RAGPipelineError):
    """Raised when text cleaning encounters an unrecoverable error."""


class ChunkingError(RAGPipelineError):
    """Raised when chunking configuration or execution fails."""


class EmbeddingError(RAGPipelineError):
    """Raised when embedding generation fails or receives invalid input."""


class VectorStoreError(RAGPipelineError):
    """Raised when local FAISS/SQLite vector storage operations fail."""
