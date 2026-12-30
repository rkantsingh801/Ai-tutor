"""Stage B-D RAG Pipeline: Text Cleaning, Intelligent Chunking, Embeddings & Vector Storage."""

from src.rag_pipeline.character_engine import (
    CharacterManager,
    CharacterProfile,
    estimate_visemes_from_text,
    extract_face_rig,
    extract_viseme_timeline_from_wav,
)
from src.rag_pipeline.chunker import IntelligentChunker
from src.rag_pipeline.cleaner import TextCleaner
from src.rag_pipeline.config import RAGPipelineConfig
from src.rag_pipeline.embedder import EmbeddingBackend, EmbeddingGenerator, FastEmbedBackend
from src.rag_pipeline.exceptions import (
    ChunkingError,
    CleaningError,
    EmbeddingError,
    RAGPipelineError,
    ValidationError,
    VectorStoreError,
)
from src.rag_pipeline.llamaindex_retriever import (
    LlamaIndexEmbeddingAdapter,
    LlamaIndexRAGService,
    LocalFaissLlamaRetriever,
    resolve_store_dir,
)
from src.rag_pipeline.model_registry import (
    DetectedModel,
    ModelRegistry,
    load_gemini_api_key,
    mask_api_key,
)
from src.rag_pipeline.models import (
    CleanedDocument,
    DocumentMetadata,
    DocumentPage,
    ExtractedDocument,
    IngestionReport,
    SearchResult,
    TextChunk,
)
from src.rag_pipeline.pipeline import RAGIngestionPipeline
from src.rag_pipeline.ragas_evaluator import (
    ClaimVerification,
    RagasEvaluationReport,
    RagasEvaluator,
)
from src.rag_pipeline.vector_store import LocalVectorStore
from src.rag_pipeline.voice_engine import VoiceSynthesisResult, VoiceSynthesisService

__all__ = [
    "CharacterManager",
    "CharacterProfile",
    "ChunkingError",
    "ClaimVerification",
    "CleanedDocument",
    "CleaningError",
    "DetectedModel",
    "DocumentMetadata",
    "DocumentPage",
    "EmbeddingBackend",
    "EmbeddingError",
    "EmbeddingGenerator",
    "ExtractedDocument",
    "FastEmbedBackend",
    "IngestionReport",
    "IntelligentChunker",
    "LlamaIndexEmbeddingAdapter",
    "LlamaIndexRAGService",
    "LocalFaissLlamaRetriever",
    "LocalVectorStore",
    "ModelRegistry",
    "RAGIngestionPipeline",
    "RAGPipelineConfig",
    "RAGPipelineError",
    "RagasEvaluationReport",
    "RagasEvaluator",
    "SearchResult",
    "TextChunk",
    "TextCleaner",
    "ValidationError",
    "VectorStoreError",
    "VoiceSynthesisResult",
    "VoiceSynthesisService",
    "load_gemini_api_key",
    "mask_api_key",
    "resolve_store_dir",
]
