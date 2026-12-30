"""End-to-end orchestrator and CLI for Stage B-D RAG ingestion and search."""

from __future__ import annotations

import argparse
import json
import logging
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from src.rag_pipeline.chunker import IntelligentChunker
from src.rag_pipeline.cleaner import TextCleaner
from src.rag_pipeline.config import RAGPipelineConfig
from src.rag_pipeline.embedder import EmbeddingBackend, EmbeddingGenerator
from src.rag_pipeline.models import ExtractedDocument, IngestionReport, SearchResult
from src.rag_pipeline.vector_store import LocalVectorStore


def _configure_pipeline_logger(logs_dir: Path, level: str = "INFO") -> logging.Logger:
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("rag_pipeline")
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console = logging.StreamHandler()
    console.setLevel(numeric_level)
    console.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        filename=logs_dir / "rag_pipeline.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(formatter)

    logger.addHandler(console)
    logger.addHandler(file_handler)
    logger.propagate = False
    return logger


class RAGIngestionPipeline:
    """Orchestrates Text Cleaning -> Intelligent Chunking -> Embeddings -> Vector DB."""

    def __init__(
        self,
        config: RAGPipelineConfig | None = None,
        logger: logging.Logger | None = None,
        embedding_backend: EmbeddingBackend | None = None,
    ) -> None:
        self._config = config or RAGPipelineConfig.from_env()
        self._logger = logger or _configure_pipeline_logger(
            logs_dir=self._config.logs_dir,
            level=self._config.log_level,
        )
        self._cleaner = TextCleaner(
            remove_repeated_headers=self._config.remove_repeated_headers
        )
        self._chunker = IntelligentChunker(
            chunk_size=self._config.chunk_size,
            chunk_overlap=self._config.chunk_overlap,
            min_chunk_size=self._config.min_chunk_size,
        )
        self._embedder = EmbeddingGenerator(
            model_name=self._config.embedding_model,
            batch_size=self._config.embedding_batch_size,
            normalize=self._config.normalize_embeddings,
            backend=embedding_backend,
        )
        self._vector_store = LocalVectorStore(self._config.vector_store_dir)

    @property
    def config(self) -> RAGPipelineConfig:
        """Return the active RAGPipelineConfig instance."""
        return self._config

    @property
    def vector_store(self) -> LocalVectorStore:
        """Return the underlying LocalVectorStore instance."""
        return self._vector_store

    def ingest_document(
        self, payload: ExtractedDocument | dict[str, Any]
    ) -> IngestionReport:
        """Clean, chunk, embed, and store a single extracted document."""
        start = time.perf_counter()
        document = (
            payload
            if isinstance(payload, ExtractedDocument)
            else ExtractedDocument.from_dict(payload)
        )

        cleaned = self._cleaner.clean_document(document)
        chunks = self._chunker.chunk_document(cleaned)
        if not chunks:
            self._vector_store.delete_document(document.document_id)
            elapsed = time.perf_counter() - start
            self._logger.warning(
                "Document '%s' (%s) produced 0 non-empty chunks after cleaning.",
                document.document_id,
                document.file_name,
            )
            return IngestionReport(
                document_id=document.document_id,
                file_name=document.file_name,
                pages_processed=len(cleaned.pages),
                original_char_count=cleaned.original_char_count,
                cleaned_char_count=cleaned.cleaned_char_count,
                chunks_created=0,
                chunks_stored=0,
                embedding_dimension=0,
                processing_time_seconds=round(elapsed, 4),
                status="empty",
            )

        embeddings = self._embedder.embed_chunks(chunks)
        stored = self._vector_store.upsert_document(cleaned, chunks, embeddings)
        elapsed = time.perf_counter() - start

        self._logger.info(
            "Ingested '%s' (%s): %d page(s) -> %d chunk(s), dim=%d in %.3fs.",
            document.document_id,
            document.file_name,
            len(cleaned.pages),
            stored,
            int(embeddings.shape[1]),
            elapsed,
        )
        return IngestionReport(
            document_id=document.document_id,
            file_name=document.file_name,
            pages_processed=len(cleaned.pages),
            original_char_count=cleaned.original_char_count,
            cleaned_char_count=cleaned.cleaned_char_count,
            chunks_created=len(chunks),
            chunks_stored=stored,
            embedding_dimension=int(embeddings.shape[1]),
            processing_time_seconds=round(elapsed, 4),
            status="success",
        )

    def ingest_json_file(self, json_path: Path) -> IngestionReport:
        """Load an extracted JSON document from disk and ingest it."""
        doc = ExtractedDocument.from_json_file(Path(json_path))
        return self.ingest_document(doc)

    def ingest_directory(self, json_dir: Path) -> list[IngestionReport]:
        """Ingest all extracted *.json files inside a directory."""
        directory = Path(json_dir).resolve()
        reports: list[IngestionReport] = []
        for path in sorted(directory.glob("*.json")):
            if path.name.startswith("report_"):
                continue
            reports.append(self.ingest_json_file(path))
        return reports

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        *,
        hybrid: bool | None = None,
        candidate_k: int | None = None,
    ) -> list[SearchResult]:
        """Embed a natural-language query and retrieve top_k matching chunks."""
        query_vec = self._embedder.embed_query(query)
        use_hybrid = self._config.enable_hybrid_search if hybrid is None else hybrid
        if use_hybrid:
            return self._vector_store.hybrid_search(
                query,
                query_vec,
                top_k=top_k,
                filters=filters,
                candidate_k=candidate_k or max(top_k * 4, 20),
            )
        return self._vector_store.search(query_vec, top_k=top_k, filters=filters)

    def delete_document(self, document_id: str) -> int:
        """Remove a document and its vectors from the local vector store."""
        return self._vector_store.delete_document(document_id)

    def get_stats(self) -> dict[str, Any]:
        """Return vector store statistics."""
        return self._vector_store.get_stats()

    def close(self) -> None:
        """Release underlying vector store resources."""
        self._vector_store.close()


def main() -> None:
    """CLI entry point for ingesting extracted JSON documents and querying FAISS."""
    parser = argparse.ArgumentParser(
        description="Stage B-D RAG Pipeline: Clean, Chunk, Embed, and Store."
    )
    parser.add_argument("--ingest", type=Path, help="Path to an extracted JSON file or directory.")
    parser.add_argument("--query", type=str, help="Natural language search query.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results to return.")
    parser.add_argument("--stats", action="store_true", help="Print vector store statistics.")
    args = parser.parse_args()

    pipeline = RAGIngestionPipeline()
    try:
        if args.ingest:
            target = args.ingest.resolve()
            if target.is_dir():
                reports = pipeline.ingest_directory(target)
                print(json.dumps([r.to_dict() for r in reports], indent=2))
            else:
                report = pipeline.ingest_json_file(target)
                print(json.dumps(report.to_dict(), indent=2))
        if args.query:
            hits = pipeline.search(args.query, top_k=args.top_k)
            print(json.dumps([h.to_dict() for h in hits], indent=2, ensure_ascii=False))
        if args.stats or (not args.ingest and not args.query):
            print(json.dumps(pipeline.get_stats(), indent=2))
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
