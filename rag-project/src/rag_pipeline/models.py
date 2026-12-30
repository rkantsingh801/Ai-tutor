"""Typed data models for Stage B-D RAG ingestion, chunking, and retrieval."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.rag_pipeline.exceptions import ValidationError


@dataclass(frozen=True)
class DocumentPage:
    """Single extracted page or section from Stage A."""

    page_number: int
    text: str


@dataclass(frozen=True)
class DocumentMetadata:
    """Document-level metadata accompanying extracted pages."""

    total_pages: int
    created_date: str
    source: str
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata fields into a flat JSON-safe dictionary."""
        data = {
            "total_pages": self.total_pages,
            "created_date": self.created_date,
            "source": self.source,
        }
        data.update(self.extra)
        return data


@dataclass(frozen=True)
class ExtractedDocument:
    """Validated Stage A output document ready for cleaning and chunking."""

    document_id: str
    file_name: str
    file_type: str
    pages: tuple[DocumentPage, ...]
    metadata: DocumentMetadata

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ExtractedDocument:
        """Validate and parse an extracted document JSON dictionary."""
        if not isinstance(payload, dict):
            raise ValidationError("Document payload must be a JSON object.")

        doc_id = str(payload.get("document_id", "")).strip()
        file_name = str(payload.get("file_name", "")).strip()
        file_type = str(payload.get("file_type", "")).strip().lower()

        if not doc_id:
            raise ValidationError("Missing required field 'document_id'.")
        if not file_name:
            raise ValidationError("Missing required field 'file_name'.")
        if not file_type:
            raise ValidationError("Missing required field 'file_type'.")

        raw_pages = payload.get("pages")
        if not isinstance(raw_pages, list):
            raise ValidationError("Field 'pages' must be a list of page objects.")

        parsed_pages: list[DocumentPage] = []
        for idx, item in enumerate(raw_pages, start=1):
            if not isinstance(item, dict):
                raise ValidationError(f"Page entry at index {idx - 1} must be an object.")
            page_num = item.get("page_number", idx)
            if not isinstance(page_num, int) or isinstance(page_num, bool) or page_num <= 0:
                raise ValidationError(
                    f"Invalid page_number '{page_num}' in document '{doc_id}'."
                )
            text = item.get("text")
            if text is None:
                text = ""
            elif not isinstance(text, str):
                text = str(text)
            parsed_pages.append(DocumentPage(page_number=page_num, text=text))

        raw_meta = payload.get("metadata") or {}
        if not isinstance(raw_meta, dict):
            raise ValidationError("Field 'metadata' must be a JSON object.")

        total_pages = raw_meta.get("total_pages", len(parsed_pages))
        if not isinstance(total_pages, int) or isinstance(total_pages, bool):
            total_pages = len(parsed_pages)
        created_date = str(raw_meta.get("created_date", "")).strip()
        source = str(raw_meta.get("source", "upload")).strip() or "upload"
        extra = {
            k: v
            for k, v in raw_meta.items()
            if k not in {"total_pages", "created_date", "source"}
        }

        return cls(
            document_id=doc_id,
            file_name=file_name,
            file_type=file_type,
            pages=tuple(parsed_pages),
            metadata=DocumentMetadata(
                total_pages=total_pages,
                created_date=created_date,
                source=source,
                extra=extra,
            ),
        )

    @classmethod
    def from_json_file(cls, path: Path) -> ExtractedDocument:
        """Load and validate an ExtractedDocument from a JSON file."""
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValidationError(
                f"Failed to read extracted JSON '{path}': {exc}"
            ) from exc
        return cls.from_dict(raw)


@dataclass(frozen=True)
class CleanedDocument:
    """Document after text cleaning and cross-page boilerplate removal."""

    document_id: str
    file_name: str
    file_type: str
    pages: tuple[DocumentPage, ...]
    metadata: DocumentMetadata
    original_char_count: int
    cleaned_char_count: int


@dataclass(frozen=True)
class TextChunk:
    """A semantically coherent text chunk prepared for embedding and storage."""

    chunk_id: str
    document_id: str
    chunk_index: int
    text: str
    page_numbers: tuple[int, ...]
    char_count: int
    word_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize chunk to a dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class SearchResult:
    """Single similarity search hit returned from the local vector store."""

    chunk_id: str
    document_id: str
    score: float
    text: str
    page_numbers: tuple[int, ...]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize search result to a JSON-friendly dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "score": round(float(self.score), 6),
            "text": self.text,
            "page_numbers": list(self.page_numbers),
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class IngestionReport:
    """Structured summary produced after ingesting a document into the vector store."""

    document_id: str
    file_name: str
    pages_processed: int
    original_char_count: int
    cleaned_char_count: int
    chunks_created: int
    chunks_stored: int
    embedding_dimension: int
    processing_time_seconds: float
    status: str = "success"
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-safe dictionary."""
        return asdict(self)
