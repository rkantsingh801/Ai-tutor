"""Unit and integration tests for Stage B-D RAG pipeline (cleaning, chunking, embeddings, FAISS/SQLite)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pymupdf as fitz

from src.document_extraction.config import ExtractionConfig
from src.document_extraction.pdf_extractor import PDFExtractor
from src.rag_pipeline import (
    EmbeddingError,
    ExtractedDocument,
    IntelligentChunker,
    LocalVectorStore,
    RAGIngestionPipeline,
    RAGPipelineConfig,
    TextCleaner,
    ValidationError,
)


class _DeterministicKeywordEmbedder:
    """Fast deterministic embedding backend for unit tests (cosine-separable topics)."""

    _TOPICS = (
        ("medical", "hospital", "coverage", "health", "doctor", "treatment"),
        ("travel", "flight", "baggage", "trip", "cancellation", "passport"),
        ("claim", "reimbursement", "invoice", "deductible", "receipt", "submit"),
        ("urdu", "کوریج", "ہسپتال", "بیمہ", "مسافر"),
    )

    def _encode_one(self, text: str) -> np.ndarray:
        lowered = text.lower()
        vec = np.zeros(8, dtype=np.float32)
        for idx, keywords in enumerate(self._TOPICS):
            vec[idx] = sum(1.0 for kw in keywords if kw in lowered)
        # Small deterministic lexical fallback so non-topic texts have non-zero vectors.
        vec[4] = max(0.1, (len(lowered) % 17) / 17.0)
        vec[5] = max(0.1, (sum(ord(c) for c in lowered[:12]) % 13) / 13.0)
        return vec

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        del batch_size
        return np.vstack([self._encode_one(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


class RAGPipelineTests(unittest.TestCase):
    """Tests covering validation, cleaning, chunking, embeddings, and FAISS storage."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.config = RAGPipelineConfig(
            project_root=self.root,
            vector_store_dir=self.root / "vector_store",
            logs_dir=self.root / "logs",
            chunk_size=180,
            chunk_overlap=40,
            min_chunk_size=30,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_validates_input_schema_and_rejects_malformed_payload(self) -> None:
        sample = {
            "document_id": "doc_001",
            "file_name": "insurance_policy.pdf",
            "file_type": "pdf",
            "pages": [
                {"page_number": 1, "text": "Travel insurance provides medical coverage."},
                {"page_number": 2, "text": "Hospitalization expenses are covered."},
            ],
            "metadata": {
                "total_pages": 20,
                "created_date": "2026-12-11",
                "source": "upload",
            },
        }
        doc = ExtractedDocument.from_dict(sample)
        self.assertEqual(doc.document_id, "doc_001")
        self.assertEqual(len(doc.pages), 2)
        self.assertEqual(doc.metadata.total_pages, 20)
        self.assertEqual(doc.metadata.source, "upload")

        with self.assertRaises(ValidationError):
            ExtractedDocument.from_dict({"file_name": "no_id.pdf", "pages": []})

    def test_cleaner_removes_noise_hyphenation_and_repeated_headers(self) -> None:
        doc = ExtractedDocument.from_dict(
            {
                "document_id": "doc_clean",
                "file_name": "policy.pdf",
                "file_type": "pdf",
                "pages": [
                    {
                        "page_number": 1,
                        "text": "\ufeffACME INSURANCE HEADER\nPage 1 of 3\nHospi-\ntalization   coverage\u200b applies.\nکتابیں",
                    },
                    {
                        "page_number": 2,
                        "text": "ACME INSURANCE HEADER\n- 2 -\nClaim reimbursement takes five business days.",
                    },
                    {
                        "page_number": 3,
                        "text": "ACME INSURANCE HEADER\n   \n",
                    },
                ],
                "metadata": {"total_pages": 3, "created_date": "2026-12-11", "source": "upload"},
            }
        )
        cleaned = TextCleaner(remove_repeated_headers=True).clean_document(doc)
        self.assertEqual(len(cleaned.pages), 2)
        self.assertIn("Hospitalization coverage applies.", cleaned.pages[0].text)
        self.assertIn("کتابیں", cleaned.pages[0].text)
        self.assertNotIn("Page 1 of 3", cleaned.pages[0].text)
        self.assertNotIn("- 2 -", cleaned.pages[1].text)
        # Cross-page header kept once on page 1 and stripped from pages 2-3.
        self.assertIn("ACME INSURANCE HEADER", cleaned.pages[0].text)
        self.assertNotIn("ACME INSURANCE HEADER", cleaned.pages[1].text)

    def test_intelligent_chunker_preserves_sentences_overlap_and_metadata(self) -> None:
        doc = ExtractedDocument.from_dict(
            {
                "document_id": "doc_chunk",
                "file_name": "handbook.pdf",
                "file_type": "pdf",
                "pages": [
                    {
                        "page_number": 1,
                        "text": (
                            "# Medical Benefits\n\n"
                            "Travel insurance provides emergency medical coverage abroad. "
                            "Hospitalization expenses and ambulance transport are covered up to policy limits. "
                            "Pre-existing conditions require prior approval from the underwriting team."
                        ),
                    }
                ],
                "metadata": {"total_pages": 1, "created_date": "2026-12-11", "source": "upload"},
            }
        )
        cleaned = TextCleaner().clean_document(doc)
        chunks = IntelligentChunker(chunk_size=180, chunk_overlap=45, min_chunk_size=30).chunk_document(cleaned)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0].metadata["section_heading"], "Medical Benefits")
        self.assertEqual(chunks[0].page_numbers, (1,))
        self.assertTrue(all(len(c.text) <= 210 for c in chunks))
        # Ensure overlap preserves continuity between adjacent chunks.
        tail_words = set(chunks[0].text.split()[-5:])
        head_words = set(chunks[1].text.split()[:8])
        self.assertTrue(bool(tail_words & head_words))

    def test_pipeline_ingests_persists_filters_updates_and_deletes(self) -> None:
        pipeline = RAGIngestionPipeline(
            config=self.config,
            embedding_backend=_DeterministicKeywordEmbedder(),
        )
        try:
            doc1 = {
                "document_id": "doc_001",
                "file_name": "insurance_policy.pdf",
                "file_type": "pdf",
                "pages": [
                    {
                        "page_number": 1,
                        "text": "Travel insurance provides medical coverage for doctor visits and hospital care.",
                    },
                    {
                        "page_number": 2,
                        "text": "Flight cancellation and lost baggage reimbursement require submitting a claim receipt.",
                    },
                ],
                "metadata": {
                    "total_pages": 2,
                    "created_date": "2026-12-11",
                    "source": "upload",
                },
            }
            doc2 = {
                "document_id": "doc_002",
                "file_name": "urdu_guide.docx",
                "file_type": "docx",
                "pages": [
                    {
                        "page_number": 1,
                        "text": "مسافر کے لیے ہسپتال کوریج اور طبی بیمہ شامل ہے۔",
                    }
                ],
                "metadata": {
                    "total_pages": 1,
                    "created_date": "2026-12-11",
                    "source": "data",
                },
            }

            r1 = pipeline.ingest_document(doc1)
            r2 = pipeline.ingest_document(doc2)
            self.assertEqual(r1.status, "success")
            self.assertEqual(r2.status, "success")
            self.assertGreaterEqual(r1.chunks_stored, 2)
            self.assertEqual(pipeline.get_stats()["total_documents"], 2)

            # Search medical topic -> top hit should be page 1 of doc_001.
            medical_hits = pipeline.search("medical hospital coverage", top_k=2)
            self.assertEqual(medical_hits[0].document_id, "doc_001")
            self.assertEqual(medical_hits[0].page_numbers, (1,))

            # Metadata-filtered search -> only docx results.
            docx_hits = pipeline.search(
                "ہسپتال کوریج",
                top_k=3,
                filters={"file_type": "docx"},
            )
            self.assertEqual(len(docx_hits), 1)
            self.assertEqual(docx_hits[0].document_id, "doc_002")

            # Empty query raises EmbeddingError.
            with self.assertRaises(EmbeddingError):
                pipeline.search("   ")

            # Re-ingesting doc_001 updates vectors idempotently without duplicating chunks.
            before_chunks = pipeline.get_stats()["total_chunks"]
            pipeline.ingest_document(doc1)
            self.assertEqual(pipeline.get_stats()["total_chunks"], before_chunks)
        finally:
            pipeline.close()

        # Reopen LocalVectorStore from disk to verify persistence across restarts.
        reopened = RAGIngestionPipeline(
            config=self.config,
            embedding_backend=_DeterministicKeywordEmbedder(),
        )
        try:
            self.assertEqual(reopened.get_stats()["total_documents"], 2)
            hits = reopened.search("claim receipt reimbursement", top_k=1)
            self.assertEqual(hits[0].document_id, "doc_001")
            self.assertEqual(hits[0].page_numbers, (2,))

            removed = reopened.delete_document("doc_001")
            self.assertGreater(removed, 0)
            self.assertEqual(reopened.get_stats()["total_documents"], 1)
        finally:
            reopened.close()

    def test_stage_a_to_stage_b_end_to_end_from_pdf(self) -> None:
        data_dir = self.root / "data"
        data_dir.mkdir()
        pdf_path = data_dir / "travel_policy.pdf"
        doc = fitz.open()
        p1 = doc.new_page()
        p1.insert_text((72, 72), "Travel insurance provides medical coverage during international trips.")
        p2 = doc.new_page()
        p2.insert_text((72, 72), "Submit hospital invoice and receipt for claim reimbursement.")
        doc.save(pdf_path)
        doc.close()

        ext_cfg = ExtractionConfig(
            project_root=self.root,
            data_dir=data_dir,
            logs_dir=self.root / "logs",
        )
        extractor = PDFExtractor(config=ext_cfg)
        extracted_json = extractor.extract_file(pdf_path).to_document_dict(
            document_id="doc_stage_a", source="upload"
        )
        json_file = self.root / "extracted.json"
        json_file.write_text(json.dumps(extracted_json), encoding="utf-8")

        pipeline = RAGIngestionPipeline(
            config=self.config,
            embedding_backend=_DeterministicKeywordEmbedder(),
        )
        try:
            report = pipeline.ingest_json_file(json_file)
            self.assertEqual(report.status, "success")
            self.assertEqual(report.pages_processed, 2)
            hits = pipeline.search("hospital invoice receipt", top_k=1)
            self.assertEqual(hits[0].document_id, "doc_stage_a")
            self.assertEqual(hits[0].page_numbers, (2,))
        finally:
            pipeline.close()


if __name__ == "__main__":
    unittest.main()
