"""Tests covering all 10 RAG accuracy upgrades: hybrid FTS5+FAISS, reranker, parent-child, tables, and guardrail."""

from __future__ import annotations

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from typing import Any

import docx
import numpy as np
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import CompletionResponse, CompletionResponseGen, CustomLLM, LLMMetadata
from pydantic import PrivateAttr

from src.document_extraction.config import ExtractionConfig
from src.document_extraction.extractors import extract_word_pages
from src.rag_pipeline.config import RAGPipelineConfig
from src.rag_pipeline.llamaindex_retriever import (
    CrossEncoderReranker,
    LlamaIndexEmbeddingAdapter,
    LlamaIndexRAGService,
    expand_query_variants,
)
from src.rag_pipeline.model_registry import ModelRegistry
from src.rag_pipeline.models import CleanedDocument, DocumentMetadata, DocumentPage, TextChunk
from src.rag_pipeline.vector_store import LocalVectorStore


class _LexicalStubEmbedder(BaseEmbedding):
    _dim: int = PrivateAttr(default=24)

    def _encode(self, text: str) -> list[float]:
        vec = np.zeros(self._dim, dtype=np.float32)
        for tok in text.lower().split():
            h = hashlib.sha256(tok.encode("utf-8")).digest()
            vec[h[0] % self._dim] += 1.0
        norm = float(np.linalg.norm(vec))
        return (vec / (norm or 1.0)).tolist()

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._encode(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._encode(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._encode(text)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return self._encode(text)


class _SelfCorrectingStubLLM(CustomLLM):
    """Returns an unverified claim on first call and clean verified answer on corrective retry."""

    call_count: int = 0

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(context_window=2048, num_output=128, model_name="self-correct-stub")

    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        self.call_count += 1
        if "Flagged unverified claims" in prompt:
            return CompletionResponse(
                text="Emergency hospitalization is covered up to USD 50000 under clause MED-401 [policy.pdf, p. 1]."
            )
        return CompletionResponse(
            text="Emergency hospitalization is covered up to USD 50000 and space tourism costs USD 999999."
        )

    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponseGen:
        raise NotImplementedError


class AccuracyUpgradesTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_hybrid_fts5_search_and_parent_context_window(self) -> None:
        store = LocalVectorStore(self.root / "vs")
        try:
            doc = CleanedDocument(
                document_id="doc_1",
                file_name="policy.pdf",
                file_type="pdf",
                pages=(DocumentPage(1, "text"),),
                metadata=DocumentMetadata(1, "2026-12-12", "upload"),
                original_char_count=100,
                cleaned_char_count=100,
            )
            chunks = [
                TextChunk("c0", "doc_1", 0, "Section 1 introduces travel benefits.", (1,), 37, 5, {"chunk_index": 0}),
                TextChunk("c1", "doc_1", 1, "Clause MED-401 covers emergency hospitalization up to USD 50000.", (1,), 64, 9, {"chunk_index": 1}),
                TextChunk("c2", "doc_1", 2, "Exclusion note: pre-existing untreated disease is excluded.", (1,), 59, 7, {"chunk_index": 2}),
            ]
            # Deliberately give flat identical vectors so FTS5 BM25 + RRF must separate MED-401!
            vecs = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (3, 1))
            store.upsert_document(doc, chunks, vecs)

            hits = store.hybrid_search("Clause MED-401 emergency hospitalization", vecs[0], top_k=3)
            self.assertEqual(hits[0].chunk_id, "c1")
            self.assertIn("bm25_score", hits[0].metadata)

            parent_ctx = store.get_parent_context("doc_1", 1, window=1, max_chars=1200)
            self.assertIn("Section 1", parent_ctx)
            self.assertIn("MED-401", parent_ctx)
            self.assertIn("Exclusion note", parent_ctx)
        finally:
            store.close()

    def test_query_expansion_reranker_and_faithfulness_guardrail(self) -> None:
        variants = expand_query_variants("What is the max med hospital cost?")
        self.assertGreaterEqual(len(variants), 2)
        self.assertIn("hospitalization", variants[1])

        cfg = RAGPipelineConfig(
            project_root=self.root,
            vector_store_dir=self.root / "vs",
            logs_dir=self.root / "logs",
            chunk_size=300,
            chunk_overlap=40,
            min_chunk_size=10,
            enable_hybrid_search=True,
            enable_reranker=True,
            min_relevance_score=0.20,
            enable_parent_context=True,
            enable_faithfulness_guardrail=True,
        )
        registry = ModelRegistry(config_dir=self.root / "cfg", cache_dirs=[self.root / "cache"])
        reranker = CrossEncoderReranker(
            rerank_fn=lambda q, docs: [5.0 if "50000" in d else -4.0 for d in docs]
        )
        stub_llm = _SelfCorrectingStubLLM()
        service = LlamaIndexRAGService(
            base_config=cfg,
            registry=registry,
            default_embedding_backend=LlamaIndexEmbeddingAdapter(_LexicalStubEmbedder()),
            llm_factory=lambda m, mid: stub_llm,
            reranker=reranker,
        )
        try:
            payload = {
                "document_id": "doc_pol",
                "file_name": "policy.pdf",
                "file_type": "pdf",
                "pages": [
                    {
                        "page_number": 1,
                        "text": "General info about travel concierge services.\n\nClause MED-401 covers emergency hospitalization up to USD 50000.",
                    }
                ],
                "metadata": {"total_pages": 1, "created_date": "2026-12-12", "source": "upload"},
            }
            service.ingest(payload, mode="offline")
            res = service.query("What is the max med hospital coverage?", mode="offline", llm_model="stub", top_k=2)

            self.assertTrue(res["guardrail_applied"])
            self.assertEqual(stub_llm.call_count, 2)
            self.assertNotIn("999999", res["answer"])
            self.assertIn("50000", res["answer"])
            self.assertGreaterEqual(res["ragas"]["faithfulness"], 0.70)
            self.assertGreaterEqual(res["ragas"]["accuracy_pct"], 60.0)
        finally:
            service.close()

    def test_docx_table_emits_markdown_headers(self) -> None:
        doc_path = self.root / "rates.docx"
        document = docx.Document()
        table = document.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Benefit"
        table.cell(0, 1).text = "Limit"
        table.cell(1, 0).text = "Hospitalization"
        table.cell(1, 1).text = "USD 50000"
        document.save(str(doc_path))

        ext_cfg = ExtractionConfig(project_root=self.root, data_dir=self.root, logs_dir=self.root)
        import logging
        pages = extract_word_pages(doc_path, ext_cfg, logging.getLogger("test_docx"))
        self.assertIn("| Benefit | Limit |", pages[0].text)
        self.assertIn("| --- | --- |", pages[0].text)
        self.assertIn("| Hospitalization | USD 50000 |", pages[0].text)


if __name__ == "__main__":
    unittest.main()
