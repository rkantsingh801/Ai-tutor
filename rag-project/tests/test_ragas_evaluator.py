"""Tests for the RAGAS evaluation matrix engine, accuracy scoring, and API integration."""

from __future__ import annotations

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import CompletionResponse, CompletionResponseGen, CustomLLM, LLMMetadata
from pydantic import PrivateAttr

from src.document_extraction.app import create_app
from src.document_extraction.config import ExtractionConfig
from src.rag_pipeline.config import RAGPipelineConfig
from src.rag_pipeline.llamaindex_retriever import LlamaIndexEmbeddingAdapter
from src.rag_pipeline.model_registry import ModelRegistry
from src.rag_pipeline.ragas_evaluator import RagasEvaluator


class _TokenEmbedder(BaseEmbedding):
    _dim: int = PrivateAttr(default=16)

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


class _GroundedLLM(CustomLLM):
    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(context_window=2048, num_output=128, model_name="grounded-stub")

    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        return CompletionResponse(
            text="Emergency hospitalization and medical evacuation are covered up to USD 50000 [policy.pdf, p. 1]."
        )

    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponseGen:
        raise NotImplementedError


class RagasEvaluatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.evaluator = RagasEvaluator()
        self.embed_adapter = LlamaIndexEmbeddingAdapter(_TokenEmbedder())
        self.contexts = [
            {
                "document_id": "doc_001",
                "file_name": "policy.pdf",
                "page_number": 1,
                "score": 0.84,
                "text": "Emergency hospitalization and medical evacuation are covered up to USD 50000 per trip.",
            },
            {
                "document_id": "doc_001",
                "file_name": "policy.pdf",
                "page_number": 2,
                "score": 0.42,
                "text": "Baggage delay benefits reimburse essentials after 12 hours.",
            },
        ]

    def test_grounded_vs_hallucinated_accuracy_scoring(self) -> None:
        good = self.evaluator.evaluate(
            query="How much is emergency hospitalization covered?",
            contexts=self.contexts,
            answer="Emergency hospitalization and medical evacuation are covered up to USD 50000.",
            embedder=self.embed_adapter,
            mode="offline",
        )
        hallucinated = self.evaluator.evaluate(
            query="How much is emergency hospitalization covered?",
            contexts=self.contexts,
            answer="Dental surgery and cosmic radiation are reimbursed up to USD 999999.",
            embedder=self.embed_adapter,
            mode="offline",
        )
        self.assertTrue(good.has_answer)
        self.assertGreater(good.faithfulness or 0.0, 0.7)
        self.assertGreater(good.answer_relevance or 0.0, 0.6)
        self.assertGreater(good.context_precision, 0.6)
        self.assertGreater(good.accuracy_pct, 68.0)
        self.assertEqual(good.grounded_claims, 1)

        self.assertLess(hallucinated.faithfulness or 1.0, good.faithfulness or 0.0)
        self.assertFalse(hallucinated.claims[0]["supported"])
        self.assertLess(hallucinated.accuracy_pct, good.accuracy_pct)

    def test_retrieval_only_and_empty_context_handling(self) -> None:
        ret_only = self.evaluator.evaluate(
            query="emergency hospitalization coverage",
            contexts=self.contexts,
            answer=None,
            embedder=self.embed_adapter,
        )
        self.assertFalse(ret_only.has_answer)
        self.assertIsNone(ret_only.faithfulness)
        self.assertIsNone(ret_only.answer_relevance)
        self.assertGreater(ret_only.context_precision, 0.5)
        self.assertGreater(ret_only.accuracy_pct, 50.0)

        empty = self.evaluator.evaluate(query="anything", contexts=[], answer="No data.")
        self.assertEqual(empty.accuracy_pct, 0.0)
        self.assertEqual(empty.grade, "No Context")

    def test_flask_search_and_evaluate_endpoints_return_ragas_matrix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project_root = Path(__file__).resolve().parents[1]
            data_dir = root / "data"
            logs_dir = root / "logs"
            cfg_dir = root / "config"
            for d in (data_dir, logs_dir, cfg_dir):
                d.mkdir(parents=True, exist_ok=True)

            ext_cfg = ExtractionConfig(
                project_root=project_root,
                data_dir=data_dir,
                logs_dir=logs_dir,
                templates_dir=project_root / "templates",
                static_dir=project_root / "static",
                allowed_extensions=(".txt", ".pdf"),
                max_upload_size_mb=5,
            )
            rag_cfg = RAGPipelineConfig(
                project_root=project_root,
                vector_store_dir=root / "vector_store",
                logs_dir=logs_dir,
                chunk_size=300,
                chunk_overlap=40,
                min_chunk_size=10,
            )
            app = create_app(
                config=ext_cfg,
                rag_config=rag_cfg,
                embedding_backend=self.embed_adapter,
                model_registry=ModelRegistry(config_dir=cfg_dir, cache_dirs=[root / "cache"]),
                embedding_factory=lambda m, mid: _TokenEmbedder(),
                llm_factory=lambda m, mid: _GroundedLLM(),
            )
            client = app.test_client()
            try:
                home_html = client.get("/").get_data(as_text=True)
                self.assertIn("ragas-evaluation-panel", home_html)

                doc_bytes = b"Emergency hospitalization and medical evacuation are covered up to USD 50000."
                run_resp = client.post(
                    "/api/pipeline/run",
                    data={
                        "file": (io.BytesIO(doc_bytes), "policy.txt"),
                        "mode": "offline",
                        "auto_index": "true",
                    },
                    content_type="multipart/form-data",
                )
                self.assertEqual(run_resp.status_code, 200)

                search_resp = client.post(
                    "/api/pipeline/search",
                    json={
                        "query": "Is emergency hospitalization covered up to 50000?",
                        "mode": "offline",
                        "llm_model": "grounded-stub",
                        "top_k": 3,
                        "generate_answer": True,
                    },
                )
                self.assertEqual(search_resp.status_code, 200)
                data = search_resp.get_json()
                self.assertIn("ragas", data)
                ragas = data["ragas"]
                self.assertGreater(ragas["accuracy_pct"], 70.0)
                self.assertGreaterEqual(ragas["grounded_claims"], 1)
                self.assertIn("faithfulness", ragas)
                self.assertIn("context_precision", ragas)

                eval_resp = client.post(
                    "/api/pipeline/evaluate",
                    json={
                        "query": "How much coverage?",
                        "answer": "Emergency hospitalization is covered up to USD 50000.",
                        "contexts": self.contexts,
                    },
                )
                self.assertEqual(eval_resp.status_code, 200)
                self.assertGreater(eval_resp.get_json()["ragas"]["accuracy_pct"], 60.0)
            finally:
                app.config["RAG_SERVICE"].close()


if __name__ == "__main__":
    unittest.main()
