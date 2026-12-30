"""Unit and integration tests for Hybrid Offline/Online LlamaIndex RAG & model detection."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import CompletionResponse, CompletionResponseGen, CustomLLM, LLMMetadata
from pydantic import PrivateAttr

from src.document_extraction.app import create_app
from src.document_extraction.config import ExtractionConfig
from src.rag_pipeline.config import RAGPipelineConfig
from src.rag_pipeline.llamaindex_retriever import (
    LlamaIndexEmbeddingAdapter,
    LlamaIndexRAGService,
    LocalFaissLlamaRetriever,
    resolve_store_dir,
)
from src.rag_pipeline.model_registry import ModelRegistry, load_gemini_api_key, mask_api_key


class DeterministicLlamaEmbedding(BaseEmbedding):
    """Test-only BaseEmbedding producing deterministic L2-normalized vectors per dimension."""

    _dim: int = PrivateAttr()

    def __init__(self, dim: int = 16, model_name: str = "test-embed") -> None:
        super().__init__(model_name=model_name)
        self._dim = dim

    def _encode(self, text: str) -> list[float]:
        vec = np.zeros(self._dim, dtype=np.float32)
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = digest[0] % self._dim
            vec[idx] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec.tolist()

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._encode(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._encode(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._encode(text)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return self._encode(text)


class StubLlamaLLM(CustomLLM):
    """Test-only LlamaIndex LLM that echoes context citations or raises on demand."""

    model_label: str = "stub-llm"
    should_fail: bool = False

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(context_window=4096, num_output=256, model_name=self.model_label)

    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        if self.should_fail:
            raise RuntimeError("Simulated LLM outage")
        return CompletionResponse(
            text=f"[{self.model_label}] Grounded answer synthesized from retrieved chunks."
        )

    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponseGen:
        raise NotImplementedError


class HybridLlamaIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.config_dir = self.root / "config"
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = self.root / "fastembed_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir = self.root / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir = self.root / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.vs_dir = self.root / "vector_store"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_load_gemini_api_key_supports_raw_and_key_value_formats(self) -> None:
        key_file = self.config_dir / "api-key.txt"
        key_file.write_text("# Gemini API key\nAIzaSyTestRawKey123456\n", encoding="utf-8")
        self.assertEqual(load_gemini_api_key(config_dir=self.config_dir), "AIzaSyTestRawKey123456")
        self.assertEqual(mask_api_key("AIzaSyTestRawKey123456"), "AIza...3456")

        key_file.write_text('GEMINI_API_KEY="AIzaSyEnvFormat9999"\n', encoding="utf-8")
        self.assertEqual(load_gemini_api_key(config_dir=self.config_dir), "AIzaSyEnvFormat9999")

        key_file.unlink()
        with patch.dict(os.environ, {"GEMINI_API_KEY": "EnvFallbackSecretXYZ"}, clear=False):
            self.assertEqual(load_gemini_api_key(config_dir=self.config_dir), "EnvFallbackSecretXYZ")

    def test_model_registry_detects_ollama_api_and_cached_models(self) -> None:
        secret = "AQ.SecretCloudTokenTest9988"
        (self.config_dir / "api-key.txt").write_text(f"{secret}\n", encoding="utf-8")
        onnx_dir = self.cache_dir / "models--Qdrant--bge-small-en-v1.5-onnx-Q"
        onnx_dir.mkdir(parents=True)
        (onnx_dir / "model.onnx").write_bytes(b"0" * 2048)

        ollama_payload = {
            "models": [
                {"name": "qwen2.5-coder:3b", "size": 1900000000, "details": {"parameter_size": "3.1B"}},
                {"name": "nomic-embed-text:latest", "size": 274000000, "details": {"parameter_size": "137M"}},
            ]
        }

        class FakeResp:
            def __enter__(self) -> "FakeResp":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def read(self) -> bytes:
                return json.dumps(ollama_payload).encode("utf-8")

        registry = ModelRegistry(
            config_dir=self.config_dir,
            ollama_base_url="http://127.0.0.1:11434",
            cache_dirs=[self.cache_dir],
        )
        with patch("urllib.request.urlopen", return_value=FakeResp()):
            inv = registry.discover(force_refresh=True, fetch_remote_gemini=False)

        self.assertTrue(inv["ollama"]["available"])
        self.assertTrue(inv["gemini"]["configured"])
        self.assertNotIn(secret, json.dumps(inv))
        self.assertEqual(inv["gemini"]["key_preview"], mask_api_key(secret))

        offline_llm_ids = {m["id"] for m in inv["models"]["offline_llms"]}
        offline_emb_ids = {m["id"] for m in inv["models"]["offline_embeddings"]}
        online_llm_ids = {m["id"] for m in inv["models"]["online_llms"]}
        self.assertIn("qwen2.5-coder:3b", offline_llm_ids)
        self.assertIn("nomic-embed-text:latest", offline_emb_ids)
        self.assertIn("BAAI/bge-small-en-v1.5", offline_emb_ids)
        self.assertIn("gemini-3.5-flash-lite", online_llm_ids)

    def test_model_registry_falls_back_to_ollama_cli_when_http_unreachable(self) -> None:
        cli_output = (
            "NAME                       ID              SIZE      MODIFIED\n"
            "llama3.2:latest            abc123          2.0 GB    2 days ago\n"
            "nomic-embed-text:latest    def456          274 MB    2 days ago\n"
        )
        completed = subprocess.CompletedProcess(
            args=["ollama", "list"],
            returncode=0,
            stdout=cli_output,
            stderr="",
        )
        registry = ModelRegistry(config_dir=self.config_dir, cache_dirs=[self.cache_dir])
        with (
            patch("urllib.request.urlopen", side_effect=OSError("connection refused")),
            patch("subprocess.run", return_value=completed),
        ):
            models, status = registry.detect_ollama_models()

        self.assertTrue(status["available"])
        self.assertEqual(status["source"], "cli")
        by_id = {m.id: m for m in models}
        self.assertEqual(by_id["llama3.2:latest"].capability, "llm")
        self.assertEqual(by_id["nomic-embed-text:latest"].capability, "embedding")

    def test_llamaindex_service_isolates_namespaces_and_handles_llm_fallback(self) -> None:
        rag_cfg = RAGPipelineConfig(
            project_root=self.root,
            vector_store_dir=self.vs_dir,
            logs_dir=self.logs_dir,
            chunk_size=300,
            chunk_overlap=50,
            min_chunk_size=20,
        )
        registry = ModelRegistry(config_dir=self.config_dir, cache_dirs=[self.cache_dir])

        def fake_embed_factory(mode: str, model_id: str) -> BaseEmbedding:
            dim = 24 if "gemini" in model_id else 16
            return DeterministicLlamaEmbedding(dim=dim, model_name=model_id)

        llm_calls: dict[str, bool] = {"fail": False}

        def fake_llm_factory(mode: str, model_id: str) -> CustomLLM:
            return StubLlamaLLM(model_label=f"{mode}:{model_id}", should_fail=llm_calls["fail"])

        service = LlamaIndexRAGService(
            base_config=rag_cfg,
            registry=registry,
            embedding_factory=fake_embed_factory,
            llm_factory=fake_llm_factory,
        )
        try:
            doc_payload = {
                "document_id": "doc_001",
                "file_name": "travel_policy.pdf",
                "file_type": "pdf",
                "pages": [
                    {
                        "page_number": 1,
                        "text": "Emergency hospitalization and medical evacuation are covered up to USD 100000.",
                    }
                ],
                "metadata": {"total_pages": 1, "created_date": "2026-12-11", "source": "upload"},
            }

            self.assertEqual(resolve_store_dir(self.vs_dir, "BAAI/bge-small-en-v1.5"), self.vs_dir)
            self.assertNotEqual(resolve_store_dir(self.vs_dir, "gemini-embedding-001"), self.vs_dir)

            off_ingest = service.ingest(
                doc_payload,
                mode="offline",
                embedding_model="BAAI/bge-small-en-v1.5",
            )
            on_ingest = service.ingest(
                doc_payload,
                mode="online",
                embedding_model="gemini-embedding-001",
            )
            self.assertEqual(off_ingest["summary"]["embedding_dimension"], 16)
            self.assertEqual(on_ingest["summary"]["embedding_dimension"], 24)

            # Direct LocalFaissLlamaRetriever check
            nodes = service.retrieve(
                "hospitalization coverage",
                mode="offline",
                embedding_model="BAAI/bge-small-en-v1.5",
                top_k=3,
            )
            self.assertGreaterEqual(len(nodes), 1)
            self.assertEqual(nodes[0].node.metadata["file_name"], "travel_policy.pdf")

            # LlamaIndex RetrieverQueryEngine check (Online Gemini mock)
            rag_res = service.query(
                "Is hospitalization covered?",
                mode="online",
                embedding_model="gemini-embedding-001",
                llm_model="gemini-2.5-flash",
                top_k=3,
                generate_answer=True,
            )
            self.assertEqual(rag_res["framework"], "llamaindex")
            self.assertIn("online:gemini-2.5-flash", rag_res["answer"])
            self.assertIsNone(rag_res["answer_error"])
            self.assertGreaterEqual(rag_res["count"], 1)

            # LLM failure should still return retrieved chunks cleanly
            llm_calls["fail"] = True
            fallback_res = service.query(
                "Is hospitalization covered?",
                mode="online",
                embedding_model="gemini-embedding-001",
                llm_model="gemini-2.5-flash",
                top_k=3,
                generate_answer=True,
            )
            self.assertIsNone(fallback_res["answer"])
            self.assertIn("Simulated LLM outage", fallback_res["answer_error"])
            self.assertGreaterEqual(fallback_res["count"], 1)
        finally:
            service.close()

    def test_flask_endpoints_models_and_hybrid_rag_flow(self) -> None:
        (self.config_dir / "api-key.txt").write_text("AIzaHybridFlaskKey12345\n", encoding="utf-8")
        project_root = Path(__file__).resolve().parents[1]
        ext_cfg = ExtractionConfig(
            project_root=project_root,
            data_dir=self.data_dir,
            logs_dir=self.logs_dir,
            templates_dir=project_root / "templates",
            static_dir=project_root / "static",
            allowed_extensions=(".txt", ".pdf", ".md"),
            max_upload_size_mb=10,
        )
        rag_cfg = RAGPipelineConfig(
            project_root=project_root,
            vector_store_dir=self.vs_dir,
            logs_dir=self.logs_dir,
            chunk_size=400,
            chunk_overlap=50,
            min_chunk_size=10,
        )
        registry = ModelRegistry(config_dir=self.config_dir, cache_dirs=[self.cache_dir])

        app = create_app(
            config=ext_cfg,
            rag_config=rag_cfg,
            embedding_backend=LlamaIndexEmbeddingAdapter(DeterministicLlamaEmbedding(dim=16)),
            model_registry=registry,
            embedding_factory=lambda mode, model_id: DeterministicLlamaEmbedding(
                dim=20 if mode == "online" else 16,
                model_name=model_id,
            ),
            llm_factory=lambda mode, model_id: StubLlamaLLM(model_label=f"{mode}:{model_id}"),
        )
        client = app.test_client()
        try:
            home_resp = client.get("/")
            self.assertEqual(home_resp.status_code, 200)
            html = home_resp.get_data(as_text=True)
            self.assertIn("Hybrid Runtime", html)
            self.assertIn("Offline (Local)", html)
            self.assertIn("Online (Cloud Gemini)", html)
            self.assertNotIn("Auto-Detected System Models", html)
            self.assertNotIn("Embedding Model", html)
            self.assertNotIn("Generation LLM", html)
            self.assertNotIn("System Provider Status", html)

            with patch("urllib.request.urlopen", side_effect=OSError("no ollama daemon")):
                models_resp = client.get("/api/models?refresh=1&remote=0")
            self.assertEqual(models_resp.status_code, 200)
            models_data = models_resp.get_json()
            self.assertTrue(models_data["gemini"]["configured"])
            self.assertEqual(models_data["gemini"]["key_preview"], "AIza...2345")
            self.assertNotIn("AIzaHybridFlaskKey12345", json.dumps(models_data))

            # Ingest document in Online namespace
            sample_bytes = b"Flight delay benefits apply after 6 hours of delay with receipts."
            run_resp = client.post(
                "/api/pipeline/run",
                data={
                    "file": (io.BytesIO(sample_bytes), "flight_cover.txt"),
                    "mode": "online",
                    "embedding_model": "gemini-embedding-001",
                    "chunk_size": "400",
                    "chunk_overlap": "50",
                    "auto_index": "true",
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(run_resp.status_code, 200)
            run_data = run_resp.get_json()
            self.assertEqual(run_data["mode"], "online")
            self.assertEqual(run_data["embedding_model"], "gemini-embedding-001")
            self.assertEqual(run_data["pipeline"]["embedding"]["dimension"], 20)

            # Query via LlamaIndex Online mode
            search_resp = client.post(
                "/api/pipeline/search",
                json={
                    "query": "flight delay receipts",
                    "mode": "online",
                    "embedding_model": "gemini-embedding-001",
                    "llm_model": "gemini-2.5-flash",
                    "top_k": 3,
                    "generate_answer": True,
                },
            )
            self.assertEqual(search_resp.status_code, 200)
            search_data = search_resp.get_json()
            self.assertEqual(search_data["framework"], "llamaindex")
            self.assertIn("online:gemini-2.5-flash", search_data["answer"])
            self.assertEqual(search_data["results"][0]["file_name"], "flight_cover.txt")

            # Verify namespace isolation in /api/pipeline/documents
            docs_online = client.get("/api/pipeline/documents?mode=online&embedding_model=gemini-embedding-001").get_json()
            docs_offline = client.get("/api/pipeline/documents?mode=offline").get_json()
            self.assertEqual(len(docs_online["documents"]), 1)
            self.assertEqual(len(docs_offline["documents"]), 0)
        finally:
            app.config["RAG_SERVICE"].close()


if __name__ == "__main__":
    unittest.main()
