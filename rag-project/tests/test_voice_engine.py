"""Tests for Hybrid Men/Women Natural & Professional Voice Answering engine & API."""

from __future__ import annotations

import io
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import CompletionResponse, CompletionResponseGen, CustomLLM, LLMMetadata
from pydantic import PrivateAttr

from src.document_extraction.app import create_app
from src.document_extraction.config import ExtractionConfig
from src.rag_pipeline.config import RAGPipelineConfig
from src.rag_pipeline.llamaindex_retriever import LlamaIndexEmbeddingAdapter
from src.rag_pipeline.model_registry import ModelRegistry
from src.rag_pipeline.voice_engine import (
    VoiceSynthesisService,
    clean_text_for_speech,
    pcm16_to_wav_bytes,
)


class _DummyEmbed(BaseEmbedding):
    _dim: int = PrivateAttr(default=8)

    def _get_query_embedding(self, query: str) -> list[float]:
        return [1.0] + [0.0] * (self._dim - 1)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._get_query_embedding(text)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return self._get_text_embedding(text)


class _DummyLLM(CustomLLM):
    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(context_window=2048, num_output=128, model_name="dummy")

    def complete(self, prompt: str, formatted: bool = False, **kwargs: object) -> CompletionResponse:
        return CompletionResponse(text="Dummy RAG answer.")

    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: object) -> CompletionResponseGen:
        raise NotImplementedError


def _make_tiny_wav() -> bytes:
    return pcm16_to_wav_bytes(b"\x00\x00" * 100, sample_rate=24000)


class VoiceEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.voices_dir = self.root / "voices"
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        (self.voices_dir / "en_US-ryan-medium.onnx").write_bytes(b"piper-male-model")
        (self.voices_dir / "en_US-lessac-medium.onnx").write_bytes(b"piper-female-model")
        self.config_dir = self.root / "config"
        self.config_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_clean_text_for_speech_and_wav_framing(self) -> None:
        cleaned = clean_text_for_speech("## Policy Summary\n**Coverage**: Up to `$50,000` [policy.pdf](https://x.y).")
        self.assertNotIn("##", cleaned)
        self.assertNotIn("**", cleaned)
        self.assertIn("Policy Summary", cleaned)
        self.assertIn("policy.pdf", cleaned)

        wav_bytes = pcm16_to_wav_bytes(b"\x01\x02" * 240, sample_rate=24000)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getframerate(), 24000)
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)

    def test_offline_and_online_men_women_tone_routing(self) -> None:
        seen_calls: list[tuple[str, str, str]] = []

        def fake_piper(text: str, onnx_path: Path, tone: str) -> bytes:
            seen_calls.append(("piper", onnx_path.stem, tone))
            return _make_tiny_wav()

        def fake_gemini(text: str, voice_name: str, tone: str, api_key: str) -> tuple[bytes, str]:
            seen_calls.append(("gemini", voice_name, tone))
            return _make_tiny_wav(), "audio/wav"

        svc = VoiceSynthesisService(
            voices_dir=self.voices_dir,
            api_key_loader=lambda: "AIzaFakeVoiceKey123",
            piper_synthesizer=fake_piper,
            gemini_synthesizer=fake_gemini,
        )

        res_off_men = svc.synthesize("Hello", mode="offline", gender="men", tone="natural")
        self.assertEqual(res_off_men.provider, "piper")
        self.assertEqual(res_off_men.voice_model, "en_US-ryan-medium")
        self.assertEqual(res_off_men.gender, "men")
        self.assertEqual(res_off_men.tone, "natural")

        res_off_women = svc.synthesize("Hello", mode="offline", gender="women", tone="professional")
        self.assertEqual(res_off_women.provider, "piper")
        self.assertEqual(res_off_women.voice_model, "en_US-lessac-medium")
        self.assertEqual(res_off_women.gender, "women")
        self.assertEqual(res_off_women.tone, "professional")

        res_on_women = svc.synthesize("Hello", mode="online", gender="women", tone="natural")
        self.assertEqual(res_on_women.provider, "gemini-tts")
        self.assertEqual(res_on_women.voice_model, "Aoede")

        res_on_men = svc.synthesize("Hello", mode="online", gender="men", tone="professional")
        self.assertEqual(res_on_men.provider, "gemini-tts")
        self.assertEqual(res_on_men.voice_model, "Orus")

        self.assertEqual(
            seen_calls,
            [
                ("piper", "en_US-ryan-medium", "natural"),
                ("piper", "en_US-lessac-medium", "professional"),
                ("gemini", "Aoede", "natural"),
                ("gemini", "Orus", "professional"),
            ],
        )

    def test_flask_voice_endpoint_and_ui_controls(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        data_dir = self.root / "data"
        logs_dir = self.root / "logs"
        data_dir.mkdir(exist_ok=True)
        logs_dir.mkdir(exist_ok=True)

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
            vector_store_dir=self.root / "vector_store",
            logs_dir=logs_dir,
            chunk_size=300,
            chunk_overlap=50,
            min_chunk_size=10,
        )
        registry = ModelRegistry(
            config_dir=self.config_dir,
            cache_dirs=[self.root / "cache"],
            voices_dir=self.voices_dir,
        )
        voice_svc = VoiceSynthesisService(
            voices_dir=self.voices_dir,
            piper_synthesizer=lambda text, path, tone: _make_tiny_wav(),
        )
        app = create_app(
            config=ext_cfg,
            rag_config=rag_cfg,
            embedding_backend=LlamaIndexEmbeddingAdapter(_DummyEmbed()),
            model_registry=registry,
            embedding_factory=lambda m, mid: _DummyEmbed(),
            llm_factory=lambda m, mid: _DummyLLM(),
            voice_service=voice_svc,
        )
        client = app.test_client()
        try:
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            html = home.get_data(as_text=True)
            self.assertIn("Men Voice", html)
            self.assertIn("Women Voice", html)
            self.assertIn("Professional", html)
            self.assertIn("Natural", html)
            self.assertIn("Auto-Speak Answers", html)

            with patch("urllib.request.urlopen", side_effect=OSError("offline")):
                models = client.get("/api/models?refresh=1&remote=0").get_json()
            self.assertGreaterEqual(models["counts"]["tts"], 2)
            self.assertEqual(len(models["voices"]["offline"]), 2)

            audio_resp = client.post(
                "/api/voice/synthesize",
                json={
                    "text": "Travel insurance covers emergency hospitalization.",
                    "mode": "offline",
                    "gender": "men",
                    "tone": "professional",
                },
            )
            self.assertEqual(audio_resp.status_code, 200)
            self.assertEqual(audio_resp.mimetype, "audio/wav")
            self.assertEqual(audio_resp.headers["X-Voice-Gender"], "men")
            self.assertEqual(audio_resp.headers["X-Voice-Tone"], "professional")
            self.assertEqual(audio_resp.headers["X-Voice-Model"], "en_US-ryan-medium")
            self.assertTrue(audio_resp.data.startswith(b"RIFF"))

            bad_resp = client.post("/api/voice/synthesize", json={"text": "   "})
            self.assertEqual(bad_resp.status_code, 400)
        finally:
            app.config["RAG_SERVICE"].close()


if __name__ == "__main__":
    unittest.main()
