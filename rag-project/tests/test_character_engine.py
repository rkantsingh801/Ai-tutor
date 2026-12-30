"""Tests for Ramakant character rig extraction, viseme timeline sync, and character APIs."""

from __future__ import annotations

import io
import math
import shutil
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import CompletionResponse, CompletionResponseGen, CustomLLM, LLMMetadata
from PIL import Image
from pydantic import PrivateAttr

from src.document_extraction.app import create_app
from src.document_extraction.config import ExtractionConfig
from src.rag_pipeline.character_engine import (
    CharacterManager,
    estimate_visemes_from_text,
    extract_viseme_timeline_from_wav,
)
from src.rag_pipeline.config import RAGPipelineConfig
from src.rag_pipeline.llamaindex_retriever import LlamaIndexEmbeddingAdapter
from src.rag_pipeline.model_registry import ModelRegistry
from src.rag_pipeline.voice_engine import VoiceSynthesisService, pcm16_to_wav_bytes


class _StubEmbed(BaseEmbedding):
    _dim: int = PrivateAttr(default=8)

    def _get_query_embedding(self, query: str) -> list[float]:
        return [1.0] + [0.0] * (self._dim - 1)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._get_query_embedding(text)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return self._get_text_embedding(text)


class _StubLLM(CustomLLM):
    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(context_window=2048, num_output=128, model_name="stub")

    def complete(self, prompt: str, formatted: bool = False, **kwargs: object) -> CompletionResponse:
        return CompletionResponse(text="Ramakant answer.")

    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: object) -> CompletionResponseGen:
        raise NotImplementedError


def _synth_vowel_wav(duration_sec: float = 0.6, sr: int = 24000) -> bytes:
    """Generate a test WAV with silence -> 300Hz vowel -> silence for envelope tests."""
    n = int(sr * duration_sec)
    t = np.linspace(0, duration_sec, n, endpoint=False)
    sig = np.sin(2.0 * math.pi * 320.0 * t) * 0.75 + np.sin(2.0 * math.pi * 1200.0 * t) * 0.35
    # Silence in first 0.15s and last 0.15s, active speech in middle
    envelope = np.where((t >= 0.15) & (t <= 0.45), 1.0, 0.0)
    pcm = np.clip(sig * envelope * 28000.0, -32767, 32767).astype(np.int16).tobytes()
    return pcm16_to_wav_bytes(pcm, sample_rate=sr)


class CharacterEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.project_root = Path(__file__).resolve().parents[1]
        self.chars_dir = self.root / "characters"
        self.chars_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.project_root / "static/characters/ramakant.jpg", self.chars_dir / "ramakant.jpg")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_ramakant_mediapipe_rig_and_cache(self) -> None:
        mgr = CharacterManager(
            characters_dir=self.chars_dir,
            face_model_path=self.project_root / "models/face/face_landmarker.task",
        )
        chars = mgr.list_characters()
        self.assertEqual([c["id"] for c in chars], ["ramakant"])
        self.assertEqual(chars[0]["default_gender"], "men")

        rig = mgr.get_rig("ramakant")
        self.assertEqual(rig["rig_version"], 3)
        self.assertEqual(rig["landmark_source"], "mediapipe_face_landmarker")
        self.assertEqual((rig["width"], rig["height"]), (457, 545))
        self.assertGreater(len(rig["points"]), 120)
        self.assertGreater(len(rig["triangles"]), 220)
        roles_present = {r["role"] for r in rig["roles"]}
        self.assertTrue({"shoulder_l", "shoulder_r", "neck", "torso", "philtrum"}.issubset(roles_present))
        self.assertGreaterEqual(len(rig["inner_upper"]), 10)
        self.assertGreaterEqual(len(rig["inner_lower"]), 10)
        self.assertGreaterEqual(len(rig["eye_pairs"]), 6)

        # Regression guard: no non-slit triangle should ever bridge upper_lip and lower_lip
        upper_inner = set(rig["inner_upper"])
        lower_inner = set(rig["inner_lower"])
        all_inner = upper_inner | lower_inner
        leaks = []
        for idx, (i0, i1, i2) in enumerate(rig["triangles"]):
            has_u = i0 in upper_inner or i1 in upper_inner or i2 in upper_inner
            has_l = i0 in lower_inner or i1 in lower_inner or i2 in lower_inner
            is_slit = (has_u and has_l) or (i0 in all_inner and i1 in all_inner and i2 in all_inner)
            if not is_slit:
                tri_roles = {rig["roles"][i0]["role"], rig["roles"][i1]["role"], rig["roles"][i2]["role"]}
                if "upper_lip" in tri_roles and "lower_lip" in tri_roles:
                    leaks.append(idx)
        self.assertEqual(leaks, [])

        self.assertTrue((self.chars_dir / "ramakant.rig.json").is_file())

    def test_wav_viseme_timeline_tracks_speech_and_silence(self) -> None:
        wav_bytes = _synth_vowel_wav(duration_sec=0.6)
        timeline = extract_viseme_timeline_from_wav(wav_bytes, fps=60)
        self.assertEqual(timeline["fps"], 60)
        self.assertAlmostEqual(timeline["duration_ms"], 600, delta=25)
        visemes = timeline["visemes"]
        self.assertGreaterEqual(len(visemes), 30)
        self.assertEqual(len(visemes[0]), 6)
        # Opening silence frame should stay closed, active center frame should open clearly
        self.assertLess(visemes[1][0], 0.05)
        self.assertGreater(visemes[len(visemes) // 2][0], 0.45)
        self.assertGreater(visemes[len(visemes) // 2][5], 0.15)

        text_vis = estimate_visemes_from_text("Hello world!", duration_ms=1000, fps=60)
        self.assertEqual(len(text_vis["visemes"]), 60)

    def test_flask_character_routes_custom_upload_and_json_sync_voice(self) -> None:
        data_dir = self.root / "data"
        logs_dir = self.root / "logs"
        voices_dir = self.root / "voices"
        cfg_dir = self.root / "config"
        for d in (data_dir, logs_dir, voices_dir, cfg_dir):
            d.mkdir(parents=True, exist_ok=True)
        (voices_dir / "en_US-ryan-medium.onnx").write_bytes(b"ryan-male-voice")

        ext_cfg = ExtractionConfig(
            project_root=self.project_root,
            data_dir=data_dir,
            logs_dir=logs_dir,
            templates_dir=self.project_root / "templates",
            static_dir=self.project_root / "static",
            allowed_extensions=(".txt", ".pdf"),
            max_upload_size_mb=5,
        )
        rag_cfg = RAGPipelineConfig(
            project_root=self.project_root,
            vector_store_dir=self.root / "vector_store",
            logs_dir=logs_dir,
            chunk_size=300,
            chunk_overlap=50,
            min_chunk_size=10,
        )
        registry = ModelRegistry(config_dir=cfg_dir, cache_dirs=[self.root / "cache"], voices_dir=voices_dir)
        voice_svc = VoiceSynthesisService(
            voices_dir=voices_dir,
            piper_synthesizer=lambda text, path, tone: _synth_vowel_wav(0.5),
        )
        char_mgr = CharacterManager(
            characters_dir=self.chars_dir,
            face_model_path=self.project_root / "models/face/face_landmarker.task",
        )
        app = create_app(
            config=ext_cfg,
            rag_config=rag_cfg,
            embedding_backend=LlamaIndexEmbeddingAdapter(_StubEmbed()),
            model_registry=registry,
            embedding_factory=lambda m, mid: _StubEmbed(),
            llm_factory=lambda m, mid: _StubLLM(),
            voice_service=voice_svc,
            character_manager=char_mgr,
        )
        client = app.test_client()
        try:
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            html = home.get_data(as_text=True)
            self.assertIn("Ramakant", html)
            self.assertIn("character-canvas", html)
            self.assertIn("character-captions", html)
            self.assertIn("character_animator.js", html)

            rig_resp = client.get("/api/characters/ramakant/rig")
            self.assertEqual(rig_resp.status_code, 200)
            self.assertEqual(rig_resp.get_json()["character"]["name"], "Ramakant")

            # JSON format voice synthesis returns audio_base64 + 60fps visemes
            synth_resp = client.post(
                "/api/voice/synthesize?format=json",
                json={
                    "text": "Medical coverage includes hospitalization expenses.",
                    "mode": "offline",
                    "gender": "men",
                    "tone": "professional",
                    "response_format": "json",
                },
            )
            self.assertEqual(synth_resp.status_code, 200)
            synth_data = synth_resp.get_json()
            self.assertEqual(synth_data["gender"], "men")
            self.assertEqual(synth_data["voice_model"], "en_US-ryan-medium")
            self.assertTrue(len(synth_data["audio_base64"]) > 100)
            self.assertGreater(len(synth_data["visemes"]), 15)

            # Custom portrait photo upload creates fallback/landmarked character cleanly
            buf = io.BytesIO()
            Image.new("RGB", (200, 240), (220, 210, 200)).save(buf, format="PNG")
            buf.seek(0)
            up_resp = client.post(
                "/api/characters/upload",
                data={
                    "name": "Guest Speaker",
                    "gender": "men",
                    "tone": "natural",
                    "file": (buf, "guest.png"),
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(up_resp.status_code, 200)
            up_data = up_resp.get_json()
            self.assertEqual(up_data["character"]["name"], "Guest Speaker")
            self.assertGreater(len(up_data["rig"]["triangles"]), 20)
        finally:
            app.config["RAG_SERVICE"].close()


if __name__ == "__main__":
    unittest.main()
