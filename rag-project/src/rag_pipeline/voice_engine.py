"""Hybrid Offline (Piper ONNX) and Online (Gemini TTS / Edge Neural) voice synthesis engine."""

from __future__ import annotations

import asyncio
import io
import os
import re
import threading
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

MALE_VOICE_HINTS = ("ryan", "alan", "joe", "john", "danny", "bryce", "norman", "kusal", "charon", "orus", "fenrir", "andrew", "guy", "male", "men")
FEMALE_VOICE_HINTS = ("lessac", "amy", "kathleen", "kristin", "alba", "cori", "jenny", "ljspeech", "kore", "aoede", "sulafat", "ava", "emma", "female", "women")

ONLINE_GEMINI_VOICE_MAP: dict[tuple[str, str], tuple[str, str]] = {
    ("men", "professional"): ("Orus", "Gemini Orus · Men (Professional)"),
    ("men", "natural"): ("Charon", "Gemini Charon · Men (Natural)"),
    ("women", "professional"): ("Kore", "Gemini Kore · Women (Professional)"),
    ("women", "natural"): ("Aoede", "Gemini Aoede · Women (Natural)"),
}

EDGE_VOICE_MAP: dict[tuple[str, str], str] = {
    ("men", "professional"): "en-US-GuyNeural",
    ("men", "natural"): "en-US-AndrewMultilingualNeural",
    ("women", "professional"): "en-US-JennyNeural",
    ("women", "natural"): "en-US-AvaMultilingualNeural",
}


def clean_text_for_speech(text: str, max_chars: int = 4000) -> str:
    """Strip markdown/formatting noise so spoken answers sound natural and professional."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    cleaned = re.sub(r"```[\s\S]*?```", " code snippet omitted. ", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"^\s{0,3}#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"[*_~]{1,3}", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_chars:
        cutoff = cleaned.rfind(".", 0, max_chars)
        cleaned = cleaned[: cutoff + 1] if cutoff > max_chars // 2 else cleaned[:max_chars]
    return cleaned


def infer_voice_gender(voice_id: str) -> str:
    """Infer 'men' or 'women' from voice identifier."""
    lowered = (voice_id or "").lower()
    if any(hint in lowered for hint in MALE_VOICE_HINTS):
        return "men"
    if any(hint in lowered for hint in FEMALE_VOICE_HINTS):
        return "women"
    return "women"


def pcm16_to_wav_bytes(pcm_data: bytes, sample_rate: int = 24000, channels: int = 1) -> bytes:
    """Wrap raw 16-bit PCM audio frames into a valid RIFF WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_data)
    return buf.getvalue()


def _parse_sample_rate(mime_type: str | None, default: int = 24000) -> int:
    if not mime_type:
        return default
    match = re.search(r"rate=(\d+)", mime_type)
    return int(match.group(1)) if match else default


@dataclass(frozen=True, slots=True)
class VoiceSynthesisResult:
    """Result returned by VoiceSynthesisService."""

    audio_bytes: bytes
    mime_type: str
    provider: str
    voice_model: str
    gender: str
    tone: str
    mode: str

    def to_metadata_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("audio_bytes", None)
        data["audio_bytes_len"] = len(self.audio_bytes)
        return data


class VoiceSynthesisService:
    """Generates natural/professional Male & Female speech in Offline & Online modes."""

    def __init__(
        self,
        *,
        voices_dir: Path | str | None = None,
        api_key_loader: Callable[[], str | None] | None = None,
        piper_synthesizer: Callable[[str, Path, str], bytes] | None = None,
        gemini_synthesizer: Callable[[str, str, str, str], tuple[bytes, str]] | None = None,
        edge_synthesizer: Callable[[str, str, str], bytes] | None = None,
    ) -> None:
        self.voices_dir = Path(
            voices_dir or os.environ.get("VOICE_MODELS_DIR") or "models/voices"
        )
        self._api_key_loader = api_key_loader
        self._custom_piper = piper_synthesizer
        self._custom_gemini = gemini_synthesizer
        self._custom_edge = edge_synthesizer
        self._piper_cache: dict[str, Any] = {}
        self._lock = threading.RLock()

    def list_local_voices(self) -> list[dict[str, Any]]:
        """Discover installed Piper ONNX voice models inside voices_dir."""
        if not self.voices_dir.is_dir():
            return []
        entries: list[dict[str, Any]] = []
        for onnx_file in sorted(self.voices_dir.glob("*.onnx")):
            voice_id = onnx_file.stem
            gender = infer_voice_gender(voice_id)
            size_bytes = onnx_file.stat().st_size
            label_gender = "Men" if gender == "men" else "Women"
            friendly = voice_id.replace("en_US-", "").replace("en_GB-", "").replace("-", " ").title()
            entries.append(
                {
                    "id": voice_id,
                    "name": f"{friendly} · {label_gender} (Offline Neural)",
                    "gender": gender,
                    "provider": "piper",
                    "mode": "offline",
                    "capability": "tts",
                    "installed": True,
                    "size_bytes": size_bytes,
                    "size_human": f"{size_bytes / (1024 * 1024):.1f} MB",
                    "path": str(onnx_file),
                }
            )
        return entries

    def list_voice_profiles(self, *, online_configured: bool = True) -> dict[str, Any]:
        """Return UI-ready voice catalog grouped by offline and online modes."""
        local_voices = self.list_local_voices()
        online_voices = [
            {
                "id": voice_id,
                "name": label,
                "gender": gender,
                "tone": tone,
                "provider": "gemini-tts",
                "mode": "online",
                "capability": "tts",
                "installed": online_configured,
            }
            for (gender, tone), (voice_id, label) in ONLINE_GEMINI_VOICE_MAP.items()
        ]
        default_offline = {
            "men": next((v["id"] for v in local_voices if v["gender"] == "men"), "en_US-ryan-medium"),
            "women": next((v["id"] for v in local_voices if v["gender"] == "women"), "en_US-lessac-medium"),
        }
        default_online = {
            "men": ONLINE_GEMINI_VOICE_MAP[("men", "professional")][0],
            "women": ONLINE_GEMINI_VOICE_MAP[("women", "professional")][0],
        }
        return {
            "offline": local_voices,
            "online": online_voices,
            "defaults": {
                "offline": default_offline,
                "online": default_online,
            },
        }

    def _resolve_local_onnx(self, gender: str, voice_model: str | None) -> tuple[str, Path]:
        local = self.list_local_voices()
        if voice_model:
            for item in local:
                if item["id"] == voice_model:
                    return item["id"], Path(item["path"])
        preferred = next((item for item in local if item["gender"] == gender), None)
        if preferred is not None:
            return preferred["id"], Path(preferred["path"])
        if local:
            return local[0]["id"], Path(local[0]["path"])
        raise RuntimeError(
            f"No offline Piper ONNX voice models found in '{self.voices_dir}'. "
            "Run ./run.sh or download en_US-ryan-medium / en_US-lessac-medium."
        )

    def _synthesize_piper(self, text: str, onnx_path: Path, tone: str) -> bytes:
        if self._custom_piper is not None:
            return self._custom_piper(text, onnx_path, tone)

        from piper_tts import PiperVoice, SynthesisConfig

        key = str(onnx_path.resolve())
        with self._lock:
            voice = self._piper_cache.get(key)
            if voice is None:
                voice = PiperVoice.load(str(onnx_path))
                self._piper_cache[key] = voice

        if tone == "natural":
            syn_cfg = SynthesisConfig(
                length_scale=1.04,
                noise_scale=0.68,
                noise_w_scale=0.82,
                sentence_silence=0.18,
                normalize_audio=True,
            )
        else:
            syn_cfg = SynthesisConfig(
                length_scale=0.98,
                noise_scale=0.52,
                noise_w_scale=0.65,
                sentence_silence=0.22,
                normalize_audio=True,
            )

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            voice.synthesize_wav(text, wf, syn_config=syn_cfg)
        return buf.getvalue()

    def _synthesize_gemini(
        self, text: str, voice_name: str, tone: str, api_key: str
    ) -> tuple[bytes, str]:
        if self._custom_gemini is not None:
            return self._custom_gemini(text, voice_name, tone, api_key)

        from google import genai
        from google.genai import types

        style_prefix = (
            "Speak clearly in a warm, natural, conversational tone:"
            if tone == "natural"
            else "Speak clearly in a calm, confident, professional tone:"
        )
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash-preview-tts",
            contents=f"{style_prefix}\n{text}",
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
                    )
                ),
            ),
        )
        inline = response.candidates[0].content.parts[0].inline_data
        raw_bytes = bytes(inline.data)
        mime = (inline.mime_type or "audio/L16;rate=24000").lower()
        if mime.startswith("audio/wav") or mime.startswith("audio/mpeg") or mime.startswith("audio/mp3"):
            return raw_bytes, mime.split(";")[0]
        sample_rate = _parse_sample_rate(mime, default=24000)
        return pcm16_to_wav_bytes(raw_bytes, sample_rate=sample_rate), "audio/wav"

    def _synthesize_edge(self, text: str, voice_name: str, tone: str) -> bytes:
        if self._custom_edge is not None:
            return self._custom_edge(text, voice_name, tone)

        import edge_tts

        rate = "+0%" if tone == "natural" else "+2%"

        async def _collect() -> bytes:
            communicate = edge_tts.Communicate(text=text, voice=voice_name, rate=rate)
            chunks: list[bytes] = []
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio":
                    chunks.append(chunk["data"])
            return b"".join(chunks)

        return asyncio.run(_collect())

    def synthesize(
        self,
        text: str,
        *,
        mode: str = "offline",
        gender: str = "women",
        tone: str = "professional",
        voice_model: str | None = None,
    ) -> VoiceSynthesisResult:
        """Generate natural/professional speech audio for RAG answers."""
        clean_text = clean_text_for_speech(text)
        if not clean_text:
            raise ValueError("Please provide non-empty answer text to speak.")

        resolved_gender = "men" if str(gender).strip().lower() in {"men", "male", "man", "m"} else "women"
        resolved_tone = "natural" if str(tone).strip().lower() == "natural" else "professional"
        resolved_mode = "online" if str(mode).strip().lower() == "online" else "offline"

        if resolved_mode == "online":
            api_key = self._api_key_loader() if self._api_key_loader else None
            target_gemini_voice = (
                voice_model.strip()
                if voice_model and voice_model.strip() in {"Orus", "Charon", "Kore", "Aoede", "Fenrir", "Sulafat"}
                else ONLINE_GEMINI_VOICE_MAP[(resolved_gender, resolved_tone)][0]
            )
            if api_key:
                try:
                    audio_bytes, mime = self._synthesize_gemini(
                        clean_text,
                        target_gemini_voice,
                        resolved_tone,
                        api_key,
                    )
                    return VoiceSynthesisResult(
                        audio_bytes=audio_bytes,
                        mime_type=mime,
                        provider="gemini-tts",
                        voice_model=target_gemini_voice,
                        gender=resolved_gender,
                        tone=resolved_tone,
                        mode="online",
                    )
                except Exception:  # noqa: BLE001
                    pass

            edge_voice = EDGE_VOICE_MAP[(resolved_gender, resolved_tone)]
            try:
                audio_bytes = self._synthesize_edge(clean_text, edge_voice, resolved_tone)
                if audio_bytes:
                    return VoiceSynthesisResult(
                        audio_bytes=audio_bytes,
                        mime_type="audio/mpeg",
                        provider="edge-tts",
                        voice_model=edge_voice,
                        gender=resolved_gender,
                        tone=resolved_tone,
                        mode="online",
                    )
            except Exception:  # noqa: BLE001
                pass

        # Offline Piper ONNX (primary for Offline mode, and local safety fallback for Online mode)
        resolved_id, onnx_path = self._resolve_local_onnx(resolved_gender, voice_model)
        wav_bytes = self._synthesize_piper(clean_text, onnx_path, resolved_tone)
        return VoiceSynthesisResult(
            audio_bytes=wav_bytes,
            mime_type="audio/wav",
            provider="piper",
            voice_model=resolved_id,
            gender=resolved_gender,
            tone=resolved_tone,
            mode="offline",
        )
