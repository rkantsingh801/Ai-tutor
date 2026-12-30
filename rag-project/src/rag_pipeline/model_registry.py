"""Model discovery & hybrid runtime registry for Offline (Local) and Online (Gemini) RAG."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

EMBEDDING_NAME_HINTS = (
    "embed",
    "bge-",
    "minilm",
    "e5-",
    "gte-",
    "nomic",
    "mxbai",
    "arctic-embed",
    "paraphrase",
    "text-embedding",
)

SPEECH_NAME_HINTS = ("whisper", "faster-whisper")
TRANSLATION_NAME_HINTS = ("nllb", "opus-mt", "mbart", "m2m100", "translate")

FASTEMBED_DIR_TO_MODEL = {
    "models--qdrant--bge-small-en-v1.5-onnx-q": "BAAI/bge-small-en-v1.5",
    "models--qdrant--bge-small-en-v1.5-onnx": "BAAI/bge-small-en-v1.5",
    "models--baai--bge-small-en-v1.5": "BAAI/bge-small-en-v1.5",
    "models--qdrant--bge-base-en-v1.5-onnx-q": "BAAI/bge-base-en-v1.5",
    "models--qdrant--bge-base-en-v1.5-onnx": "BAAI/bge-base-en-v1.5",
    "models--qdrant--all-minilm-l6-v2-onnx": "sentence-transformers/all-MiniLM-L6-v2",
    "models--sentence-transformers--all-minilm-l6-v2": "sentence-transformers/all-MiniLM-L6-v2",
    "models--intfloat--multilingual-e5-large": "intfloat/multilingual-e5-large",
}

DEFAULT_GEMINI_LLMS = [
    ("gemini-3.5-flash-lite", "Gemini 3.5 Flash Lite (Recommended)"),
    ("gemini-3-flash-preview", "Gemini 3 Flash Preview"),
    ("gemini-flash-lite-latest", "Gemini Flash Lite Latest"),
    ("gemini-flash-latest", "Gemini Flash Latest"),
]

DEFAULT_GEMINI_EMBEDDINGS = [
    ("gemini-embedding-001", "Gemini Embedding 001"),
    ("gemini-embedding-2", "Gemini Embedding 2"),
]


def _format_size(num_bytes: int | None) -> str | None:
    if num_bytes is None or num_bytes <= 0:
        return None
    units = ("B", "KB", "MB", "GB", "TB")
    size = float(num_bytes)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return None


def _parse_size_str(raw: str) -> int | None:
    match = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(B|KB|MB|GB|TB)\s*$", raw, re.IGNORECASE)
    if not match:
        return None
    val = float(match.group(1))
    unit = match.group(2).upper()
    scale = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4}[unit]
    return int(val * scale)


def _dir_size_bytes(path: Path) -> int:
    total = 0
    try:
        for entry in path.rglob("*"):
            if entry.is_file():
                try:
                    total += entry.stat().st_size
                except OSError:
                    continue
    except OSError:
        return 0
    return total


def mask_api_key(api_key: str | None) -> str | None:
    """Return a masked preview of an API key, never exposing the full secret."""
    if not api_key:
        return None
    cleaned = api_key.strip()
    if len(cleaned) <= 8:
        return "*" * len(cleaned)
    return f"{cleaned[:4]}...{cleaned[-4:]}"


def _parse_key_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" in stripped:
            key_name, value = stripped.split("=", 1)
            if key_name.strip() in {"GEMINI_API_KEY", "GOOGLE_API_KEY", "API_KEY"}:
                candidate = value.strip().strip('"').strip("'")
                if candidate:
                    return candidate
        else:
            candidate = stripped.strip('"').strip("'")
            if candidate:
                return candidate
    return None


def load_gemini_api_key(
    config_dir: Path | str | None = None,
    api_key_file: Path | str | None = None,
) -> str | None:
    """Load the Gemini API key from config/api-key.txt or environment variables."""
    if api_key_file is not None:
        return _parse_key_file(Path(api_key_file))

    resolved_dir = Path(config_dir or os.environ.get("CONFIG_DIR", "config"))
    file_key = _parse_key_file(resolved_dir / "api-key.txt")
    if file_key:
        return file_key

    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    return None


@dataclass(slots=True)
class DetectedModel:
    """Descriptor for an installed local model or available cloud model."""

    id: str
    name: str
    provider: str
    mode: str  # "offline" | "online"
    capability: str  # "llm" | "embedding" | "speech"
    installed: bool = True
    source: str = ""
    size_bytes: int | None = None
    size_human: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _classify_model_capability(model_id: str) -> str:
    lowered = model_id.lower()
    if any(hint in lowered for hint in SPEECH_NAME_HINTS):
        return "speech"
    if any(hint in lowered for hint in TRANSLATION_NAME_HINTS):
        return "translation"
    if any(hint in lowered for hint in EMBEDDING_NAME_HINTS):
        return "embedding"
    return "llm"


class ModelRegistry:
    """Discovers local Ollama + cached ONNX/HF models and cloud Gemini models."""

    def __init__(
        self,
        config_dir: Path | str | None = None,
        ollama_base_url: str | None = None,
        cache_dirs: list[Path | str] | None = None,
        voices_dir: Path | str | None = None,
        timeout_seconds: float = 2.0,
    ) -> None:
        self.config_dir = Path(config_dir or os.environ.get("CONFIG_DIR", "config"))
        self.voices_dir = Path(
            voices_dir or os.environ.get("VOICE_MODELS_DIR") or "models/voices"
        )
        self.ollama_base_url = (
            ollama_base_url or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434"
        ).rstrip("/")
        if cache_dirs is not None:
            self.cache_dirs = [Path(p) for p in cache_dirs]
        else:
            candidates = [
                os.environ.get("FASTEMBED_CACHE_PATH"),
                "/tmp/fastembed_cache",
                str(Path.home() / ".cache" / "fastembed"),
                str(Path.home() / ".cache" / "huggingface" / "hub"),
            ]
            self.cache_dirs = [Path(c) for c in candidates if c]
        self.timeout_seconds = timeout_seconds
        self._last_snapshot: dict[str, Any] | None = None
        self._last_refresh_at: float = 0.0

    def detect_ollama_models(self) -> tuple[list[DetectedModel], dict[str, Any]]:
        """Detect installed Ollama models via HTTP API, with CLI fallback."""
        models: dict[str, DetectedModel] = {}
        status: dict[str, Any] = {
            "available": False,
            "base_url": self.ollama_base_url,
            "source": None,
            "error": None,
        }

        url = f"{self.ollama_base_url}/api/tags"
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            status["available"] = True
            status["source"] = "api"
            for entry in payload.get("models", []):
                model_id = str(entry.get("name") or entry.get("model") or "").strip()
                if not model_id:
                    continue
                size_bytes = entry.get("size")
                details = entry.get("details") or {}
                capability = _classify_model_capability(model_id)
                models[model_id] = DetectedModel(
                    id=model_id,
                    name=model_id,
                    provider="ollama",
                    mode="offline",
                    capability=capability,
                    installed=True,
                    source="ollama_api",
                    size_bytes=int(size_bytes) if isinstance(size_bytes, (int, float)) else None,
                    size_human=_format_size(int(size_bytes)) if isinstance(size_bytes, (int, float)) else None,
                    details={
                        "family": details.get("family"),
                        "parameter_size": details.get("parameter_size"),
                        "quantization_level": details.get("quantization_level"),
                    },
                )
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            status["error"] = str(exc)

        if not models:
            try:
                proc = subprocess.run(
                    ["ollama", "list"],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    status["available"] = True
                    status["source"] = "cli"
                    status["error"] = None
                    for line in proc.stdout.splitlines()[1:]:
                        parts = re.split(r"\s{2,}", line.strip())
                        if not parts or not parts[0]:
                            continue
                        model_id = parts[0].strip()
                        size_bytes = _parse_size_str(parts[2]) if len(parts) > 2 else None
                        models[model_id] = DetectedModel(
                            id=model_id,
                            name=model_id,
                            provider="ollama",
                            mode="offline",
                            capability=_classify_model_capability(model_id),
                            installed=True,
                            source="ollama_cli",
                            size_bytes=size_bytes,
                            size_human=parts[2].strip() if len(parts) > 2 else _format_size(size_bytes),
                            details={},
                        )
            except (OSError, subprocess.SubprocessError) as exc:
                if not status["error"]:
                    status["error"] = str(exc)

        return list(models.values()), status

    def detect_cached_local_models(self) -> list[DetectedModel]:
        """Scan local FastEmbed and HuggingFace hub caches for downloaded models."""
        discovered: dict[str, DetectedModel] = {}
        seen_paths: set[Path] = set()

        for cache_dir in self.cache_dirs:
            try:
                resolved = cache_dir.resolve()
            except OSError:
                resolved = cache_dir
            if resolved in seen_paths or not cache_dir.is_dir():
                continue
            seen_paths.add(resolved)

            try:
                children = sorted(cache_dir.iterdir())
            except OSError:
                continue

            for child in children:
                if not child.is_dir() or not child.name.startswith("models--"):
                    continue
                key = child.name.lower()
                mapped_id = FASTEMBED_DIR_TO_MODEL.get(key)
                if mapped_id is None:
                    raw = child.name[len("models--") :]
                    parts = raw.split("--", 1)
                    mapped_id = f"{parts[0]}/{parts[1]}" if len(parts) == 2 else raw

                capability = _classify_model_capability(mapped_id)
                is_fastembed = "fastembed" in str(cache_dir).lower() or key in FASTEMBED_DIR_TO_MODEL
                provider = "fastembed" if is_fastembed and capability == "embedding" else "huggingface"
                size_bytes = _dir_size_bytes(child)

                existing = discovered.get(mapped_id)
                if existing is not None and (existing.size_bytes or 0) >= size_bytes:
                    continue

                discovered[mapped_id] = DetectedModel(
                    id=mapped_id,
                    name=mapped_id,
                    provider=provider,
                    mode="offline",
                    capability=capability,
                    installed=True,
                    source="fastembed_cache" if provider == "fastembed" else "huggingface_cache",
                    size_bytes=size_bytes or None,
                    size_human=_format_size(size_bytes),
                    details={"cache_path": str(child)},
                )

        # Ensure default FastEmbed identifier is selectable if ONNX cache is empty or uses default cache
        if not any(m.provider == "fastembed" and m.capability == "embedding" for m in discovered.values()):
            discovered.setdefault(
                "BAAI/bge-small-en-v1.5",
                DetectedModel(
                    id="BAAI/bge-small-en-v1.5",
                    name="BAAI/bge-small-en-v1.5 (FastEmbed Default)",
                    provider="fastembed",
                    mode="offline",
                    capability="embedding",
                    installed=False,
                    source="fastembed_default",
                    details={"note": "Downloaded automatically on first FastEmbed use"},
                ),
            )

        return list(discovered.values())

    def detect_gemini_models(
        self,
        api_key: str | None,
        fetch_remote: bool = False,
    ) -> tuple[list[DetectedModel], dict[str, Any]]:
        """Return available Cloud Gemini models, optionally querying the live Gemini API."""
        status: dict[str, Any] = {
            "configured": bool(api_key),
            "key_preview": mask_api_key(api_key),
            "key_source": "config/api-key.txt"
            if (self.config_dir / "api-key.txt").is_file()
            else ("environment" if api_key else None),
            "live_checked": False,
            "reachable": False,
            "error": None,
        }

        models: dict[str, DetectedModel] = {}
        for model_id, display in DEFAULT_GEMINI_LLMS:
            models[model_id] = DetectedModel(
                id=model_id,
                name=display,
                provider="gemini",
                mode="online",
                capability="llm",
                installed=bool(api_key),
                source="gemini_catalog",
            )
        for model_id, display in DEFAULT_GEMINI_EMBEDDINGS:
            models[model_id] = DetectedModel(
                id=model_id,
                name=display,
                provider="gemini",
                mode="online",
                capability="embedding",
                installed=bool(api_key),
                source="gemini_catalog",
            )

        if api_key and fetch_remote:
            try:
                from google import genai

                client = genai.Client(api_key=api_key)
                remote_models = list(client.models.list())
                status["live_checked"] = True
                status["reachable"] = True
                for remote in remote_models:
                    raw_name = getattr(remote, "name", "") or ""
                    clean_id = raw_name.removeprefix("models/")
                    if not clean_id:
                        continue
                    lowered = clean_id.lower()
                    if "embed" in lowered:
                        capability = "embedding"
                    elif any(tag in lowered for tag in ("gemini", "gemma")):
                        if any(
                            skip in lowered
                            for skip in (
                                "tts",
                                "image",
                                "robotics",
                                "computer-use",
                                "native-audio",
                                "live-preview",
                                "customtools",
                            )
                        ):
                            continue
                        capability = "llm"
                    else:
                        continue
                    display = getattr(remote, "display_name", None) or clean_id
                    models[clean_id] = DetectedModel(
                        id=clean_id,
                        name=display,
                        provider="gemini",
                        mode="online",
                        capability=capability,
                        installed=True,
                        source="gemini_api",
                    )
            except Exception as exc:  # noqa: BLE001
                status["live_checked"] = True
                status["reachable"] = False
                status["error"] = str(exc)

        return list(models.values()), status

    def detect_voice_models(self, online_configured: bool) -> tuple[list[DetectedModel], dict[str, Any]]:
        """Detect installed local Piper ONNX voices and Cloud Gemini TTS voice options."""
        from .voice_engine import VoiceSynthesisService

        voice_svc = VoiceSynthesisService(voices_dir=self.voices_dir)
        catalog = voice_svc.list_voice_profiles(online_configured=online_configured)
        detected: list[DetectedModel] = []
        for entry in catalog["offline"]:
            detected.append(
                DetectedModel(
                    id=entry["id"],
                    name=entry["name"],
                    provider="piper",
                    mode="offline",
                    capability="tts",
                    installed=True,
                    source="piper_onnx",
                    size_bytes=entry.get("size_bytes"),
                    size_human=entry.get("size_human"),
                    details={"gender": entry["gender"], "path": entry["path"]},
                )
            )
        for entry in catalog["online"]:
            detected.append(
                DetectedModel(
                    id=entry["id"],
                    name=entry["name"],
                    provider="gemini-tts",
                    mode="online",
                    capability="tts",
                    installed=bool(online_configured),
                    source="gemini_tts_catalog",
                    details={"gender": entry["gender"], "tone": entry["tone"]},
                )
            )
        return detected, catalog

    def discover(self, *, force_refresh: bool = False, fetch_remote_gemini: bool = False) -> dict[str, Any]:
        """Return full inventory of detected offline & online models and runtime recommendations."""
        now = time.monotonic()
        if (
            not force_refresh
            and not fetch_remote_gemini
            and self._last_snapshot is not None
            and (now - self._last_refresh_at) < 15.0
        ):
            return self._last_snapshot

        api_key = load_gemini_api_key(config_dir=self.config_dir)
        ollama_models, ollama_status = self.detect_ollama_models()
        cached_models = self.detect_cached_local_models()
        gemini_models, gemini_status = self.detect_gemini_models(
            api_key=api_key,
            fetch_remote=fetch_remote_gemini,
        )
        voice_models, voice_catalog = self.detect_voice_models(bool(api_key))

        all_models = ollama_models + cached_models + gemini_models + voice_models

        offline_llms = [m for m in all_models if m.mode == "offline" and m.capability == "llm"]
        offline_embeddings = [m for m in all_models if m.mode == "offline" and m.capability == "embedding"]
        online_llms = [m for m in all_models if m.mode == "online" and m.capability == "llm"]
        online_embeddings = [m for m in all_models if m.mode == "online" and m.capability == "embedding"]
        speech_models = [m for m in all_models if m.capability == "speech"]
        tts_models = [m for m in all_models if m.capability == "tts"]

        default_offline_emb = (
            os.environ.get("RAG_OFFLINE_EMBEDDING_MODEL", "").strip()
            or next(
                (m.id for m in offline_embeddings if m.id == "BAAI/bge-small-en-v1.5" and m.installed),
                offline_embeddings[0].id if offline_embeddings else "BAAI/bge-small-en-v1.5",
            )
        )
        default_offline_llm = (
            os.environ.get("RAG_OFFLINE_LLM_MODEL", "").strip()
            or (offline_llms[0].id if offline_llms else "")
        )
        default_online_emb = (
            os.environ.get("RAG_ONLINE_EMBEDDING_MODEL", "").strip()
            or next(
                (m.id for m in online_embeddings if m.id == "gemini-embedding-001"),
                online_embeddings[0].id if online_embeddings else "gemini-embedding-001",
            )
        )
        default_online_llm = (
            os.environ.get("RAG_ONLINE_LLM_MODEL", "").strip()
            or next(
                (m.id for m in online_llms if m.id == "gemini-3.5-flash-lite"),
                online_llms[0].id if online_llms else "gemini-3.5-flash-lite",
            )
        )

        recommended_mode = "online" if gemini_status["configured"] and not offline_llms else "offline"

        snapshot = {
            "recommended_mode": recommended_mode,
            "ollama": ollama_status,
            "gemini": gemini_status,
            "voices": voice_catalog,
            "defaults": {
                "offline": {
                    "embedding_model": default_offline_emb,
                    "llm_model": default_offline_llm,
                },
                "online": {
                    "embedding_model": default_online_emb,
                    "llm_model": default_online_llm,
                },
            },
            "models": {
                "all": [m.to_dict() for m in all_models],
                "offline_llms": [m.to_dict() for m in offline_llms],
                "offline_embeddings": [m.to_dict() for m in offline_embeddings],
                "online_llms": [m.to_dict() for m in online_llms],
                "online_embeddings": [m.to_dict() for m in online_embeddings],
                "speech": [m.to_dict() for m in speech_models],
                "tts": [m.to_dict() for m in tts_models],
            },
            "counts": {
                "offline_llms": len(offline_llms),
                "offline_embeddings": len(offline_embeddings),
                "online_llms": len(online_llms),
                "online_embeddings": len(online_embeddings),
                "speech": len(speech_models),
                "tts": len(tts_models),
                "total_installed_local": len([m for m in all_models if m.mode == "offline" and m.installed]),
            },
        }
        self._last_snapshot = snapshot
        self._last_refresh_at = now
        return snapshot
