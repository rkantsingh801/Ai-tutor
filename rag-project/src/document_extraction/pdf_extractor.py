"""Core PDF raw text extraction module powered by PyMuPDF (fitz)."""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import string
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

from src.document_extraction.config import ExtractionConfig, configure_logging
from src.document_extraction.deduplicator import deduplicate_pages
from src.document_extraction.exceptions import (
    CorruptedPDFError,
    DataDirectoryError,
    EncryptedPDFError,
    PDFNotFoundError,
)
from src.document_extraction.extractors import (
    ARCHIVE_EXTENSIONS,
    AUDIO_EXTENSIONS,
    EXCEL_EXTENSIONS,
    IMAGE_EXTENSIONS,
    MARKUP_TEXT_EXTENSIONS,
    PPT_EXTENSIONS,
    VIDEO_EXTENSIONS,
    WORD_EXTENSIONS,
    extract_excel_pages,
    extract_image_pages,
    extract_markup_or_text_pages,
    extract_media_pages,
    extract_ppt_pages,
    extract_word_pages,
    extract_zip_pages,
)
from src.document_extraction.models import (
    BatchExtractionReport,
    ExtractionResult,
    PageText,
)


@dataclass(frozen=True)
class _OCRBox:
    """Normalized bounding box and text returned by EasyOCR."""

    x_min: float
    x_max: float
    y_center: float
    height: float
    text: str


def contains_rtl_script(text: str) -> bool:
    """Return True if text contains Arabic/Urdu Unicode script characters."""
    for char in text:
        code = ord(char)
        if (
            0x0600 <= code <= 0x06FF
            or 0x0750 <= code <= 0x077F
            or 0x08A0 <= code <= 0x08FF
            or 0xFB50 <= code <= 0xFDFF
            or 0xFE70 <= code <= 0xFEFF
        ):
            return True
    return False


_ENGLISH_OCR_ALLOWLIST = (
    string.ascii_letters + string.digits + " .,:-+/?!()[]{}\"'_@#%&*=<>"
)

_OLLAMA_VISION_MODEL_HINTS = (
    "llava",
    "vision",
    "-vl",
    "moondream",
    "minicpm-v",
    "bakllava",
    "gemma3",
    "pixtral",
)

_OBJECT_VISION_PROMPT = (
    "Analyze this image and extract rich factual information for search indexing and Q&A.\n"
    "Provide concise, factual plain text covering:\n"
    "1. Main Object / Landmark / Subject Name (be specific if recognizable).\n"
    "2. Category, Materials, Colors, and Distinct Visual Features.\n"
    "3. Components, Setting, and Functional Context or Significance.\n"
    "4. Any visible labels, brand names, symbols, or numbers.\n"
    "5. Key searchable terms describing this object/scene."
)


def _prepare_vision_image_bytes(image_path: Path, max_dim: int = 1280) -> tuple[bytes, str]:
    """Load, orient, resize if oversized, and JPEG-encode an image for fast VLM analysis."""
    from PIL import Image, ImageOps

    with Image.open(image_path) as im:
        oriented = ImageOps.exif_transpose(im)
        rgb = oriented.convert("RGB")
        if max(rgb.size) > max_dim:
            rgb.thumbnail((max_dim, max_dim))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88)
        return buf.getvalue(), "image/jpeg"


def _clean_english_ocr_fragment(text: str) -> str:
    """Keep printable ASCII text and drop stray punctuation/non-ASCII OCR noise."""
    ascii_only = re.sub(r"[^\x20-\x7E]+", " ", text)
    cleaned = " ".join(ascii_only.split())
    if not cleaned:
        return ""
    alnum_count = sum(1 for ch in cleaned if ch.isalnum())
    if alnum_count == 0:
        return ""
    if len(cleaned) == 1 and not cleaned.isdigit() and cleaned.lower() not in {"a", "i"}:
        return ""
    return cleaned


def format_ocr_detections(
    detections: list[Any],
    min_confidence: float = 0.0,
    english_only: bool = False,
) -> str:
    """Group OCR detections into visual lines and sort RTL/LTR fragments cleanly."""
    boxes: list[_OCRBox] = []
    for item in detections:
        if len(item) < 2:
            continue
        bbox, raw_text = item[0], item[1]
        confidence = float(item[2]) if len(item) >= 3 and item[2] is not None else 1.0
        if confidence < min_confidence:
            continue
        text = str(raw_text).strip()
        if english_only:
            text = _clean_english_ocr_fragment(text)
        if not text or not bbox:
            continue
        xs = [float(point[0]) for point in bbox]
        ys = [float(point[1]) for point in bbox]
        y_min, y_max = min(ys), max(ys)
        boxes.append(
            _OCRBox(
                x_min=min(xs),
                x_max=max(xs),
                y_center=(y_min + y_max) / 2.0,
                height=max(1.0, y_max - y_min),
                text=text,
            )
        )

    if not boxes:
        return ""

    boxes.sort(key=lambda b: b.y_center)
    lines: list[list[_OCRBox]] = []
    for box in boxes:
        if not lines:
            lines.append([box])
            continue
        current_line = lines[-1]
        avg_y = sum(item.y_center for item in current_line) / len(current_line)
        avg_h = sum(item.height for item in current_line) / len(current_line)
        if abs(box.y_center - avg_y) <= max(10.0, 0.55 * avg_h):
            current_line.append(box)
        else:
            lines.append([box])

    rendered_lines: list[str] = []
    for line in lines:
        is_rtl = (not english_only) and any(
            contains_rtl_script(item.text) for item in line
        )
        ordered = (
            sorted(line, key=lambda b: b.x_max, reverse=True)
            if is_rtl
            else sorted(line, key=lambda b: b.x_min)
        )
        rendered_lines.append(" ".join(item.text for item in ordered))

    return "\n".join(rendered_lines)


def _extract_pdf_markdown_tables(page: fitz.Page) -> list[str]:
    """Extract structured tables from a PDF page into Markdown table blocks."""
    if not hasattr(page, "find_tables"):
        return []
    try:
        finder = page.find_tables()
        tables = getattr(finder, "tables", None) or []
    except Exception:  # noqa: BLE001
        return []

    rendered: list[str] = []
    for tbl in tables:
        try:
            raw_rows = tbl.extract() or []
        except Exception:  # noqa: BLE001
            continue
        cleaned_rows: list[list[str]] = []
        for row in raw_rows:
            cells = [re.sub(r"\s+", " ", (c or "").strip()) for c in row]
            if any(cells):
                cleaned_rows.append(cells)
        if len(cleaned_rows) < 2 or max(len(r) for r in cleaned_rows) < 2:
            continue
        col_count = max(len(r) for r in cleaned_rows)
        padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
        header = "| " + " | ".join(padded[0]) + " |"
        sep = "| " + " | ".join("---" for _ in range(col_count)) + " |"
        body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
        rendered.append("\n".join([header, sep, *body]))
    return rendered


def _page_image_coverage(page: fitz.Page) -> float:
    """Return fraction of page area covered by embedded images."""
    page_area = page.rect.get_area()
    if page_area <= 0:
        return 0.0
    covered_area = 0.0
    for info in page.get_image_info():
        bbox = info.get("bbox")
        if bbox is not None:
            covered_area += (fitz.Rect(bbox) & page.rect).get_area()
    return min(1.0, covered_area / page_area)


class PDFExtractor:
    """Scans a directory and extracts deduplicated text across PDFs, docs, media, and archives."""

    def __init__(
        self,
        config: ExtractionConfig | None = None,
        logger: logging.Logger | None = None,
        ocr_reader: Any | None = None,
        whisper_model: Any | None = None,
        image_describer: Any | None = None,
    ) -> None:
        """Initialize the extractor with configuration, logging, and lazy OCR/ASR/VLM models."""
        self._config = config or ExtractionConfig.from_env()
        self._logger = logger or configure_logging(
            logs_dir=self._config.logs_dir,
            level=self._config.log_level,
        )
        self._ocr_reader = ocr_reader
        self._ocr_lock = threading.Lock()
        self._whisper_model = whisper_model
        self._whisper_lock = threading.Lock()
        self._image_describer = image_describer

    @property
    def data_dir(self) -> Path:
        """Return the configured directory containing source files."""
        return self._config.data_dir

    def _validate_data_directory(self) -> Path:
        """Ensure the configured data directory exists and is a directory."""
        if not self._config.data_dir.exists():
            raise DataDirectoryError(
                f"Data directory does not exist: {self._config.data_dir}"
            )
        if not self._config.data_dir.is_dir():
            raise DataDirectoryError(
                f"Configured data path is not a directory: {self._config.data_dir}"
            )
        return self._config.data_dir

    def _validate_pdf_path(self, file_path: Path) -> Path:
        """Validate that the target path points to an existing supported file."""
        resolved = file_path.resolve()
        if not resolved.exists() or not resolved.is_file():
            raise PDFNotFoundError(f"File not found: {file_path}")
        allowed = {ext.lower() for ext in self._config.allowed_extensions}
        if resolved.suffix.lower() not in allowed:
            raise PDFNotFoundError(
                f"Unsupported file extension '{resolved.suffix}' for {resolved.name}"
            )
        return resolved

    def scan_pdf_files(self) -> list[Path]:
        """Scan the data/ directory recursively and return sorted PDF file paths."""
        data_dir = self._validate_data_directory()
        pdf_files = sorted(
            (
                path
                for path in data_dir.rglob("*")
                if path.is_file() and path.suffix.lower() == ".pdf"
            ),
            key=lambda p: p.relative_to(data_dir).as_posix().lower(),
        )
        self._logger.info(
            "Scanned '%s': detected %d PDF file(s).", data_dir, len(pdf_files)
        )
        return pdf_files

    def scan_supported_files(self) -> list[Path]:
        """Scan the data/ directory recursively and return all supported files sorted."""
        data_dir = self._validate_data_directory()
        allowed = {ext.lower() for ext in self._config.allowed_extensions}
        files = sorted(
            (
                path
                for path in data_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in allowed
            ),
            key=lambda p: p.relative_to(data_dir).as_posix().lower(),
        )
        self._logger.info(
            "Scanned '%s': detected %d supported file(s).", data_dir, len(files)
        )
        return files

    def _get_ocr_reader(self) -> Any:
        """Lazily initialize and cache the EasyOCR reader for OCR extraction."""
        if self._ocr_reader is not None:
            return self._ocr_reader
        with self._ocr_lock:
            if self._ocr_reader is None:
                import easyocr

                self._logger.info(
                    "Initializing EasyOCR reader for languages %s...",
                    list(self._config.ocr_languages),
                )
                self._ocr_reader = easyocr.Reader(
                    list(self._config.ocr_languages),
                    gpu=False,
                    verbose=False,
                )
        return self._ocr_reader

    def _get_whisper_model(self) -> Any:
        """Lazily initialize and cache the Faster-Whisper model for audio/video transcription."""
        if self._whisper_model is not None:
            return self._whisper_model
        with self._whisper_lock:
            if self._whisper_model is None:
                from faster_whisper import WhisperModel

                self._logger.info(
                    "Initializing Faster-Whisper model '%s'...",
                    self._config.whisper_model_size,
                )
                self._whisper_model = WhisperModel(
                    self._config.whisper_model_size,
                    device="cpu",
                    compute_type="int8",
                )
        return self._whisper_model

    def _transcribe_audio(self, media_path: Path) -> str:
        """Decode and transcribe the audio stream from an audio or video file."""
        import av

        with av.open(str(media_path)) as container:
            if not container.streams.audio:
                return ""
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
            chunks: list[np.ndarray] = []
            for frame in container.decode(stream):
                for resampled in resampler.resample(frame):
                    chunks.append(resampled.to_ndarray().reshape(-1))
            for resampled in resampler.resample(None):
                chunks.append(resampled.to_ndarray().reshape(-1))

        if not chunks:
            return ""
        audio = np.concatenate(chunks).astype(np.float32, copy=False)
        model = self._get_whisper_model()
        task = "translate" if self._config.audio_translate_to_english else "transcribe"
        segments, _info = model.transcribe(audio, task=task, beam_size=3)
        lines = [seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()]
        return "\n".join(lines)

    def _page_needs_ocr(self, page: fitz.Page, raw_text: str) -> bool:
        """Return True when a page has sparse text and non-text visual content (images/drawings)."""
        if not self._config.enable_ocr_fallback:
            return False

        non_ws_count = len("".join(raw_text.split()))
        if non_ws_count >= self._config.ocr_min_text_chars:
            return False

        image_coverage = _page_image_coverage(page)
        if image_coverage >= 0.15:
            return True

        if non_ws_count < 40 and (
            image_coverage > 0.05 or len(page.get_drawings()) >= 20
        ):
            return True

        return False

    def _extract_ocr_from_array(
        self,
        img: np.ndarray,
        *,
        english_only: bool = False,
        min_confidence: float = 0.0,
        apply_watermark_filter: bool = True,
    ) -> str:
        """Run EasyOCR on a grayscale numpy image with optional filtering."""
        if apply_watermark_filter:
            threshold = self._config.ocr_watermark_threshold
            if 0 < threshold < 255:
                img = np.where(img > threshold, 255, img)

        reader = self._get_ocr_reader()
        read_kwargs: dict[str, Any] = {
            "detail": 1,
            "paragraph": False,
            "batch_size": 8,
            "canvas_size": 1280,
        }
        if english_only:
            read_kwargs["allowlist"] = _ENGLISH_OCR_ALLOWLIST

        detections = reader.readtext(img, **read_kwargs)
        return format_ocr_detections(
            detections,
            min_confidence=min_confidence,
            english_only=english_only,
        )

    def _extract_video_ocr_from_array(self, img: np.ndarray) -> str:
        """Run OCR on a sampled video frame, defaulting to English-only output."""
        return self._extract_ocr_from_array(
            img,
            english_only=self._config.video_english_only,
            min_confidence=self._config.video_ocr_min_confidence,
            apply_watermark_filter=False,
        )

    def _extract_page_with_ocr(self, page: fitz.Page) -> str:
        """Render a PDF page to grayscale and extract text via EasyOCR."""
        pix = page.get_pixmap(dpi=self._config.ocr_dpi, colorspace=fitz.csGRAY)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        return self._extract_ocr_from_array(img)

    def _extract_pdf_pages(self, resolved_path: Path) -> tuple[list[PageText], int]:
        """Extract pages from a PDF via PyMuPDF with OCR fallback for image/vector pages."""
        try:
            doc = fitz.open(resolved_path)
        except (fitz.FileDataError, RuntimeError, ValueError, OSError) as exc:
            self._logger.error(
                "Failed to open PDF '%s': %s", resolved_path.name, exc
            )
            raise CorruptedPDFError(
                f"Unable to open PDF '{resolved_path.name}': {exc}"
            ) from exc

        try:
            if doc.needs_pass:
                self._logger.warning(
                    "PDF '%s' is password-protected (encrypted).", resolved_path.name
                )
                raise EncryptedPDFError(
                    f"PDF '{resolved_path.name}' is encrypted and requires a password."
                )

            pages: list[PageText] = []
            ocr_pages = 0
            for page_index in range(doc.page_count):
                page = doc.load_page(page_index)
                page_raw_text = page.get_text("text")
                md_tables = _extract_pdf_markdown_tables(page)
                if md_tables and not self._page_needs_ocr(page, page_raw_text):
                    page_raw_text = (page_raw_text.rstrip() + "\n\n[Extracted Tables]\n" + "\n\n".join(md_tables)).strip()
                if self._page_needs_ocr(page, page_raw_text):
                    try:
                        ocr_text = self._extract_page_with_ocr(page)
                        if ocr_text.strip():
                            page_raw_text = ocr_text
                            ocr_pages += 1
                    except Exception as exc:  # noqa: BLE001
                        self._logger.warning(
                            "OCR fallback failed on '%s' page %d: %s",
                            resolved_path.name,
                            page_index + 1,
                            exc,
                        )
                pages.append(
                    PageText(
                        page_number=page_index + 1,
                        text=page_raw_text,
                        char_count=len(page_raw_text),
                    )
                )
            return pages, ocr_pages
        except EncryptedPDFError:
            raise
        except (fitz.FileDataError, RuntimeError, ValueError, OSError) as exc:
            self._logger.error(
                "Corrupted PDF content while reading '%s': %s",
                resolved_path.name,
                exc,
            )
            raise CorruptedPDFError(
                f"Corrupted PDF content in '{resolved_path.name}': {exc}"
            ) from exc
        finally:
            doc.close()

    def _describe_image_via_gemini(self, image_bytes: bytes, mime_type: str) -> str:
        """Describe an object/scene image via Cloud Gemini multimodal vision API."""
        try:
            from google import genai
            from google.genai import types
            from src.rag_pipeline.model_registry import load_gemini_api_key
        except ImportError:
            return ""

        config_dir = Path(os.getenv("CONFIG_DIR") or (self._config.project_root / "config"))
        api_key = load_gemini_api_key(config_dir=config_dir)
        if not api_key:
            return ""

        candidates = list(
            dict.fromkeys(
                [
                    self._config.gemini_vision_model,
                    "gemini-3.5-flash-lite",
                    "gemini-3-flash-preview",
                    "gemini-flash-lite-latest",
                ]
            )
        )
        client = genai.Client(api_key=api_key)
        for model_id in candidates:
            if not model_id:
                continue
            try:
                resp = client.models.generate_content(
                    model=model_id,
                    contents=[
                        types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                        _OBJECT_VISION_PROMPT,
                    ],
                )
                text = (getattr(resp, "text", None) or "").strip()
                if text:
                    self._logger.info("Described image via Gemini Vision (%s).", model_id)
                    return text
            except Exception as exc:  # noqa: BLE001
                self._logger.debug("Gemini Vision attempt (%s) failed: %s", model_id, exc)
                continue
        return ""

    def _resolve_ollama_vision_model(self, base_url: str) -> str | None:
        """Return configured or auto-detected installed Ollama vision model name."""
        configured = (self._config.ollama_vision_model or "auto").strip()
        if configured and configured.lower() != "auto":
            return configured
        try:
            req = urllib.request.Request(f"{base_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            return None

        for entry in payload.get("models", []):
            name = str(entry.get("name") or entry.get("model") or "").strip()
            lowered = name.lower()
            if name and any(hint in lowered for hint in _OLLAMA_VISION_MODEL_HINTS):
                return name
        return None

    def _describe_image_via_ollama(self, image_bytes: bytes) -> str:
        """Describe an object/scene image locally via an installed Ollama vision model."""
        base_url = (os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        model_name = self._resolve_ollama_vision_model(base_url)
        if not model_name:
            return ""

        payload = json.dumps(
            {
                "model": model_name,
                "prompt": _OBJECT_VISION_PROMPT,
                "images": [base64.b64encode(image_bytes).decode("ascii")],
                "stream": False,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                req, timeout=max(2.0, float(self._config.image_vision_timeout_sec))
            ) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = str(data.get("response") or "").strip()
            if text:
                self._logger.info("Described image via local Ollama Vision (%s).", model_name)
            return text
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            self._logger.debug("Ollama Vision (%s) failed: %s", model_name, exc)
            return ""

    def _describe_image(self, image_path: Path, preferred_mode: str | None = None) -> str:
        """Extract visual object descriptions via injected stub, local Ollama, or Gemini Vision."""
        cfg_mode = (self._config.image_vision_mode or "auto").strip().lower()
        if not self._config.enable_image_vision or cfg_mode == "off":
            return ""

        if self._image_describer is not None:
            if callable(self._image_describer):
                return str(self._image_describer(image_path) or "").strip()
            if hasattr(self._image_describer, "describe"):
                return str(self._image_describer.describe(image_path) or "").strip()
            return ""

        try:
            img_bytes, mime_type = _prepare_vision_image_bytes(image_path)
        except Exception as exc:  # noqa: BLE001
            self._logger.debug("Could not encode image '%s' for vision: %s", image_path.name, exc)
            return ""

        hint = (preferred_mode or cfg_mode).strip().lower()
        if cfg_mode == "offline":
            order = ("ollama",)
        elif cfg_mode == "online":
            order = ("gemini", "ollama")
        elif hint == "offline":
            order = ("ollama", "gemini")
        else:
            order = ("gemini", "ollama")

        for provider in order:
            text = (
                self._describe_image_via_gemini(img_bytes, mime_type)
                if provider == "gemini"
                else self._describe_image_via_ollama(img_bytes)
            )
            if text:
                return text
        return ""

    def _extract_pages_for_path(
        self, resolved_path: Path, depth: int = 0, vision_mode: str | None = None
    ) -> tuple[list[PageText], int]:
        """Dispatch extraction by file extension and return raw pages plus OCR page count."""
        suffix = resolved_path.suffix.lower()
        if suffix == ".pdf":
            return self._extract_pdf_pages(resolved_path)
        if suffix in WORD_EXTENSIONS:
            return extract_word_pages(resolved_path, self._config, self._logger), 0
        if suffix in PPT_EXTENSIONS:
            return extract_ppt_pages(resolved_path, self._config, self._logger), 0
        if suffix in EXCEL_EXTENSIONS:
            return extract_excel_pages(resolved_path, self._config, self._logger), 0
        if suffix in MARKUP_TEXT_EXTENSIONS:
            return extract_markup_or_text_pages(resolved_path), 0
        if suffix in IMAGE_EXTENSIONS:
            pages = extract_image_pages(
                resolved_path,
                self._extract_ocr_from_array,
                config=self._config,
                logger=self._logger,
                describe_image_fn=lambda p: self._describe_image(p, preferred_mode=vision_mode),
            )
            return pages, len(pages)
        if suffix in VIDEO_EXTENSIONS or suffix in AUDIO_EXTENSIONS:
            pages = extract_media_pages(
                resolved_path,
                self._config,
                self._logger,
                self._extract_video_ocr_from_array,
                self._transcribe_audio,
            )
            return pages, 0
        if suffix in ARCHIVE_EXTENSIONS:
            pages = extract_zip_pages(
                resolved_path,
                self._config,
                self._logger,
                lambda p, d: self._extract_pages_for_path(p, depth=d, vision_mode=vision_mode)[0],
                depth=depth,
            )
            return pages, 0

        raise PDFNotFoundError(
            f"Unsupported file extension '{resolved_path.suffix}' for {resolved_path.name}"
        )

    def extract_file(
        self, file_path: Path, vision_mode: str | None = None
    ) -> ExtractionResult:
        """Extract deduplicated text from a supported document, media, or archive file.

        Raises:
            PDFNotFoundError: If the file does not exist or has an unsupported extension.
            EncryptedPDFError: If an encrypted PDF requires a password to read.
            CorruptedPDFError: If the file is empty, malformed, or unreadable.
        """
        resolved_path = self._validate_pdf_path(file_path)
        file_size = resolved_path.stat().st_size

        if file_size == 0:
            raise CorruptedPDFError(f"File is empty (0 bytes): {resolved_path.name}")

        self._logger.info(
            "Starting extraction for '%s' (%d bytes).", resolved_path.name, file_size
        )

        pages, ocr_pages = self._extract_pages_for_path(
            resolved_path, vision_mode=vision_mode
        )
        if self._config.deduplicate_text:
            pages = deduplicate_pages(pages)

        combined_raw_text = "\n".join(page.text for page in pages if page.text)
        result = ExtractionResult(
            filename=self._relative_name(resolved_path),
            file_path=resolved_path,
            file_size_bytes=file_size,
            page_count=len(pages),
            raw_text=combined_raw_text,
            pages=pages,
            status="success",
        )
        self._logger.info(
            "Extracted '%s': %d section(s), %d character(s)%s.",
            result.filename,
            result.page_count,
            result.char_count,
            f" (OCR on {ocr_pages} page(s))" if ocr_pages else "",
        )
        return result

    def extract_file_safe(
        self, pdf_path: Path, vision_mode: str | None = None
    ) -> ExtractionResult:
        """Extract raw text from a PDF, returning a structured error result on failure."""
        file_size = pdf_path.stat().st_size if pdf_path.exists() and pdf_path.is_file() else 0
        display_name = self._relative_name(pdf_path)
        try:
            return self.extract_file(pdf_path, vision_mode=vision_mode)
        except EncryptedPDFError as exc:
            return ExtractionResult(
                filename=display_name,
                file_path=pdf_path,
                file_size_bytes=file_size,
                page_count=0,
                raw_text="",
                status="encrypted",
                error_message=str(exc),
            )
        except CorruptedPDFError as exc:
            return ExtractionResult(
                filename=display_name,
                file_path=pdf_path,
                file_size_bytes=file_size,
                page_count=0,
                raw_text="",
                status="corrupted",
                error_message=str(exc),
            )
        except PDFNotFoundError as exc:
            self._logger.warning("PDF lookup failed for '%s': %s", pdf_path, exc)
            return ExtractionResult(
                filename=display_name,
                file_path=pdf_path,
                file_size_bytes=file_size,
                page_count=0,
                raw_text="",
                status="error",
                error_message=str(exc),
            )
        except Exception as exc:  # noqa: BLE001
            self._logger.exception(
                "Unexpected error extracting '%s': %s", pdf_path.name, exc
            )
            return ExtractionResult(
                filename=display_name,
                file_path=pdf_path,
                file_size_bytes=file_size,
                page_count=0,
                raw_text="",
                status="error",
                error_message=f"Unexpected extraction error: {exc}",
            )

    def extract_all(self) -> BatchExtractionReport:
        """Scan the data/ directory and safely extract text from all supported files."""
        files = self.scan_supported_files()
        results = [self.extract_file_safe(file_path) for file_path in files]
        succeeded = sum(1 for item in results if item.is_success)
        failed = len(results) - succeeded

        self._logger.info(
            "Batch extraction complete: %d total, %d succeeded, %d failed.",
            len(results),
            succeeded,
            failed,
        )
        return BatchExtractionReport(
            data_directory=self._config.data_dir,
            total_files=len(results),
            succeeded=succeeded,
            failed=failed,
            results=results,
        )

    def _relative_name(self, pdf_path: Path) -> str:
        """Return path relative to data_dir when inside it, otherwise file name."""
        try:
            return pdf_path.resolve().relative_to(self._config.data_dir.resolve()).as_posix()
        except ValueError:
            return pdf_path.name


DocumentExtractor = PDFExtractor


if __name__ == "__main__":
    _cfg = ExtractionConfig.from_env()
    _log = configure_logging(logs_dir=_cfg.logs_dir, level=_cfg.log_level)
    _extractor = PDFExtractor(config=_cfg, logger=_log)
    _report = _extractor.extract_all()
    _log.info(
        "CLI summary -> total=%d succeeded=%d failed=%d",
        _report.total_files,
        _report.succeeded,
        _report.failed,
    )
