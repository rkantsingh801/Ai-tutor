"""Independent performance testing server and benchmark runner for extractors.py."""

from __future__ import annotations

import codecs
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

TESTING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTING_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.document_extraction import extractors  # noqa: E402
from src.document_extraction.config import ExtractionConfig  # noqa: E402
from src.document_extraction.deduplicator import deduplicate_pages  # noqa: E402
from src.document_extraction.exceptions import DocumentExtractionError  # noqa: E402
from src.document_extraction.models import PageText  # noqa: E402
from src.document_extraction.pdf_extractor import PDFExtractor  # noqa: E402

TEXT_NATIVE_EXTENSIONS = extractors.MARKUP_TEXT_EXTENSIONS | frozenset({".csv", ".tsv"})
CONTAINER_EXTENSIONS = (
    frozenset({".pdf"})
    | extractors.WORD_EXTENSIONS
    | extractors.PPT_EXTENSIONS
    | (extractors.EXCEL_EXTENSIONS - frozenset({".csv", ".tsv"}))
    | extractors.ARCHIVE_EXTENSIONS
)
SUPPORTED_EXTENSIONS = (
    frozenset({".pdf"})
    | extractors.WORD_EXTENSIONS
    | extractors.PPT_EXTENSIONS
    | extractors.EXCEL_EXTENSIONS
    | extractors.MARKUP_TEXT_EXTENSIONS
    | extractors.IMAGE_EXTENSIONS
    | extractors.VIDEO_EXTENSIONS
    | extractors.AUDIO_EXTENSIONS
    | extractors.ARCHIVE_EXTENSIONS
)


def _configure_testing_logger(log_path: Path) -> logging.Logger:
    """Configure console and rotating file logging for the testing module."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("document_extraction_testing")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        filename=log_path,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    logger.propagate = False
    return logger


def format_file_size(size_bytes: int) -> str:
    """Convert raw byte size into a human-readable string."""
    if size_bytes <= 0:
        return "0 B"
    units = ("B", "KB", "MB", "GB")
    value = float(size_bytes)
    idx = 0
    while value >= 1024.0 and idx < len(units) - 1:
        value /= 1024.0
        idx += 1
    return f"{int(value)} {units[idx]}" if idx == 0 else f"{value:.2f} {units[idx]}"


def detect_file_category(extension: str) -> str:
    """Return a human-friendly category label for a file extension."""
    ext = extension.lower()
    if ext == ".pdf":
        return "PDF Document"
    if ext in extractors.WORD_EXTENSIONS:
        return "Word Document"
    if ext in extractors.PPT_EXTENSIONS:
        return "PowerPoint Presentation"
    if ext in extractors.EXCEL_EXTENSIONS:
        return "Spreadsheet / CSV"
    if ext in extractors.MARKUP_TEXT_EXTENSIONS:
        return "XML / HTML / Text"
    if ext in extractors.IMAGE_EXTENSIONS:
        return "Image"
    if ext in extractors.VIDEO_EXTENSIONS:
        return "Video"
    if ext in extractors.AUDIO_EXTENSIONS:
        return "Audio"
    if ext in extractors.ARCHIVE_EXTENSIONS:
        return "ZIP Archive"
    return "Unsupported"


def _count_text_file_stats(file_path: Path) -> tuple[int, int]:
    """Stream-count characters and words in a text-native file without loading all at once."""
    chunk_size = 64 * 1024
    raw_head = b""
    with file_path.open("rb") as fh:
        raw_head = fh.read(chunk_size)

    # Probe encoding on the first chunk using extractors.decode_text_bytes fallback order.
    encoding = "utf-8"
    for candidate in ("utf-8", "utf-8-sig", "cp1256", "latin-1"):
        try:
            raw_head.decode(candidate)
            encoding = candidate
            break
        except UnicodeDecodeError:
            continue

    decoder = codecs.getincrementaldecoder(encoding)(errors="replace")
    total_chars = 0
    total_words = 0
    in_word = False

    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            text = decoder.decode(chunk, final=False)
            total_chars += len(text)
            for ch in text:
                if ch.isspace():
                    in_word = False
                elif not in_word:
                    total_words += 1
                    in_word = True
        tail = decoder.decode(b"", final=True)
        if tail:
            total_chars += len(tail)
            for ch in tail:
                if ch.isspace():
                    in_word = False
                elif not in_word:
                    total_words += 1
                    in_word = True

    return total_chars, total_words


def _extract_raw_pages_via_engine(
    file_path: Path,
    engine: PDFExtractor,
    config: ExtractionConfig,
    logger: logging.Logger,
    depth: int = 0,
) -> list[PageText]:
    """Dispatch extraction directly to functions in extractors.py (and PDF/OCR on engine)."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        pages, _ocr_count = engine._extract_pdf_pages(file_path)
        return pages
    if suffix in extractors.WORD_EXTENSIONS:
        return extractors.extract_word_pages(file_path, config, logger)
    if suffix in extractors.PPT_EXTENSIONS:
        return extractors.extract_ppt_pages(file_path, config, logger)
    if suffix in extractors.EXCEL_EXTENSIONS:
        return extractors.extract_excel_pages(file_path, config, logger)
    if suffix in extractors.MARKUP_TEXT_EXTENSIONS:
        return extractors.extract_markup_or_text_pages(file_path)
    if suffix in extractors.IMAGE_EXTENSIONS:
        return extractors.extract_image_pages(
            file_path,
            engine._extract_ocr_from_array,
            config=config,
            logger=logger,
            describe_image_fn=engine._describe_image,
        )
    if suffix in extractors.VIDEO_EXTENSIONS or suffix in extractors.AUDIO_EXTENSIONS:
        return extractors.extract_media_pages(
            file_path,
            config,
            logger,
            engine._extract_video_ocr_from_array,
            engine._transcribe_audio,
        )
    if suffix in extractors.ARCHIVE_EXTENSIONS:
        return extractors.extract_zip_pages(
            file_path,
            config,
            logger,
            lambda nested_path, next_depth: _extract_raw_pages_via_engine(
                nested_path, engine, config, logger, depth=next_depth
            ),
            depth=depth,
        )
    raise ValueError(f"Unsupported file extension '{suffix or '(none)'}'.")


def _compute_original_stats(
    file_path: Path,
    suffix: str,
    raw_pages: list[PageText] | None,
    reference_text: str,
) -> tuple[int | None, int | None, str]:
    """Determine original content character/word counts when available."""
    if reference_text.strip():
        return len(reference_text), len(reference_text.split()), "reference_text"

    if suffix in TEXT_NATIVE_EXTENSIONS:
        chars, words = _count_text_file_stats(file_path)
        return chars, words, "raw_file_text"

    if suffix in CONTAINER_EXTENSIONS and raw_pages is not None:
        raw_combined = "\n".join(page.text for page in raw_pages if page.text)
        return len(raw_combined), len(raw_combined.split()), "pre_dedup_document_text"

    return None, None, "unavailable_for_binary_media"


def _next_document_id(reports_dir: Path) -> str:
    """Return sequential document_id (e.g. doc_001) based on saved reports."""
    existing = len(list(reports_dir.glob("report_*.json"))) if reports_dir.exists() else 0
    return f"doc_{existing + 1:03d}"


def _build_extracted_document(
    document_id: str,
    file_path: Path,
    original_filename: str,
    suffix: str,
    pages: list[PageText],
    source: str = "upload",
) -> dict[str, Any]:
    """Build the canonical multi-page extracted JSON document payload."""
    if file_path.exists():
        created_date = datetime.fromtimestamp(
            file_path.stat().st_mtime, tz=timezone.utc
        ).strftime("%Y-%m-%d")
    else:
        created_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    return {
        "document_id": document_id,
        "file_name": original_filename,
        "file_type": suffix.lstrip(".") or "unknown",
        "pages": [
            {
                "page_number": page.page_number,
                "text": page.text,
            }
            for page in pages
        ],
        "metadata": {
            "total_pages": len(pages),
            "created_date": created_date,
            "source": source,
        },
    }


def _save_report(
    reports_dir: Path,
    filename_stem: str,
    payload: dict[str, Any],
) -> tuple[Path, Path]:
    """Persist the benchmark report JSON and standalone extracted document JSON."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    safe_stem = secure_filename(filename_stem) or "file"
    report_path = reports_dir / f"report_{timestamp}_{safe_stem}.json"

    extracted_doc = dict(payload.get("extracted_document") or {})
    doc_id = str(extracted_doc.get("document_id") or "doc_001")
    document_path = reports_dir / f"{doc_id}_{safe_stem}.json"
    document_path.write_text(
        json.dumps(extracted_doc, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    report_payload = dict(payload)
    # Keep saved performance reports compact when huge documents are tested.
    extracted_text = str(report_payload.pop("extracted_text", ""))
    report_payload["extracted_text_preview"] = extracted_text[:50_000]
    report_payload["extracted_text_truncated_in_report"] = len(extracted_text) > 50_000
    report_payload.pop("extracted_document", None)
    report_payload["document_filename"] = document_path.name
    report_payload["report_filename"] = report_path.name
    report_path.write_text(
        json.dumps(report_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report_path, document_path


def run_extraction_benchmark(
    file_path: Path,
    original_filename: str,
    reports_dir: Path,
    engine: PDFExtractor,
    config: ExtractionConfig,
    logger: logging.Logger,
    reference_text: str = "",
) -> dict[str, Any]:
    """Run extraction via extractors.py, measure performance, and save JSON report."""
    suffix = Path(original_filename).suffix.lower() or file_path.suffix.lower()
    file_size = file_path.stat().st_size if file_path.exists() else 0
    file_type = detect_file_category(suffix)

    started_at = datetime.now(timezone.utc).isoformat()
    start_perf = time.perf_counter()

    raw_pages: list[PageText] | None = None
    final_pages: list[PageText] = []
    extracted_text = ""
    section_count = 0
    status = "Success"
    error_details: str | None = None

    try:
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file extension '{suffix or '(none)'}' for '{original_filename}'."
            )
        if file_size == 0:
            raise ValueError(f"Uploaded file '{original_filename}' is empty (0 bytes).")

        raw_pages = _extract_raw_pages_via_engine(file_path, engine, config, logger)
        final_pages = deduplicate_pages(raw_pages) if config.deduplicate_text else raw_pages
        section_count = len(final_pages)
        extracted_text = "\n".join(page.text for page in final_pages if page.text)
    except (DocumentExtractionError, ValueError, OSError, RuntimeError) as exc:
        status = "Failed"
        error_details = f"{type(exc).__name__}: {exc}"
        logger.warning("Benchmark failed for '%s': %s", original_filename, error_details)
    except Exception as exc:  # noqa: BLE001
        status = "Failed"
        error_details = f"{type(exc).__name__}: {exc}"
        logger.exception("Unexpected benchmark failure for '%s': %s", original_filename, exc)

    elapsed_sec = time.perf_counter() - start_perf

    orig_chars: int | None = None
    orig_words: int | None = None
    orig_source = "unavailable"
    try:
        if file_path.exists() and file_size > 0:
            orig_chars, orig_words, orig_source = _compute_original_stats(
                file_path, suffix, raw_pages, reference_text
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not compute original stats for '%s': %s", original_filename, exc)

    extracted_chars = len(extracted_text)
    extracted_words = len(extracted_text.split()) if extracted_text else 0

    extraction_pct: float | None = None
    if status == "Success" and orig_chars is not None and orig_chars > 0:
        extraction_pct = round((extracted_chars / orig_chars) * 100.0, 2)

    document_id = _next_document_id(reports_dir)
    extracted_document = _build_extracted_document(
        document_id=document_id,
        file_path=file_path,
        original_filename=original_filename,
        suffix=suffix,
        pages=final_pages,
        source="upload",
    )

    result: dict[str, Any] = {
        "tested_at": started_at,
        "document_id": document_id,
        "file_name": original_filename,
        "file_extension": suffix or "(none)",
        "file_type": file_type,
        "file_size_bytes": file_size,
        "file_size_human": format_file_size(file_size),
        "original_content_chars": orig_chars,
        "original_content_words": orig_words,
        "original_content_source": orig_source,
        "extracted_text_chars": extracted_chars,
        "extracted_text_words": extracted_words,
        "extraction_percentage": extraction_pct,
        "section_count": section_count,
        "processing_time_seconds": round(elapsed_sec, 4),
        "processing_time_ms": round(elapsed_sec * 1000.0, 2),
        "status": status,
        "error_details": error_details,
        "extracted_text": extracted_text,
        "extracted_document": extracted_document,
    }

    report_path, document_path = _save_report(
        reports_dir, Path(original_filename).stem, result
    )
    result["report_filename"] = report_path.name
    result["report_path"] = str(report_path)
    result["document_filename"] = document_path.name
    result["document_path"] = str(document_path)

    logger.info(
        "Benchmark %s | file='%s' | ext='%s' | size=%dB | orig=%s | ext_chars=%d | pct=%s | time=%.4fs | report='%s'",
        status,
        original_filename,
        suffix,
        file_size,
        orig_chars,
        extracted_chars,
        extraction_pct,
        elapsed_sec,
        report_path.name,
    )
    return result


def create_testing_app(
    uploads_dir: Path | None = None,
    reports_dir: Path | None = None,
    config: ExtractionConfig | None = None,
    engine: PDFExtractor | None = None,
) -> Flask:
    """Create the Flask server for testing extractors.py performance."""
    resolved_uploads = (uploads_dir or (TESTING_DIR / "uploads")).resolve()
    resolved_reports = (reports_dir or (TESTING_DIR / "reports")).resolve()
    resolved_uploads.mkdir(parents=True, exist_ok=True)
    resolved_reports.mkdir(parents=True, exist_ok=True)

    logger = _configure_testing_logger(TESTING_DIR / "testing.log")
    app_config = config or ExtractionConfig.from_env()
    extractor_engine = engine or PDFExtractor(config=app_config, logger=logger)

    max_upload_mb = int(os.getenv("TESTING_MAX_UPLOAD_MB", "500"))

    app = Flask(__name__, template_folder=str(TESTING_DIR))
    app.config["MAX_CONTENT_LENGTH"] = max_upload_mb * 1024 * 1024

    @app.errorhandler(RequestEntityTooLarge)
    def handle_too_large(_exc: RequestEntityTooLarge) -> tuple[Response, int]:
        return (
            jsonify(
                {
                    "status": "Failed",
                    "error_details": f"File exceeds maximum allowed size of {max_upload_mb} MB.",
                }
            ),
            413,
        )

    @app.get("/")
    def index() -> str:
        return render_template(
            "testing.html",
            max_upload_mb=max_upload_mb,
            supported_extensions=sorted(SUPPORTED_EXTENSIONS),
        )

    @app.get("/api/health")
    def health() -> tuple[Response, int]:
        return jsonify({"status": "ok", "supported_count": len(SUPPORTED_EXTENSIONS)}), 200

    @app.get("/api/reports")
    def list_reports() -> tuple[Response, int]:
        reports: list[dict[str, Any]] = []
        report_files = sorted(
            resolved_reports.glob("report_*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:25]
        for path in report_files:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                data.pop("extracted_text_preview", None)
                reports.append(data)
            except (OSError, json.JSONDecodeError):
                continue
        return jsonify({"reports": reports}), 200

    @app.post("/api/extract")
    def benchmark_upload() -> tuple[Response, int]:
        uploaded = request.files.get("file")
        if uploaded is None or not uploaded.filename:
            return (
                jsonify(
                    {
                        "status": "Failed",
                        "error_details": "Please choose a file to upload.",
                    }
                ),
                400,
            )

        original_name = Path(uploaded.filename).name
        safe_name = secure_filename(original_name) or "uploaded_file"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        saved_path = resolved_uploads / f"{stamp}_{safe_name}"

        try:
            uploaded.save(saved_path)
        except OSError as exc:
            logger.exception("Failed saving uploaded file '%s': %s", original_name, exc)
            return (
                jsonify(
                    {
                        "status": "Failed",
                        "error_details": f"Could not save uploaded file: {exc}",
                    }
                ),
                500,
            )

        reference_text = request.form.get("reference_text", "")
        result = run_extraction_benchmark(
            file_path=saved_path,
            original_filename=original_name,
            reports_dir=resolved_reports,
            engine=extractor_engine,
            config=app_config,
            logger=logger,
            reference_text=reference_text,
        )
        return jsonify(result), 200

    return app


def main() -> None:
    """Run the extraction performance testing web server."""
    host = os.getenv("TESTING_HOST", "127.0.0.1")
    port = int(os.getenv("TESTING_PORT", "5050"))
    app = create_testing_app()
    logging.getLogger("document_extraction_testing").info(
        "Starting Extraction Performance Testing UI at http://%s:%d",
        host,
        port,
    )
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()
