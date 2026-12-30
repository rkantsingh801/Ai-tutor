"""Multi-format content extractors for documents, spreadsheets, media, markup, and archives."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from src.document_extraction.config import ExtractionConfig
from src.document_extraction.deduplicator import deduplicate_rows, normalize_line
from src.document_extraction.exceptions import CorruptedPDFError
from src.document_extraction.models import PageText

WORD_EXTENSIONS = frozenset({".doc", ".docx", ".odt", ".rtf"})
PPT_EXTENSIONS = frozenset({".ppt", ".pptx", ".odp"})
EXCEL_EXTENSIONS = frozenset({".xls", ".xlsx", ".xlsm", ".ods", ".csv", ".tsv"})
MARKUP_TEXT_EXTENSIONS = frozenset(
    {".xml", ".html", ".htm", ".json", ".yaml", ".yml", ".txt", ".md", ".log"}
)
IMAGE_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
)
VIDEO_EXTENSIONS = frozenset(
    {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv", ".flv"}
)
AUDIO_EXTENSIONS = frozenset({".mp3", ".wav", ".m4a", ".ogg", ".flac"})
ARCHIVE_EXTENSIONS = frozenset({".zip"})


def decode_text_bytes(raw: bytes) -> str:
    """Decode raw bytes trying UTF-8 variants and common Urdu/Western encodings."""
    for encoding in ("utf-8", "utf-8-sig", "cp1256", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _convert_with_libreoffice(
    source_path: Path, target_ext: str, work_dir: Path, logger: logging.Logger
) -> Path:
    """Convert legacy Office files (.doc/.ppt/.xls/.odt/.ods/.odp/.rtf) via LibreOffice."""
    soffice = shutil.which("libreoffice") or shutil.which("soffice")
    if not soffice:
        raise CorruptedPDFError(
            f"LibreOffice is required to extract '{source_path.name}' ({source_path.suffix})."
        )

    profile_dir = work_dir / "lo_profile"
    profile_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["HOME"] = str(work_dir)

    cmd = [
        soffice,
        "--headless",
        f"-env:UserInstallation={profile_dir.as_uri()}",
        "--convert-to",
        target_ext,
        "--outdir",
        str(work_dir),
        str(source_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.error("LibreOffice conversion failed for '%s': %s", source_path.name, exc)
        raise CorruptedPDFError(
            f"Unable to convert '{source_path.name}': {exc}"
        ) from exc

    converted = work_dir / f"{source_path.stem}.{target_ext}"
    if proc.returncode != 0 or not converted.exists():
        detail = (proc.stderr or proc.stdout or "conversion failed").strip()
        raise CorruptedPDFError(
            f"Failed to convert '{source_path.name}' via LibreOffice: {detail}"
        )
    return converted


def _strip_rtf_fallback(raw_text: str) -> str:
    """Extract basic readable text from RTF if LibreOffice is unavailable."""
    without_groups = re.sub(r"\{\\[^{}]*\}", " ", raw_text)
    without_ctrl = re.sub(r"\\[a-zA-Z]+-?\d* ?", " ", without_groups)
    return without_ctrl.replace("{", " ").replace("}", " ")


def extract_word_pages(
    file_path: Path, config: ExtractionConfig, logger: logging.Logger
) -> list[PageText]:
    """Extract paragraphs, headers/footers, and tables from .docx/.doc/.odt/.rtf."""
    import docx

    suffix = file_path.suffix.lower()
    if suffix != ".docx":
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)
            try:
                converted = _convert_with_libreoffice(file_path, "docx", work_dir, logger)
                return extract_word_pages(converted, config, logger)
            except CorruptedPDFError:
                if suffix == ".rtf":
                    fallback_text = _strip_rtf_fallback(
                        decode_text_bytes(file_path.read_bytes())
                    )
                    return [PageText(page_number=1, text=fallback_text, char_count=len(fallback_text))]
                raise

    try:
        document = docx.Document(str(file_path))
    except Exception as exc:
        raise CorruptedPDFError(f"Unable to read Word file '{file_path.name}': {exc}") from exc

    parts: list[str] = []
    for section in document.sections:
        for container in (section.header, section.footer):
            for para in container.paragraphs:
                text = para.text.strip()
                if text:
                    parts.append(text)

    for para in document.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)

    for table in document.tables:
        rows = [
            [cell.text for cell in row.cells]
            for row in table.rows
        ]
        unique_rows = deduplicate_rows(rows) if config.deduplicate_text else [
            tuple(normalize_line(c) for c in r) for r in rows
        ]
        if len(unique_rows) >= 2 and max(len(r) for r in unique_rows) >= 2:
            col_count = max(len(r) for r in unique_rows)
            header = "| " + " | ".join(unique_rows[0] + ("",) * (col_count - len(unique_rows[0]))) + " |"
            sep = "| " + " | ".join("---" for _ in range(col_count)) + " |"
            parts.extend([header, sep])
            for row_cells in unique_rows[1:]:
                padded = list(row_cells) + [""] * (col_count - len(row_cells))
                parts.append("| " + " | ".join(padded) + " |")
        else:
            for row_cells in unique_rows:
                parts.append(" | ".join(c for c in row_cells if c))

    combined = "\n".join(parts)
    return [PageText(page_number=1, text=combined, char_count=len(combined))]


def extract_ppt_pages(
    file_path: Path, config: ExtractionConfig, logger: logging.Logger
) -> list[PageText]:
    """Extract slide text, tables, and speaker notes from .pptx/.ppt/.odp."""
    import pptx

    suffix = file_path.suffix.lower()
    if suffix != ".pptx":
        with tempfile.TemporaryDirectory() as tmp:
            converted = _convert_with_libreoffice(file_path, "pptx", Path(tmp), logger)
            return extract_ppt_pages(converted, config, logger)

    try:
        presentation = pptx.Presentation(str(file_path))
    except Exception as exc:
        raise CorruptedPDFError(
            f"Unable to read PowerPoint file '{file_path.name}': {exc}"
        ) from exc

    pages: list[PageText] = []
    for slide_index, slide in enumerate(presentation.slides, start=1):
        lines: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    text = para.text.strip()
                    if text:
                        lines.append(text)
            if shape.has_table:
                rows = [
                    [cell.text for cell in row.cells]
                    for row in shape.table.rows
                ]
                unique_rows = deduplicate_rows(rows) if config.deduplicate_text else [
                    tuple(normalize_line(c) for c in r) for r in rows
                ]
                for row_cells in unique_rows:
                    lines.append(" | ".join(c for c in row_cells if c))

        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                lines.append(f"[Speaker Notes] {notes}")

        slide_text = "\n".join(lines)
        pages.append(
            PageText(
                page_number=slide_index,
                text=slide_text,
                char_count=len(slide_text),
            )
        )
    return pages


def _format_sheet_rows(
    sheet_name: str, rows: list[list[str]], deduplicate: bool
) -> str:
    """Format spreadsheet rows into clean text lines with optional deduplication."""
    processed = (
        deduplicate_rows(rows)
        if deduplicate
        else [tuple(normalize_line(c) for c in r) for r in rows if any(str(c).strip() for c in r)]
    )
    lines = [f"[Sheet: {sheet_name}]"] if sheet_name else []
    for row in processed:
        row_text = " | ".join(cell for cell in row if cell)
        if row_text:
            lines.append(row_text)
    return "\n".join(lines)


def extract_excel_pages(
    file_path: Path, config: ExtractionConfig, logger: logging.Logger
) -> list[PageText]:
    """Extract sheets and rows from .xlsx/.xlsm/.xls/.ods/.csv/.tsv files."""
    suffix = file_path.suffix.lower()
    if suffix == ".ods":
        with tempfile.TemporaryDirectory() as tmp:
            converted = _convert_with_libreoffice(file_path, "xlsx", Path(tmp), logger)
            return extract_excel_pages(converted, config, logger)

    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        raw_text = decode_text_bytes(file_path.read_bytes())
        reader = csv.reader(io.StringIO(raw_text), delimiter=delimiter)
        rows = [[str(cell) for cell in row] for row in reader]
        text = _format_sheet_rows("", rows, config.deduplicate_text)
        return [PageText(page_number=1, text=text, char_count=len(text))]

    if suffix == ".xls":
        import xlrd

        try:
            book = xlrd.open_workbook(str(file_path))
        except Exception as exc:
            raise CorruptedPDFError(f"Unable to read Excel file '{file_path.name}': {exc}") from exc

        pages: list[PageText] = []
        for idx, sheet in enumerate(book.sheets(), start=1):
            rows = [
                [str(sheet.cell_value(r, c)) for c in range(sheet.ncols)]
                for r in range(sheet.nrows)
            ]
            text = _format_sheet_rows(sheet.name, rows, config.deduplicate_text)
            pages.append(PageText(page_number=idx, text=text, char_count=len(text)))
        return pages

    import openpyxl

    try:
        wb = openpyxl.load_workbook(str(file_path), read_only=True, data_only=True)
    except Exception as exc:
        raise CorruptedPDFError(f"Unable to read Excel file '{file_path.name}': {exc}") from exc

    try:
        pages = []
        for idx, sheet_name in enumerate(wb.sheetnames, start=1):
            ws = wb[sheet_name]
            rows = [
                ["" if cell is None else str(cell) for cell in row]
                for row in ws.iter_rows(values_only=True)
            ]
            text = _format_sheet_rows(sheet_name, rows, config.deduplicate_text)
            pages.append(PageText(page_number=idx, text=text, char_count=len(text)))
        return pages
    finally:
        wb.close()


def _extract_xml_lines(root: ET.Element) -> list[str]:
    """Walk an XML tree and emit readable tag/value lines."""
    lines: list[str] = []
    for elem in root.iter():
        tag = elem.tag.split("}", 1)[-1] if isinstance(elem.tag, str) else ""
        text = normalize_line(elem.text or "")
        attrs = " ".join(
            f"{k.split('}', 1)[-1]}={normalize_line(v)}"
            for k, v in elem.attrib.items()
            if normalize_line(v)
        )
        if text and attrs:
            lines.append(f"{tag} ({attrs}): {text}")
        elif text:
            lines.append(f"{tag}: {text}" if tag else text)
        elif attrs and len(elem) == 0:
            lines.append(f"{tag}: {attrs}" if tag else attrs)
    return lines


def extract_markup_or_text_pages(file_path: Path) -> list[PageText]:
    """Extract clean text from .xml, .html/.htm, .json, .yaml, .txt, .md, and .log files."""
    suffix = file_path.suffix.lower()
    raw_text = decode_text_bytes(file_path.read_bytes())

    if suffix == ".xml":
        try:
            root = ET.fromstring(raw_text)
            content = "\n".join(_extract_xml_lines(root))
        except ET.ParseError:
            from bs4 import BeautifulSoup

            soup = BeautifulSoup(raw_text, "html.parser")
            content = "\n".join(
                line.strip() for line in soup.get_text("\n").splitlines() if line.strip()
            )
    elif suffix in {".html", ".htm"}:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(raw_text, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()
        content = "\n".join(
            line.strip() for line in soup.get_text("\n").splitlines() if line.strip()
        )
    elif suffix == ".json":
        try:
            parsed = json.loads(raw_text)
            content = json.dumps(parsed, indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            content = raw_text
    else:
        content = raw_text

    return [PageText(page_number=1, text=content, char_count=len(content))]


def _classify_visual_tone(img: Any) -> str:
    """Compute dominant color family and brightness summary from a small thumbnail."""
    thumb = img.convert("RGB").resize((32, 32))
    pixels = np.asarray(thumb, dtype=np.float32).reshape(-1, 3)
    mean_rgb = pixels.mean(axis=0)
    r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
    luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    brightness = "bright" if luminance >= 0.65 else ("dark" if luminance <= 0.30 else "balanced lighting")

    max_c, min_c = max(r, g, b), min(r, g, b)
    if max_c - min_c < 18.0:
        hue_label = "neutral/grayscale"
    elif r >= g and r >= b:
        hue_label = "warm/golden-brown" if g > b + 20 else "red/warm"
    elif g >= r and g >= b:
        hue_label = "green/foliage"
    else:
        hue_label = "blue/sky-cool"
    return f"{brightness}, {hue_label} tones"


def _extract_image_metadata_summary(img: Any, file_path: Path) -> tuple[str, bool]:
    """Extract readable EXIF/PNG metadata and basic visual attributes from an image."""
    from PIL import ExifTags

    width, height = img.size
    fmt = (img.format or file_path.suffix.lstrip(".") or "image").upper()
    parts = [f"Dimensions: {width}x{height} px", f"Format: {fmt}", f"Color Mode: {img.mode}"]

    interesting_tags = {
        "ImageDescription",
        "Make",
        "Model",
        "DateTimeOriginal",
        "DateTime",
        "Artist",
        "Copyright",
        "UserComment",
        "XPTitle",
        "XPSubject",
        "XPKeywords",
        "XPComment",
    }
    exif_fields: list[str] = []
    try:
        exif = img.getexif()
        if exif:
            for tag_id, value in exif.items():
                name = ExifTags.TAGS.get(tag_id, str(tag_id))
                if name not in interesting_tags:
                    continue
                if isinstance(value, bytes):
                    text_val = value.decode("utf-16-le", errors="ignore").rstrip("\x00").strip()
                    if not text_val:
                        text_val = decode_text_bytes(value).strip()
                else:
                    text_val = str(value).strip()
                text_val = normalize_line(text_val)
                if text_val:
                    exif_fields.append(f"{name}: {text_val[:220]}")
    except Exception:  # noqa: BLE001
        pass

    info_fields: list[str] = []
    for key in ("Title", "Description", "Author", "Comment", "Software"):
        raw_val = getattr(img, "info", {}).get(key)
        if isinstance(raw_val, str) and normalize_line(raw_val):
            info_fields.append(f"{key}: {normalize_line(raw_val)[:220]}")

    has_rich_metadata = bool(exif_fields or info_fields)
    if has_rich_metadata:
        parts.extend(exif_fields)
        parts.extend(info_fields)
    parts.append(f"Visual Tone: {_classify_visual_tone(img)}")
    return " | ".join(parts), has_rich_metadata


def extract_image_pages(
    file_path: Path,
    ocr_array_fn: Callable[[np.ndarray], str],
    config: ExtractionConfig | None = None,
    logger: logging.Logger | None = None,
    describe_image_fn: Callable[[Path], str] | None = None,
) -> list[PageText]:
    """Extract object vision descriptions, OCR text, and image metadata across frames."""
    from PIL import Image, ImageSequence

    vision_enabled = config.enable_image_vision if config is not None else False
    try:
        with Image.open(file_path) as img:
            seen_digests: set[str] = set()
            pages: list[PageText] = []
            vision_description = ""
            if vision_enabled and describe_image_fn is not None:
                try:
                    vision_description = (describe_image_fn(file_path) or "").strip()
                except Exception as exc:  # noqa: BLE001
                    if logger is not None:
                        logger.warning(
                            "Image vision analysis skipped for '%s': %s",
                            file_path.name,
                            exc,
                        )

            meta_summary, has_rich_meta = _extract_image_metadata_summary(img, file_path)

            for idx, frame in enumerate(ImageSequence.Iterator(img), start=1):
                gray = frame.convert("L")
                arr = np.asarray(gray, dtype=np.uint8)
                digest = hashlib.sha256(arr.tobytes()).hexdigest()
                if digest in seen_digests:
                    continue
                seen_digests.add(digest)
                ocr_text = (ocr_array_fn(arr) or "").strip()

                if idx == 1 and (
                    vision_description
                    or has_rich_meta
                    or (vision_enabled and not ocr_text)
                ):
                    sections: list[str] = []
                    if vision_description:
                        sections.append(f"[Visual Object Description]\n{vision_description}")
                    if ocr_text:
                        sections.append(f"[Visible Text (OCR)]\n{ocr_text}")
                    if meta_summary:
                        sections.append(f"[Image Metadata]\n{meta_summary}")
                    combined = "\n\n".join(sections)
                else:
                    combined = ocr_text

                pages.append(
                    PageText(
                        page_number=len(pages) + 1 if pages else idx,
                        text=combined,
                        char_count=len(combined),
                    )
                )
            return pages or [PageText(page_number=1, text="", char_count=0)]
    except Exception as exc:
        raise CorruptedPDFError(f"Unable to read image file '{file_path.name}': {exc}") from exc


def extract_media_pages(
    file_path: Path,
    config: ExtractionConfig,
    logger: logging.Logger,
    ocr_array_fn: Callable[[np.ndarray], str],
    transcribe_audio_fn: Callable[[Path], str],
) -> list[PageText]:
    """Extract on-screen text (keyframes) and spoken audio transcript from video/audio files."""
    suffix = file_path.suffix.lower()
    pages: list[PageText] = []

    if suffix in VIDEO_EXTENSIONS:
        import cv2

        cap = cv2.VideoCapture(str(file_path))
        if not cap.isOpened():
            raise CorruptedPDFError(f"Unable to open video file '{file_path.name}'.")

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0:
                fps = 25.0
            frame_step = max(1, int(round(fps * max(0.25, config.video_sample_interval_sec))))

            frame_index = 0
            sampled_count = 0
            prev_thumb: np.ndarray | None = None
            video_lines: list[str] = []

            while sampled_count < config.video_max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_index % frame_step == 0:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    thumb = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
                    is_duplicate_frame = (
                        prev_thumb is not None
                        and float(np.mean(np.abs(thumb.astype(np.int16) - prev_thumb.astype(np.int16))))
                        < 3.0
                    )
                    if not is_duplicate_frame:
                        prev_thumb = thumb
                        sampled_count += 1
                        ocr_text = ocr_array_fn(gray)
                        if ocr_text.strip():
                            ts = frame_index / fps
                            video_lines.append(f"[Frame @ {ts:.1f}s]\n{ocr_text}")
                frame_index += 1

            if video_lines:
                visual_text = "[On-Screen Text]\n" + "\n".join(video_lines)
                pages.append(
                    PageText(
                        page_number=len(pages) + 1,
                        text=visual_text,
                        char_count=len(visual_text),
                    )
                )
        finally:
            cap.release()

    try:
        transcript = transcribe_audio_fn(file_path)
        if transcript.strip():
            heading = (
                "[Audio Transcript (English)]"
                if config.audio_translate_to_english
                else "[Audio Transcript]"
            )
            audio_text = f"{heading}\n{transcript.strip()}"
            pages.insert(
                0,
                PageText(
                    page_number=1,
                    text=audio_text,
                    char_count=len(audio_text),
                ),
            )
            for idx, page in enumerate(pages, start=1):
                if page.page_number != idx:
                    pages[idx - 1] = PageText(
                        page_number=idx,
                        text=page.text,
                        char_count=page.char_count,
                    )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Audio transcription skipped for '%s': %s", file_path.name, exc)

    if not pages:
        pages.append(PageText(page_number=1, text="", char_count=0))
    return pages


def extract_zip_pages(
    file_path: Path,
    config: ExtractionConfig,
    logger: logging.Logger,
    extract_nested_fn: Callable[[Path, int], list[PageText]],
    depth: int = 0,
) -> list[PageText]:
    """Safely extract and deduplicate supported files inside a .zip archive."""
    if depth > config.archive_max_depth:
        logger.warning("Skipping nested archive '%s': max archive depth reached.", file_path.name)
        return [PageText(page_number=1, text="", char_count=0)]

    try:
        zf = zipfile.ZipFile(file_path, "r")
    except (zipfile.BadZipFile, OSError) as exc:
        raise CorruptedPDFError(f"Unable to open ZIP archive '{file_path.name}': {exc}") from exc

    allowed = {ext.lower() for ext in config.allowed_extensions}
    seen_hashes: set[str] = set()
    total_bytes = 0
    processed_entries = 0
    pages: list[PageText] = []

    with zf, tempfile.TemporaryDirectory() as tmp:
        extract_root = Path(tmp).resolve()
        for info in sorted(zf.infolist(), key=lambda item: item.filename.lower()):
            if info.is_dir():
                continue
            processed_entries += 1
            if processed_entries > config.archive_max_entries:
                logger.warning("ZIP '%s' exceeded max entry limit (%d).", file_path.name, config.archive_max_entries)
                break

            target_path = (extract_root / info.filename).resolve()
            if not target_path.is_relative_to(extract_root):
                logger.warning("Skipped unsafe ZIP path '%s' in '%s'.", info.filename, file_path.name)
                continue

            if target_path.suffix.lower() not in allowed:
                continue

            total_bytes += max(0, info.file_size)
            if total_bytes > config.archive_max_bytes:
                logger.warning("ZIP '%s' exceeded max uncompressed size limit.", file_path.name)
                break

            raw_bytes = zf.read(info)
            digest = hashlib.sha256(raw_bytes).hexdigest()
            if digest in seen_hashes:
                logger.info("Skipped duplicate archive entry '%s' in '%s'.", info.filename, file_path.name)
                continue
            seen_hashes.add(digest)

            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_bytes(raw_bytes)
            if not raw_bytes:
                continue

            try:
                member_pages = extract_nested_fn(target_path, depth + 1)
                member_text = "\n".join(p.text for p in member_pages if p.text.strip())
                if member_text:
                    entry_block = f"[Archive Entry: {info.filename}]\n{member_text}"
                    pages.append(
                        PageText(
                            page_number=len(pages) + 1,
                            text=entry_block,
                            char_count=len(entry_block),
                        )
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to extract archive member '%s' in '%s': %s",
                    info.filename,
                    file_path.name,
                    exc,
                )

    return pages or [PageText(page_number=1, text="", char_count=0)]
