"""Stage B1: Text cleaning and normalization for extracted multi-format documents."""

from __future__ import annotations

import re
import unicodedata

from src.document_extraction.deduplicator import deduplicate_pages
from src.document_extraction.models import PageText
from src.rag_pipeline.models import CleanedDocument, DocumentPage, ExtractedDocument

_INVISIBLE_NOISE_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufeff\u200b\u200d]")
_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})")
_HORIZONTAL_WS_RE = re.compile(r"[ \t\u00a0\u2000-\u200a]+")
_PAGE_NUMBER_LINE_RE = re.compile(
    r"^(?:page\s+\d+(?:\s*(?:of|/)\s*\d+)?|[-–—|•\s]*\d{1,4}[-–—|•\s]*)$",
    re.IGNORECASE,
)


class TextCleaner:
    """Normalizes Unicode, removes extraction artifacts, and cleans repeated boilerplate."""

    def __init__(self, remove_repeated_headers: bool = True) -> None:
        self._remove_repeated_headers = remove_repeated_headers

    def clean_text(self, text: str) -> str:
        """Clean raw extracted text while preserving paragraph structure and Urdu ZWNJ."""
        if not text:
            return ""

        normalized = unicodedata.normalize("NFC", text)
        normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
        normalized = _INVISIBLE_NOISE_RE.sub("", normalized)
        normalized = _HYPHEN_WRAP_RE.sub(r"\1\2", normalized)

        cleaned_lines: list[str] = []
        last_was_blank = True

        for raw_line in normalized.splitlines():
            line = _HORIZONTAL_WS_RE.sub(" ", raw_line).strip()
            if not line:
                if not last_was_blank:
                    cleaned_lines.append("")
                    last_was_blank = True
                continue

            if _PAGE_NUMBER_LINE_RE.match(line):
                continue

            cleaned_lines.append(line)
            last_was_blank = False

        while cleaned_lines and cleaned_lines[-1] == "":
            cleaned_lines.pop()

        return "\n".join(cleaned_lines)

    def clean_document(self, doc: ExtractedDocument) -> CleanedDocument:
        """Clean every page in an ExtractedDocument and drop empty pages."""
        original_chars = sum(len(page.text) for page in doc.pages)

        cleaned_page_objs: list[PageText] = []
        for page in doc.pages:
            cleaned = self.clean_text(page.text)
            cleaned_page_objs.append(
                PageText(
                    page_number=page.page_number,
                    text=cleaned,
                    char_count=len(cleaned),
                )
            )

        if self._remove_repeated_headers and len(cleaned_page_objs) >= 2:
            cleaned_page_objs = deduplicate_pages(cleaned_page_objs)

        final_pages = tuple(
            DocumentPage(page_number=page.page_number, text=page.text)
            for page in cleaned_page_objs
            if page.text.strip()
        )
        cleaned_chars = sum(len(page.text) for page in final_pages)

        return CleanedDocument(
            document_id=doc.document_id,
            file_name=doc.file_name,
            file_type=doc.file_type,
            pages=final_pages,
            metadata=doc.metadata,
            original_char_count=original_chars,
            cleaned_char_count=cleaned_chars,
        )
