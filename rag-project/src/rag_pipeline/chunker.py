"""Stage B2: Structure- and sentence-aware intelligent text chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.rag_pipeline.exceptions import ChunkingError
from src.rag_pipeline.models import CleanedDocument, TextChunk

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?۔؟])\s+")
_HEADING_PREFIX_RE = re.compile(
    r"^(?:#{1,6}\s+\S+|\[(?:Sheet|Archive Entry|Audio Transcript|On-Screen Text)[^\]]*\]|"
    r"(?:chapter|section|unit|part|article)\s+[\divx]+[:.\s-])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _TextSegment:
    """Atomic text segment tied to a source page and optional section heading."""

    page_number: int
    text: str
    section_heading: str | None = None


def _is_heading_line(line: str) -> bool:
    """Heuristic check for structural headings in documents."""
    stripped = line.strip()
    if not stripped or len(stripped) > 100:
        return False
    if _HEADING_PREFIX_RE.match(stripped):
        return True
    if len(stripped.split()) <= 8 and stripped.isupper() and any(c.isalpha() for c in stripped):
        return True
    return False


class IntelligentChunker:
    """Splits cleaned documents into overlapping, semantically coherent chunks."""

    def __init__(
        self,
        chunk_size: int = 450,
        chunk_overlap: int = 90,
        min_chunk_size: int = 60,
    ) -> None:
        if chunk_size <= 0:
            raise ChunkingError("chunk_size must be positive.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ChunkingError("chunk_overlap must be >= 0 and < chunk_size.")
        if min_chunk_size < 0 or min_chunk_size > chunk_size:
            raise ChunkingError("min_chunk_size must be between 0 and chunk_size.")

        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._min_chunk_size = min_chunk_size

    def _split_long_text(self, text: str) -> list[str]:
        """Split a paragraph along sentence boundaries, falling back to word boundaries."""
        if len(text) <= self._chunk_size:
            return [text]

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
        units: list[str] = []
        for sentence in sentences:
            if len(sentence) <= self._chunk_size:
                units.append(sentence)
                continue
            # Word-level split only when a single sentence exceeds chunk_size.
            words = sentence.split()
            current: list[str] = []
            current_len = 0
            for word in words:
                added = len(word) + (1 if current else 0)
                if current and current_len + added > self._chunk_size:
                    units.append(" ".join(current))
                    current = [word]
                    current_len = len(word)
                else:
                    current.append(word)
                    current_len += added
            if current:
                units.append(" ".join(current))
        return units

    def _to_page_segments(self, doc: CleanedDocument) -> list[list[_TextSegment]]:
        """Break each cleaned page into heading-annotated paragraph/sentence segments."""
        per_page: list[list[_TextSegment]] = []
        active_heading: str | None = None

        for page in doc.pages:
            page_segments: list[_TextSegment] = []
            blocks = [b.strip() for b in re.split(r"\n{2,}", page.text) if b.strip()]
            for block in blocks:
                lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
                if not lines:
                    continue
                if _is_heading_line(lines[0]):
                    active_heading = lines[0].lstrip("#").strip()

                joined = "\n".join(lines)
                for piece in self._split_long_text(joined):
                    page_segments.append(
                        _TextSegment(
                            page_number=page.page_number,
                            text=piece,
                            section_heading=active_heading,
                        )
                    )
            if page_segments:
                per_page.append(page_segments)
        return per_page

    def _build_overlap_tail(self, segs: list[_TextSegment]) -> list[_TextSegment]:
        """Select trailing segments up to chunk_overlap characters for context continuity."""
        if self._chunk_overlap <= 0 or not segs:
            return []

        selected: list[_TextSegment] = []
        total = 0
        for seg in reversed(segs):
            added = len(seg.text) + (2 if selected else 0)
            if selected and total + added > self._chunk_overlap:
                break
            if not selected and len(seg.text) > self._chunk_overlap:
                words = seg.text.split()
                tail_words: list[str] = []
                tail_len = 0
                for word in reversed(words):
                    w_add = len(word) + (1 if tail_words else 0)
                    if tail_words and tail_len + w_add > self._chunk_overlap:
                        break
                    tail_words.append(word)
                    tail_len += w_add
                tail_text = " ".join(reversed(tail_words))
                if tail_text:
                    selected.append(
                        _TextSegment(
                            page_number=seg.page_number,
                            text=tail_text,
                            section_heading=seg.section_heading,
                        )
                    )
                break
            selected.append(seg)
            total += added

        selected.reverse()
        return selected

    def _group_page_segments(self, segments: list[_TextSegment]) -> list[list[_TextSegment]]:
        """Group segments within a single page into bounded, overlapping chunks."""
        raw_groups: list[list[_TextSegment]] = []
        current: list[_TextSegment] = []
        current_len = 0

        for seg in segments:
            sep_len = 2 if current else 0
            if current and current_len + sep_len + len(seg.text) > self._chunk_size:
                raw_groups.append(current)
                overlap_segs = self._build_overlap_tail(current)
                overlap_len = sum(len(s.text) for s in overlap_segs) + max(
                    0, (len(overlap_segs) - 1) * 2
                )
                if overlap_segs and overlap_len + 2 + len(seg.text) <= self._chunk_size:
                    current = [*overlap_segs, seg]
                    current_len = overlap_len + 2 + len(seg.text)
                else:
                    current = [seg]
                    current_len = len(seg.text)
            else:
                current.append(seg)
                current_len += sep_len + len(seg.text)

        if current:
            if (
                raw_groups
                and current_len < self._min_chunk_size
                and len("\n\n".join(s.text for s in raw_groups[-1])) + 2 + current_len
                <= self._chunk_size + self._min_chunk_size
            ):
                existing_texts = {s.text for s in raw_groups[-1]}
                for seg in current:
                    if seg.text not in existing_texts:
                        raw_groups[-1].append(seg)
            else:
                raw_groups.append(current)

        return raw_groups

    def chunk_document(self, doc: CleanedDocument) -> list[TextChunk]:
        """Chunk a CleanedDocument into metadata-rich TextChunk instances."""
        per_page_segments = self._to_page_segments(doc)
        if not per_page_segments:
            return []

        raw_groups: list[list[_TextSegment]] = []
        for page_segments in per_page_segments:
            raw_groups.extend(self._group_page_segments(page_segments))

        chunks: list[TextChunk] = []
        base_meta = doc.metadata.to_dict()
        for idx, group in enumerate(raw_groups):
            text = "\n\n".join(seg.text for seg in group).strip()
            if not text:
                continue
            page_numbers = tuple(dict.fromkeys(seg.page_number for seg in group))
            headings = [seg.section_heading for seg in group if seg.section_heading]
            chunk_meta = {
                **base_meta,
                "file_name": doc.file_name,
                "file_type": doc.file_type,
                "page_number": page_numbers[0],
                "page_numbers": list(page_numbers),
                "chunk_index": idx,
            }
            if headings:
                chunk_meta["section_heading"] = headings[-1]
            clean_title = re.sub(r"[._-]+", " ", doc.file_name.rsplit(".", 1)[0]).strip()
            prefix_parts = [p for p in (clean_title, headings[-1] if headings else None) if p]
            if prefix_parts:
                chunk_meta["contextual_prefix"] = f"[{' · '.join(prefix_parts)}]"

            chunks.append(
                TextChunk(
                    chunk_id=f"{doc.document_id}::chunk_{idx:04d}",
                    document_id=doc.document_id,
                    chunk_index=idx,
                    text=text,
                    page_numbers=page_numbers,
                    char_count=len(text),
                    word_count=len(text.split()),
                    metadata=chunk_meta,
                )
            )

        return chunks
