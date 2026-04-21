"""Semantic text chunker for the ingestion pipeline.

Splits extracted document text into semantic chunks suitable for
hybrid search (FTS + vector).  Strategy:

1. Split by page boundaries first.
2. Within each page, split by paragraph (``\\n\\n``).
3. Merge short paragraphs (< *min_paragraph_length* chars) with neighbors.
4. Cap chunk size at ~*max_chunk_tokens* tokens.
5. Add configurable overlap between consecutive chunks.

Output is a ``list[Chunk]`` ready for embedding and indexing.

Usage::

    from research_library.ingestion.chunker import chunk_document

    chunks = chunk_document(
        document_id="abc-123",
        pages=["Page 1 text...", "Page 2 text..."],
        full_text="All pages concatenated...",
    )
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from src.core.models import Chunk

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------

# Rough heuristic: 1 token ≈ 4 characters for English text.
# This avoids a dependency on tiktoken while staying reasonably accurate.
_CHARS_PER_TOKEN = 4


def _estimate_tokens(text: str) -> int:
    """Estimate the number of tokens in *text*."""
    return max(1, len(text) // _CHARS_PER_TOKEN)


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate *text* to at most *max_tokens* estimated tokens."""
    max_chars = max_tokens * _CHARS_PER_TOKEN
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", maxsplit=1)[0] + "…"


# ---------------------------------------------------------------------------
# Section title heuristic
# ---------------------------------------------------------------------------

# Lines that look like section headings:
# - ALL CAPS line (3+ chars, not all non-alpha)
# - Line ending with newline that is short (< 80 chars) and followed by a blank line
# - Line starting with 1-3 hash marks (markdown-style)
_SECTION_HEADING_RE = re.compile(
    r"^(?:"
    r"[A-Z][A-Z\s\d:,\-]{2,}"      # ALL CAPS (at least 3 chars)
    r"|#{1,3}\s+\S.*"               # Markdown heading
    r")$",
    re.MULTILINE,
)


def _detect_section_title(text: str) -> str | None:
    """Try to detect a section heading at the beginning of *text*.

    Returns the heading text (stripped) or ``None``.
    """
    first_line = text.lstrip().split("\n", 1)[0].strip()
    if _SECTION_HEADING_RE.match(first_line):
        # Remove leading hashes for markdown headings
        cleaned = re.sub(r"^#{1,3}\s+", "", first_line)
        return cleaned if len(cleaned) < 120 else None
    return None


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChunkingConfig:
    """Configuration for the semantic chunker.

    Attributes:
        strategy: Chunking strategy name (currently only ``"semantic"``).
        min_paragraph_length: Paragraphs shorter than this are merged with
            their neighbor.
        max_chunk_tokens: Maximum estimated tokens per chunk.
        overlap_tokens: Number of tokens to overlap between consecutive chunks.
        preserve_section_headers: Whether to detect and preserve section titles.
        max_chunks_per_doc: Safety cap on the number of chunks per document.
    """

    strategy: str = "semantic"
    min_paragraph_length: int = 80
    max_chunk_tokens: int = 1000
    overlap_tokens: int = 100
    preserve_section_headers: bool = True
    max_chunks_per_doc: int = 200


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _split_paragraphs(page_text: str) -> list[str]:
    """Split a page's text into paragraphs on double-newlines."""
    # Split on \n\n (or more newlines)
    raw = re.split(r"\n{2,}", page_text)
    # Strip and filter empty
    return [p.strip() for p in raw if p.strip()]


def _merge_short_paragraphs(
    paragraphs: list[str],
    min_length: int,
) -> list[str]:
    """Merge consecutive short paragraphs with their predecessors.

    A paragraph is "short" if it has fewer than *min_length* characters.
    Short paragraphs are appended to the previous non-short paragraph.
    If the first paragraph is short, it merges into the next one.
    """
    if not paragraphs:
        return []

    merged: list[str] = [paragraphs[0]]

    for para in paragraphs[1:]:
        if len(para) < min_length and merged:
            # Append to the last merged paragraph
            merged[-1] = merged[-1] + "\n\n" + para
        else:
            merged.append(para)

    # Edge case: if the first paragraph was short and there's only one
    if len(merged) == 1 and len(merged[0]) < min_length:
        # It's fine as-is; a single short chunk is valid
        pass

    return merged


def _split_by_token_cap(
    text: str,
    max_tokens: int,
) -> list[str]:
    """Split *text* into pieces that fit within *max_tokens*.

    Splits on sentence boundaries (period + space) when possible.
    Falls back to word boundaries.
    """
    estimated = _estimate_tokens(text)
    if estimated <= max_tokens:
        return [text]

    max_chars = max_tokens * _CHARS_PER_TOKEN
    pieces: list[str] = []

    remaining = text
    while remaining:
        if len(remaining) <= max_chars:
            pieces.append(remaining)
            break

        # Try to split at a sentence boundary within the window
        window = remaining[:max_chars]
        # Look for last ". " or "? " or "! " in window
        last_sentence = max(
            window.rfind(". "),
            window.rfind("? "),
            window.rfind("! "),
        )

        if last_sentence > max_chars // 4:
            # Found a good sentence break
            split_at = last_sentence + 2  # include the period and space
        else:
            # Fall back to last space
            last_space = window.rfind(" ")
            if last_space > max_chars // 4:
                split_at = last_space + 1
            else:
                # Last resort: hard cut
                split_at = max_chars

        pieces.append(remaining[:split_at].strip())
        remaining = remaining[split_at:].strip()

    return pieces


def _compute_overlap_text(
    prev_text: str,
    overlap_tokens: int,
) -> str:
    """Extract *overlap_tokens* worth of text from the end of *prev_text*."""
    if overlap_tokens <= 0 or not prev_text:
        return ""

    overlap_chars = overlap_tokens * _CHARS_PER_TOKEN
    tail = prev_text[-overlap_chars:]

    # Try to start at a sentence/paragraph boundary
    # Find the first sentence start after the beginning of tail
    sentence_start = re.search(r"(?<=[.!?]\s)\S", tail)
    if sentence_start and sentence_start.start() < len(tail) // 2:
        tail = tail[sentence_start.start():]

    return tail.strip()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def chunk_document(
    document_id: str,
    pages: list[str],
    full_text: str | None = None,
    *,
    config: ChunkingConfig | None = None,
    page_offset: int = 0,
) -> list[Chunk]:
    """Split extracted document text into semantic chunks.

    The chunking pipeline:

    1. Iterate over pages, splitting each into paragraphs.
    2. Merge short paragraphs (< ``min_paragraph_length``) with neighbors.
    3. Group paragraphs into chunks that fit within ``max_chunk_tokens``.
    4. Add overlap from the previous chunk if ``overlap_tokens`` > 0.
    5. Detect section titles heuristically.

    Args:
        document_id: UUID of the parent document.
        pages: Per-page extracted text strings.
        full_text: Concatenated text (used for overlap extraction).
            If ``None``, it is derived from *pages*.
        config: Chunking configuration. Uses defaults if not provided.
        page_offset: Starting page number (for documents where page 1 ≠ 0).

    Returns:
        Ordered list of :class:`Chunk` objects with ``chunk_index`` starting at 0.
    """
    cfg = config or ChunkingConfig()
    if full_text is None:
        full_text = "\n".join(pages)

    chunks: list[Chunk] = []
    chunk_index = 0
    prev_chunk_text: str | None = None

    for page_idx, page_text in enumerate(pages):
        if not page_text or not page_text.strip():
            continue

        page_number = page_offset + page_idx

        # Step 1: Split page into paragraphs
        paragraphs = _split_paragraphs(page_text)
        if not paragraphs:
            continue

        # Step 2: Merge short paragraphs
        paragraphs = _merge_short_paragraphs(paragraphs, cfg.min_paragraph_length)

        # Step 3 & 4: Build chunks respecting max_chunk_tokens
        current_chunk_parts: list[str] = []
        current_tokens = 0

        for para in paragraphs:
            para_tokens = _estimate_tokens(para)

            # Check if this paragraph alone exceeds the cap — must split it
            if para_tokens > cfg.max_chunk_tokens:
                # Flush current chunk if any
                if current_chunk_parts:
                    chunk_text = "\n\n".join(current_chunk_parts)

                    # Add overlap from previous chunk
                    if prev_chunk_text and cfg.overlap_tokens > 0:
                        overlap = _compute_overlap_text(
                            prev_chunk_text, cfg.overlap_tokens
                        )
                        if overlap:
                            chunk_text = overlap + "\n\n" + chunk_text

                    # Safety cap check
                    if chunk_index >= cfg.max_chunks_per_doc:
                        logger.warning(
                            "Reached max_chunks_per_doc (%d) for document %s",
                            cfg.max_chunks_per_doc,
                            document_id,
                        )
                        return chunks

                    section_title = (
                        _detect_section_title(chunk_text)
                        if cfg.preserve_section_headers
                        else None
                    )

                    chunks.append(
                        Chunk(
                            document_id=document_id,
                            content=chunk_text,
                            chunk_index=chunk_index,
                            page_start=page_number,
                            page_end=page_number,
                            section_title=section_title,
                        )
                    )
                    prev_chunk_text = chunk_text
                    chunk_index += 1
                    current_chunk_parts = []
                    current_tokens = 0

                # Split the oversized paragraph into pieces
                sub_pieces = _split_by_token_cap(para, cfg.max_chunk_tokens)
                for piece in sub_pieces:
                    # Add overlap from previous
                    if prev_chunk_text and cfg.overlap_tokens > 0:
                        overlap = _compute_overlap_text(
                            prev_chunk_text, cfg.overlap_tokens
                        )
                        if overlap:
                            piece = overlap + "\n\n" + piece

                    if chunk_index >= cfg.max_chunks_per_doc:
                        logger.warning(
                            "Reached max_chunks_per_doc (%d) for document %s",
                            cfg.max_chunks_per_doc,
                            document_id,
                        )
                        return chunks

                    section_title = (
                        _detect_section_title(piece)
                        if cfg.preserve_section_headers
                        else None
                    )

                    chunks.append(
                        Chunk(
                            document_id=document_id,
                            content=piece,
                            chunk_index=chunk_index,
                            page_start=page_number,
                            page_end=page_number,
                            section_title=section_title,
                        )
                    )
                    prev_chunk_text = piece
                    chunk_index += 1

                continue

            # Would this paragraph fit in the current chunk?
            new_tokens = current_tokens + para_tokens + (
                2 if current_chunk_parts else 0  # account for \n\n separator
            )

            if new_tokens > cfg.max_chunk_tokens and current_chunk_parts:
                # Flush current chunk
                chunk_text = "\n\n".join(current_chunk_parts)

                # Add overlap from previous chunk
                if prev_chunk_text and cfg.overlap_tokens > 0:
                    overlap = _compute_overlap_text(
                        prev_chunk_text, cfg.overlap_tokens
                    )
                    if overlap:
                        chunk_text = overlap + "\n\n" + chunk_text

                if chunk_index >= cfg.max_chunks_per_doc:
                    logger.warning(
                        "Reached max_chunks_per_doc (%d) for document %s",
                        cfg.max_chunks_per_doc,
                        document_id,
                    )
                    return chunks

                section_title = (
                    _detect_section_title(chunk_text)
                    if cfg.preserve_section_headers
                    else None
                )

                chunks.append(
                    Chunk(
                        document_id=document_id,
                        content=chunk_text,
                        chunk_index=chunk_index,
                        page_start=page_number,
                        page_end=page_number,
                        section_title=section_title,
                    )
                )
                prev_chunk_text = chunk_text
                chunk_index += 1
                current_chunk_parts = []
                current_tokens = 0

            current_chunk_parts.append(para)
            current_tokens += para_tokens + (
                2 if len(current_chunk_parts) > 1 else 0
            )

        # Flush remaining paragraphs for this page
        if current_chunk_parts:
            chunk_text = "\n\n".join(current_chunk_parts)

            # Add overlap from previous chunk
            if prev_chunk_text and cfg.overlap_tokens > 0:
                overlap = _compute_overlap_text(
                    prev_chunk_text, cfg.overlap_tokens
                )
                if overlap:
                    chunk_text = overlap + "\n\n" + chunk_text

            if chunk_index >= cfg.max_chunks_per_doc:
                logger.warning(
                    "Reached max_chunks_per_doc (%d) for document %s",
                    cfg.max_chunks_per_doc,
                    document_id,
                )
                return chunks

            section_title = (
                _detect_section_title(chunk_text)
                if cfg.preserve_section_headers
                else None
            )

            chunks.append(
                Chunk(
                    document_id=document_id,
                    content=chunk_text,
                    chunk_index=chunk_index,
                    page_start=page_number,
                    page_end=page_number,
                    section_title=section_title,
                )
            )
            prev_chunk_text = chunk_text
            chunk_index += 1

    logger.info(
        "Chunked document %s into %d chunks", document_id, len(chunks)
    )
    return chunks


def chunk_from_extraction(
    document_id: str,
    extraction_result: Any,
    *,
    config: ChunkingConfig | None = None,
) -> list[Chunk]:
    """Convenience wrapper: chunk from an :class:`ExtractionResult`.

    Args:
        document_id: UUID of the parent document.
        extraction_result: An object with ``pages`` and ``full_text``
            attributes (e.g. :class:`ExtractionResult`).
        config: Chunking configuration.

    Returns:
        Ordered list of :class:`Chunk` objects.
    """
    return chunk_document(
        document_id=document_id,
        pages=extraction_result.pages,
        full_text=extraction_result.full_text,
        config=config,
    )
