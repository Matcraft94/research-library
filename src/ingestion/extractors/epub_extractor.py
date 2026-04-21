"""EPUB text extraction using ebooklib and BeautifulSoup.

Provides robust extraction with quality heuristics, metadata retrieval,
and comprehensive error handling for the research-library ingestion pipeline.

Usage:
    result = extract_epub("/path/to/book.epub")
    print(result.full_text)
    print(result.page_count)
    print(result.extraction_quality)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ebooklib
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class ExtractionResult:
    """Structured result from EPUB extraction.

    Attributes:
        full_text: Concatenated text from all chapters.
        pages: Per-chapter extracted text strings.
        metadata: EPUB metadata dict (title, author, language, etc.).
        page_count: Total number of chapters in the document.
        extraction_quality: Float 0.0-1.0 indicating extraction confidence.
        extractor_used: Name of the extractor that succeeded ("ebooklib").
        errors: List of non-fatal warnings/errors encountered during extraction.
        ocr_attempted: Whether OCR fallback was attempted.
        ocr_success: Whether OCR fallback succeeded.
    """

    full_text: str
    pages: list[str]
    metadata: dict[str, Any]
    page_count: int
    extraction_quality: float
    extractor_used: str
    errors: list[str] = field(default_factory=list)
    ocr_attempted: bool = False
    ocr_success: bool = False


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class EPUBExtractionError(Exception):
    """Base exception for EPUB extraction failures."""


class EPUBCorruptedError(EPUBExtractionError):
    """The EPUB file is corrupted or unreadable."""


class EPUBEmptyError(EPUBExtractionError):
    """The EPUB contains no extractable text."""


class EPUBFileNotFoundError(EPUBExtractionError):
    """The EPUB file does not exist at the given path."""


# ---------------------------------------------------------------------------
# Quality heuristics
# ---------------------------------------------------------------------------

# Minimum ratio of non-whitespace characters to total characters for a chapter
# to be considered "well-extracted". Below this, the chapter likely failed.
_MIN_CONTENT_RATIO = 0.3

# Minimum characters per chapter to be considered non-empty (average).
_MIN_CHARS_PER_PAGE = 20

# Common garbage patterns that indicate failed extraction
_GARBAGE_PATTERNS = re.compile(
    r"[^\x00-\x7F\u00C0-\u024F\u1E00-\u1EFF\u2000-\u206F\u3000-\u303F\uFF00-\uFFEF]"
    r"{10,}"  # Long runs of unusual Unicode
)

# Patterns that suggest OCR-like garbage (repeated single chars, control codes)
_OCR_GARBAGE = re.compile(r"([\x00-\x08\x0E-\x1F]){5,}")


def _compute_extraction_quality(
    pages: list[str],
    page_count: int,
    metadata: dict[str, Any],
) -> float:
    """Compute a quality score 0.0-1.0 for the extraction result.

    Heuristics:
    - Ratio of chapters with meaningful content
    - Average content density (non-whitespace ratio)
    - Presence of metadata (title/author)
    - Absence of garbage patterns

    Returns:
        Float between 0.0 (terrible) and 1.0 (excellent).
    """
    if not pages or page_count == 0:
        return 0.0

    score = 0.0

    # 1. Page coverage: what fraction of chapters have content? (0-0.3)
    pages_with_content = sum(
        1 for p in pages if len(p.strip()) >= _MIN_CHARS_PER_PAGE
    )
    page_ratio = pages_with_content / page_count
    score += page_ratio * 0.3

    # 2. Content density: average non-whitespace ratio (0-0.3)
    densities = []
    for page_text in pages:
        if not page_text:
            densities.append(0.0)
            continue
        total = len(page_text)
        non_ws = len(page_text.strip())
        densities.append(non_ws / total if total > 0 else 0.0)

    avg_density = sum(densities) / len(densities) if densities else 0.0
    score += min(avg_density, 1.0) * 0.3

    # 3. Garbage penalty: check for extraction artifacts (-0.2 max)
    full_text = "\n".join(pages)
    garbage_matches = len(_GARBAGE_PATTERNS.findall(full_text))
    ocr_garbage_matches = len(_OCR_GARBAGE.findall(full_text))
    garbage_penalty = min((garbage_matches + ocr_garbage_matches) * 0.02, 0.2)
    score -= garbage_penalty

    # 4. Metadata bonus: having title or author is a good sign (0-0.1)
    has_title = bool(metadata.get("title"))
    has_author = bool(metadata.get("author"))
    score += (0.05 if has_title else 0.0) + (0.05 if has_author else 0.0)

    # 5. Overall volume: reasonable amount of text (0-0.3)
    total_chars = sum(len(p) for p in pages)
    expected_min = page_count * _MIN_CHARS_PER_PAGE
    volume_ratio = min(total_chars / (expected_min * 10), 1.0) if expected_min > 0 else 0.0
    score += volume_ratio * 0.3

    return max(0.0, min(1.0, score))


def _clean_metadata(raw_metadata: dict[str, Any]) -> dict[str, Any]:
    """Clean and normalize EPUB metadata.

    EPUB metadata from ebooklib may contain None values, inconsistent
    key names, or extra formatting. This normalizes them.
    """
    cleaned: dict[str, Any] = {}

    key_map = {
        "title": "title",
        "creator": "author",
        "subject": "subject",
        "description": "description",
        "publisher": "publisher",
        "contributor": "contributor",
        "date": "date",
        "type": "type",
        "format": "format",
        "identifier": "identifier",
        "source": "source",
        "language": "language",
        "relation": "relation",
        "coverage": "coverage",
        "rights": "rights",
    }

    for raw_key, clean_key in key_map.items():
        value = raw_metadata.get(raw_key)
        if value is None:
            continue
        # Convert bytes to str if needed
        if isinstance(value, bytes):
            try:
                value = value.decode("utf-8", errors="replace")
            except UnicodeDecodeError:
                continue
        if isinstance(value, str) and value.strip():
            cleaned[clean_key] = value.strip()
        elif isinstance(value, (int, float, bool)):
            cleaned[clean_key] = value

    return cleaned


# ---------------------------------------------------------------------------
# HTML text extraction
# ---------------------------------------------------------------------------

def _extract_text_from_html(html_content: str) -> str:
    """Extract readable text from HTML content using BeautifulSoup.

    Args:
        html_content: Raw HTML string from an EPUB chapter.

    Returns:
        Cleaned text content with normalized whitespace.
    """
    soup = BeautifulSoup(html_content, "html.parser")

    # Remove script and style elements
    for element in soup(["script", "style"]):
        element.decompose()

    text = soup.get_text(separator="\n")

    # Normalize whitespace: collapse multiple blank lines
    lines = (line.strip() for line in text.splitlines())
    # Remove empty lines but keep paragraph breaks
    non_empty_lines = [line for line in lines if line]
    return "\n".join(non_empty_lines)


# ---------------------------------------------------------------------------
# Metadata extraction from ebooklib
# ---------------------------------------------------------------------------

def _get_epub_metadata(book: Any) -> dict[str, Any]:
    """Extract metadata from an ebooklib Book object.

    Args:
        book: An ebooklib.epub.EpubBook instance.

    Returns:
        Dictionary with normalized metadata keys.
    """
    raw_metadata: dict[str, Any] = {}

    # ebooklib returns metadata as list of (value, attrs) tuples
    metadata_fields = [
        "title", "creator", "subject", "description",
        "publisher", "contributor", "date", "type",
        "format", "identifier", "source", "language",
        "relation", "coverage", "rights",
    ]

    for field_name in metadata_fields:
        values = book.get_metadata("DC", field_name)
        if values:
            # Take the first value; join multiples with "; "
            first_value = values[0][0] if values else None
            if first_value:
                raw_metadata[field_name] = first_value

    return _clean_metadata(raw_metadata)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_epub(
    file_path: str | Path,
) -> ExtractionResult:
    """Extract text and metadata from an EPUB file.

    Uses ebooklib to read the EPUB structure and BeautifulSoup to extract
    text from internal HTML/XHTML documents.

    Args:
        file_path: Path to the EPUB file.

    Returns:
        ExtractionResult containing full_text, pages (per-chapter),
        metadata, page_count (chapter count), extraction_quality,
        and any errors encountered.

    Raises:
        EPUBFileNotFoundError: If the file does not exist.
        EPUBCorruptedError: If the file cannot be opened or parsed.
        EPUBEmptyError: If the file contains no chapters or no extractable text.
        EPUBExtractionError: For other unrecoverable extraction failures.

    Example::

        result = extract_epub("book.epub")
        print(f"Extracted {result.page_count} chapters")
        print(f"Quality: {result.extraction_quality:.2f}")
        print(result.full_text[:500])
    """
    path = Path(file_path)

    # Validate file exists
    if not path.exists():
        raise EPUBFileNotFoundError(f"File not found: {file_path}")
    if not path.is_file():
        raise EPUBFileNotFoundError(f"Not a file: {file_path}")

    # Validate extension
    if path.suffix.lower() not in (".epub",):
        logger.warning("File '%s' does not have .epub extension", file_path)

    # Read EPUB
    try:
        book = ebooklib.epub.read_epub(str(path))
    except Exception as exc:
        raise EPUBCorruptedError(
            f"Cannot read EPUB '{file_path}': {exc}"
        ) from exc

    # Extract metadata
    try:
        metadata = _get_epub_metadata(book)
    except Exception as exc:
        logger.warning("Failed to extract metadata from '%s': %s", file_path, exc)
        metadata = {}

    # Extract text from document items (chapters)
    errors: list[str] = []
    pages: list[str] = []

    for item in book.get_items():
        # Only process document items (skip images, stylesheets, etc.)
        if item.get_type() != ebooklib.ITEM_DOCUMENT:
            continue

        try:
            content = item.get_content()
            if isinstance(content, bytes):
                html_text = content.decode("utf-8", errors="replace")
            else:
                html_text = str(content)

            chapter_text = _extract_text_from_html(html_text)
            pages.append(chapter_text)
        except Exception as exc:
            chapter_name = item.get_name() if hasattr(item, "get_name") else "unknown"
            errors.append(f"Error extracting chapter '{chapter_name}': {exc}")
            pages.append("")

    # Validate we got content
    if not pages:
        raise EPUBEmptyError(
            f"EPUB contains no document chapters: {file_path}"
        )

    # Check if all pages are empty
    full_text = "\n".join(pages)
    if not full_text.strip():
        raise EPUBEmptyError(
            f"EPUB contains no extractable text: {file_path}"
        )

    page_count = len(pages)
    quality = _compute_extraction_quality(pages, page_count, metadata)

    return ExtractionResult(
        full_text=full_text,
        pages=pages,
        metadata=metadata,
        page_count=page_count,
        extraction_quality=quality,
        extractor_used="ebooklib",
        errors=errors,
    )
