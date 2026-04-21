"""DJVU text extraction using djvulibre-python.

Provides robust extraction with quality heuristics, metadata retrieval,
and comprehensive error handling for the research-library ingestion pipeline.

DJVU is a document format optimized for scanned documents and images.
Unlike PDF, DJVU documents may not have a text layer (hidden text from OCR).
When no text layer exists, the extractor returns a low-quality result (0.1)
rather than failing, allowing the pipeline to decide on OCR fallback.

Usage:
    result = extract_djvu("/path/to/document.djvu")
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

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class ExtractionResult:
    """Structured result from DJVU extraction.

    Attributes:
        full_text: Concatenated text from all pages.
        pages: Per-page extracted text strings.
        metadata: Document metadata dict (title, author, subject, etc.).
        page_count: Total number of pages in the document.
        extraction_quality: Float 0.0-1.0 indicating extraction confidence.
        extractor_used: Name of the extractor that succeeded ("djvulibre").
        errors: List of non-fatal warnings/errors encountered during extraction.
        has_text_layer: Whether the DJVU document contains a hidden text layer.
    """

    full_text: str
    pages: list[str]
    metadata: dict[str, Any]
    page_count: int
    extraction_quality: float
    extractor_used: str
    errors: list[str] = field(default_factory=list)
    has_text_layer: bool = True


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class DJVUExtractionError(Exception):
    """Base exception for DJVU extraction failures."""


class DJVUCorruptedError(DJVUExtractionError):
    """The DJVU file is corrupted or unreadable."""


class DJVUEmptyError(DJVUExtractionError):
    """The DJVU contains no pages or no text layer."""


class DJVUFileNotFoundError(DJVUExtractionError):
    """The DJVU file does not exist at the given path."""


# ---------------------------------------------------------------------------
# Quality heuristics
# ---------------------------------------------------------------------------

# Minimum characters per page to be considered non-empty (average).
_MIN_CHARS_PER_PAGE = 20

# Common garbage patterns that indicate failed extraction
_GARBAGE_PATTERNS = re.compile(
    r"[^\x00-\x7F\u00C0-\u024F\u1E00-\u1EFF\u2000-\u206F\u3000-\u303F\uFF00-\uFFEF]"
    r"{10,}"  # Long runs of unusual Unicode
)

# Patterns that suggest OCR-like garbage (repeated single chars, control codes)
_OCR_GARBAGE = re.compile(r"([\x00-\x08\x0E-\x1F]){5,}")


def _compute_djvu_quality(
    pages: list[str],
    page_count: int,
    metadata: dict[str, Any],
) -> float:
    """Compute a quality score 0.0-1.0 for the DJVU extraction result.

    Heuristics:
    - Ratio of pages with meaningful content
    - Average content density (non-whitespace ratio)
    - Presence of metadata (title/author)
    - Absence of garbage patterns

    Returns:
        Float between 0.0 (terrible) and 1.0 (excellent).
    """
    if not pages or page_count == 0:
        return 0.0

    score = 0.0

    # 1. Page coverage: what fraction of pages have content? (0-0.3)
    pages_with_content = sum(
        1 for p in pages if len(p.strip()) >= _MIN_CHARS_PER_PAGE
    )
    page_ratio = pages_with_content / page_count
    score += page_ratio * 0.3

    # 2. Content density: average non-whitespace ratio (0-0.3)
    densities: list[float] = []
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


def _clean_djvu_metadata(raw_metadata: dict[str, Any]) -> dict[str, Any]:
    """Clean and normalize DJVU metadata.

    DJVU annotations may contain various key formats.
    This normalizes them to consistent snake_case keys.
    """
    cleaned: dict[str, Any] = {}

    key_map = {
        "title": "title",
        "author": "author",
        "subject": "subject",
        "keywords": "keywords",
        "creator": "creator",
        "producer": "producer",
        "creationDate": "creation_date",
        "modDate": "modification_date",
        "format": "format",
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
# djvulibre extractor
# ---------------------------------------------------------------------------

def _extract_with_djvulibre(file_path: Path) -> ExtractionResult:
    """Extract text and metadata from a DJVU file using djvulibre-python.

    Uses the djvu Python bindings (djvulibre-python / python-djvulibre) to
    open the document, iterate pages, and extract the hidden text layer.

    Args:
        file_path: Path to the DJVU file.

    Returns:
        ExtractionResult with extracted content.

    Raises:
        DJVUExtractionError: If djvulibre is not installed.
        DJVUCorruptedError: If the file cannot be opened.
    """
    try:
        import djvu
    except ImportError:
        raise DJVUExtractionError(
            "djvulibre is not installed. Install with: pip install djvulibre-python"
        )

    errors: list[str] = []

    try:
        context = djvu.Context()
    except Exception as exc:
        raise DJVUExtractionError(
            f"Failed to create djvulibre context: {exc}"
        ) from exc

    try:
        document = djvu.Document(context, str(file_path))
    except Exception as exc:
        raise DJVUCorruptedError(
            f"Cannot open DJVU '{file_path}': {exc}"
        ) from exc

    try:
        page_count = document.pages
        if page_count == 0:
            return ExtractionResult(
                full_text="",
                pages=[],
                metadata={},
                page_count=0,
                extraction_quality=0.0,
                extractor_used="djvulibre",
                has_text_layer=False,
                errors=["DJVU document has zero pages"],
            )

        pages: list[str] = []

        # Extract metadata from document annotations
        metadata: dict[str, Any] = {}
        try:
            annotations = document.get_annotations()
            if annotations is not None:
                ant = annotations.get_ant()
                if isinstance(ant, dict):
                    metadata = _clean_djvu_metadata(ant)
        except Exception as exc:
            errors.append(f"Could not read annotations: {exc}")

        # Track whether any page had text
        has_any_text = False

        for page_num in range(page_count):
            try:
                page = document.get_page(page_num)
                text = page.text() or ""
                pages.append(text)
                if text.strip():
                    has_any_text = True
            except Exception as exc:
                errors.append(f"Error extracting page {page_num}: {exc}")
                pages.append("")

        full_text = "\n".join(pages)

        # Determine if document has a text layer
        has_text_layer = has_any_text

        if not has_text_layer:
            # No text layer found — this is a scanned document without OCR
            quality = 0.1
            errors.append("No text layer found in DJVU document")
        else:
            quality = _compute_djvu_quality(pages, page_count, metadata)

        return ExtractionResult(
            full_text=full_text,
            pages=pages,
            metadata=metadata,
            page_count=page_count,
            extraction_quality=quality,
            extractor_used="djvulibre",
            errors=errors,
            has_text_layer=has_text_layer,
        )
    finally:
        try:
            del document
        except (NameError, AttributeError):
            pass


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_djvu(file_path: str | Path) -> ExtractionResult:
    """Extract text and metadata from a DJVU file.

    Uses djvulibre-python to read the document's text layer. If the
    document has no text layer (common in scanned documents), returns
    a result with quality 0.1 rather than failing, allowing the caller
    to decide on OCR fallback.

    Args:
        file_path: Path to the DJVU file.

    Returns:
        ExtractionResult containing full_text, pages, metadata, page_count,
        extraction_quality, has_text_layer, and any errors encountered.

    Raises:
        DJVUFileNotFoundError: If the file does not exist.
        DJVUCorruptedError: If the file cannot be opened.
        DJVUEmptyError: If the file contains zero pages.
        DJVUExtractionError: For other unrecoverable extraction failures.

    Example::

        result = extract_djvu("paper.djvu")
        print(f"Extracted {result.page_count} pages")
        print(f"Quality: {result.extraction_quality:.2f}")
        print(f"Has text layer: {result.has_text_layer}")

        if not result.has_text_layer:
            print("Document has no text layer, OCR may be needed")
    """
    path = Path(file_path)

    # Validate file exists
    if not path.exists():
        raise DJVUFileNotFoundError(f"File not found: {file_path}")
    if not path.is_file():
        raise DJVUFileNotFoundError(f"Not a file: {file_path}")

    # Validate extension
    if path.suffix.lower() not in (".djvu", ".djv"):
        logger.warning("File '%s' does not have .djvu extension", file_path)

    # Extract using djvulibre
    result = _extract_with_djvulibre(path)

    # Check for empty documents
    if result.page_count == 0:
        raise DJVUEmptyError(f"DJVU has zero pages: {file_path}")

    logger.debug(
        "DJVU extracted %d pages from '%s' (quality: %.2f, text layer: %s)",
        result.page_count,
        file_path,
        result.extraction_quality,
        result.has_text_layer,
    )

    return result
