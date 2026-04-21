"""PDF text extraction using pymupdf (primary) with pdfplumber fallback.

Provides robust extraction with quality heuristics, metadata retrieval,
and comprehensive error handling for the research-library ingestion pipeline.

Usage:
    result = extract_pdf("/path/to/document.pdf")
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
    """Structured result from PDF extraction.

    Attributes:
        full_text: Concatenated text from all pages.
        pages: Per-page extracted text strings.
        metadata: PDF metadata dict (title, author, subject, etc.).
        page_count: Total number of pages in the document.
        extraction_quality: Float 0.0-1.0 indicating extraction confidence.
        extractor_used: Name of the extractor that succeeded ("pymupdf", "pdfplumber", or "ocr").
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

class PDFExtractionError(Exception):
    """Base exception for PDF extraction failures."""


class PDFCorruptedError(PDFExtractionError):
    """The PDF file is corrupted or unreadable."""


class PDFProtectedError(PDFExtractionError):
    """The PDF is password-protected and no password was provided."""


class PDFEmptyError(PDFExtractionError):
    """The PDF contains no extractable text."""


class PDFFileNotFoundError(PDFExtractionError):
    """The PDF file does not exist at the given path."""


# ---------------------------------------------------------------------------
# Quality heuristics
# ---------------------------------------------------------------------------

# Minimum ratio of non-whitespace characters to total characters for a page
# to be considered "well-extracted". Below this, the page likely failed.
_MIN_CONTENT_RATIO = 0.3

# Minimum characters per page to be considered non-empty (average).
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
    """Clean and normalize PDF metadata.

    PDF metadata often contains None values, binary strings, or
    inconsistent key names. This normalizes them.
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
        "encryption": "encryption",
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
# pymupdf extractor (primary)
# ---------------------------------------------------------------------------

def _extract_with_pymupdf(file_path: Path) -> ExtractionResult:
    """Extract text and metadata from a PDF using pymupdf.

    Args:
        file_path: Path to the PDF file.

    Returns:
        ExtractionResult with extracted content.

    Raises:
        PDFCorruptedError: If the file cannot be opened.
        PDFProtectedError: If the file is encrypted.
    """
    try:
        import pymupdf
    except ImportError:
        raise PDFExtractionError(
            "pymupdf is not installed. Install with: pip install pymupdf"
        )

    errors: list[str] = []

    try:
        doc = pymupdf.open(str(file_path))
    except Exception as exc:
        raise PDFCorruptedError(
            f"Cannot open PDF '{file_path}': {exc}"
        ) from exc

    try:
        # Check encryption
        if doc.is_encrypted:
            # Try empty password (many PDFs use owner-password-only encryption)
            if not doc.authenticate(""):
                doc.close()
                raise PDFProtectedError(
                    f"PDF '{file_path}' is password-protected and no password was provided."
                )
            errors.append("PDF was encrypted with owner password only; authenticated with empty password.")

        page_count = len(doc)
        pages: list[str] = []
        metadata = _clean_metadata(doc.metadata or {})

        for page_num in range(page_count):
            try:
                page = doc[page_num]
                text = page.get_text("text")
                pages.append(text)
            except Exception as exc:
                errors.append(f"Error extracting page {page_num}: {exc}")
                pages.append("")

        full_text = "\n".join(pages)
        quality = _compute_extraction_quality(pages, page_count, metadata)

        return ExtractionResult(
            full_text=full_text,
            pages=pages,
            metadata=metadata,
            page_count=page_count,
            extraction_quality=quality,
            extractor_used="pymupdf",
            errors=errors,
        )
    finally:
        doc.close()


# ---------------------------------------------------------------------------
# pdfplumber extractor (fallback)
# ---------------------------------------------------------------------------

def _extract_with_pdfplumber(file_path: Path) -> ExtractionResult:
    """Extract text from a PDF using pdfplumber as a fallback.

    Args:
        file_path: Path to the PDF file.

    Returns:
        ExtractionResult with extracted content.

    Raises:
        PDFExtractionError: If pdfplumber is not installed.
        PDFCorruptedError: If the file cannot be processed.
    """
    try:
        import pdfplumber
    except ImportError:
        raise PDFExtractionError(
            "pdfplumber is not installed. Install with: pip install pdfplumber"
        )

    errors: list[str] = []

    try:
        pdf = pdfplumber.open(str(file_path))
    except Exception as exc:
        raise PDFCorruptedError(
            f"pdfplumber cannot open PDF '{file_path}': {exc}"
        ) from exc

    try:
        page_count = len(pdf.pages)
        pages: list[str] = []
        metadata = _clean_metadata(pdf.metadata or {})

        for page_num in range(page_count):
            try:
                page = pdf.pages[page_num]
                text = page.extract_text() or ""
                pages.append(text)
            except Exception as exc:
                errors.append(f"pdfplumber error on page {page_num}: {exc}")
                pages.append("")

        full_text = "\n".join(pages)
        quality = _compute_extraction_quality(pages, page_count, metadata)

        return ExtractionResult(
            full_text=full_text,
            pages=pages,
            metadata=metadata,
            page_count=page_count,
            extraction_quality=quality,
            extractor_used="pdfplumber",
            errors=errors,
        )
    finally:
        pdf.close()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_pdf(
    file_path: str | Path,
    *,
    fallback: bool = True,
    ocr: bool = True,
    ocr_languages: list[str] | None = None,
) -> ExtractionResult:
    """Extract text and metadata from a PDF file.

    Uses pymupdf as the primary extractor. If extraction fails or produces
    low-quality results, falls back to pdfplumber (if installed and fallback
    is enabled). If both extractors fail or produce low-quality results and
    OCR is enabled, attempts OCR extraction via Tesseract.

    Args:
        file_path: Path to the PDF file.
        fallback: If True, attempt pdfplumber when pymupdf fails or returns
                  poor quality results.
        ocr: If True, attempt OCR when text extraction produces low quality
             (< 0.3) or empty results. Default: True.
        ocr_languages: Languages for OCR as Tesseract codes or full names.
                       Default: ['eng', 'spa'].

    Returns:
        ExtractionResult containing full_text, pages, metadata, page_count,
        extraction_quality, and any errors encountered.

    Raises:
        PDFFileNotFoundError: If the file does not exist.
        PDFCorruptedError: If the file cannot be opened by any extractor.
        PDFProtectedError: If the file is encrypted without a password.
        PDFEmptyError: If the file contains no pages or no extractable text.
        PDFExtractionError: For other unrecoverable extraction failures.

    Example::

        result = extract_pdf("paper.pdf")
        print(f"Extracted {result.page_count} pages")
        print(f"Quality: {result.extraction_quality:.2f}")
        print(result.full_text[:500])

        # With OCR disabled for performance on known text PDFs
        result = extract_pdf("paper.pdf", ocr=False)

        # With custom OCR languages
        result = extract_pdf("paper.pdf", ocr_languages=["eng", "fra"])
    """
    if ocr_languages is None:
        ocr_languages = ["eng", "spa"]

    path = Path(file_path)

    # Validate file exists
    if not path.exists():
        raise PDFFileNotFoundError(f"File not found: {file_path}")
    if not path.is_file():
        raise PDFFileNotFoundError(f"Not a file: {file_path}")

    # Validate extension
    if path.suffix.lower() != ".pdf":
        logger.warning("File '%s' does not have .pdf extension", file_path)

    # Attempt primary extraction with pymupdf
    primary_result: ExtractionResult | None = None
    primary_error: Exception | None = None

    try:
        primary_result = _extract_with_pymupdf(path)
        logger.debug(
            "pymupdf extracted %d pages from '%s' (quality: %.2f)",
            primary_result.page_count,
            file_path,
            primary_result.extraction_quality,
        )
    except PDFProtectedError:
        # Don't fallback on protected files — they'll also fail with pdfplumber/OCR
        raise
    except (PDFCorruptedError, PDFExtractionError) as exc:
        primary_error = exc
        logger.warning(
            "pymupdf failed for '%s': %s", file_path, exc
        )

    # Check if primary extraction is good enough
    if primary_result is not None:
        if primary_result.page_count == 0:
            raise PDFEmptyError(f"PDF has zero pages: {file_path}")

        if not primary_result.full_text.strip():
            # pymupdf returned empty text — try fallback
            if fallback:
                logger.info(
                    "pymupdf returned empty text for '%s', attempting pdfplumber fallback",
                    file_path,
                )
                primary_result.errors.append(
                    "pymupdf returned empty text; attempting fallback."
                )
            else:
                # Skip pdfplumber but maybe try OCR
                if not ocr:
                    raise PDFEmptyError(
                        f"PDF contains no extractable text: {file_path}"
                    )
        elif primary_result.extraction_quality >= 0.3:
            # Good enough quality — return primary result
            return primary_result
        else:
            # Low quality — log and try fallback if enabled
            if fallback:
                logger.info(
                    "pymupdf low quality (%.2f) for '%s', attempting pdfplumber fallback",
                    primary_result.extraction_quality,
                    file_path,
                )
                primary_result.errors.append(
                    f"pymupdf quality was low ({primary_result.extraction_quality:.2f}); "
                    "attempting fallback."
                )
            else:
                # Skip pdfplumber but maybe try OCR
                if not ocr:
                    return primary_result

    # Attempt fallback with pdfplumber
    if not fallback:
        # No pdfplumber fallback — but maybe OCR
        best_result = primary_result
    else:
        fallback_result: ExtractionResult | None = None
        try:
            fallback_result = _extract_with_pdfplumber(path)
            logger.debug(
                "pdfplumber extracted %d pages from '%s' (quality: %.2f)",
                fallback_result.page_count,
                file_path,
                fallback_result.extraction_quality,
            )
        except PDFExtractionError as exc:
            logger.warning("pdfplumber also failed for '%s': %s", file_path, exc)
            # If primary also failed, use primary error (may try OCR below)
            if primary_error and not primary_result:
                # Don't raise yet — OCR might still work
                pass
            # If primary succeeded but was low quality, keep it

        # Choose the better result between pymupdf and pdfplumber
        if primary_result is not None and fallback_result is not None:
            if primary_result.extraction_quality >= fallback_result.extraction_quality:
                # Merge errors from fallback attempt
                primary_result.errors.extend(fallback_result.errors)
                best_result = primary_result
            else:
                # Fallback is better
                fallback_result.errors = (
                    primary_result.errors + fallback_result.errors
                )
                best_result = fallback_result
        elif fallback_result is not None:
            best_result = fallback_result
        else:
            best_result = primary_result

    # Check if we have a good enough result now
    if best_result is not None:
        if best_result.page_count == 0:
            raise PDFEmptyError(f"PDF has zero pages: {file_path}")

        if best_result.full_text.strip() and best_result.extraction_quality >= 0.3:
            # Good enough result from pymupdf or pdfplumber
            return best_result

    # --- OCR fallback ---
    # Try OCR if enabled and we have no text or low quality
    _needs_ocr = False
    if best_result is not None:
        if not best_result.full_text.strip():
            _needs_ocr = True
        elif best_result.extraction_quality < 0.3:
            _needs_ocr = True
    elif primary_error is not None:
        # Primary extraction failed entirely — try OCR
        _needs_ocr = True

    if ocr and _needs_ocr:
        logger.info(
            "Text extraction quality insufficient for '%s', attempting OCR fallback",
            file_path,
        )
        try:
            from src.ingestion.extractors.ocr_extractor import extract_with_ocr

            ocr_result = extract_with_ocr(path, languages=ocr_languages)
            ocr_result.ocr_attempted = True
            ocr_result.ocr_success = True

            # Merge prior errors into OCR result
            if best_result is not None:
                ocr_result.errors = best_result.errors + ocr_result.errors
            elif primary_error is not None:
                ocr_result.errors.insert(0, f"Text extraction failed: {primary_error}")

            logger.info(
                "OCR succeeded for '%s' (quality: %.2f)",
                file_path,
                ocr_result.extraction_quality,
            )
            return ocr_result
        except PDFExtractionError as ocr_exc:
            logger.warning(
                "OCR fallback also failed for '%s': %s", file_path, ocr_exc
            )
            # OCR failed — mark attempt on best_result if we have one
            if best_result is not None:
                best_result.ocr_attempted = True
                best_result.ocr_success = False
                best_result.errors.append(f"OCR fallback failed: {ocr_exc}")
            # Fall through to return best result or raise error

    # Return the best result we have, or raise if nothing worked
    if best_result is not None:
        if not best_result.full_text.strip():
            raise PDFEmptyError(
                f"PDF contains no extractable text (OCR attempted: {best_result.ocr_attempted}): {file_path}"
            )
        return best_result

    # Nothing worked at all
    if primary_error:
        raise primary_error
    raise PDFExtractionError(f"All extractors failed for '{file_path}'")
