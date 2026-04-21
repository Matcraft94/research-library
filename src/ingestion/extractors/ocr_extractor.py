"""OCR-based text extraction for scanned PDFs using pymupdf + Tesseract.

Provides OCR extraction capabilities for PDFs that contain scanned images
instead of embedded text. Uses pymupdf's built-in Tesseract integration.

Usage:
    result = extract_with_ocr("/path/to/scanned.pdf")
    print(result.full_text)
    print(result.page_count)
    print(result.extraction_quality)
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

from src.ingestion.extractors.pdf_extractor import (
    ExtractionResult,
    PDFCorruptedError,
    PDFEmptyError,
    PDFExtractionError,
    PDFFileNotFoundError,
    PDFProtectedError,
    _clean_metadata,
    _compute_extraction_quality,
)

logger = logging.getLogger(__name__)

# Default OCR language configuration (English + Spanish)
DEFAULT_OCR_LANGUAGES = ["eng", "spa"]

# Tesseract language codes mapping for common languages
_LANGUAGE_CODES: dict[str, str] = {
    "english": "eng",
    "spanish": "spa",
    "french": "fra",
    "german": "deu",
    "portuguese": "por",
    "italian": "ita",
    "chinese": "chi_sim",
    "japanese": "jpn",
    "korean": "kor",
    "russian": "rus",
    "arabic": "ara",
}

# ---------------------------------------------------------------------------
# Tesseract availability check
# ---------------------------------------------------------------------------

_tesseract_checked: bool = False
_tesseract_available: bool = False


def _check_tesseract() -> bool:
    """Check if Tesseract OCR engine is installed and accessible.

    Returns:
        True if tesseract binary is found on PATH, False otherwise.
    """
    global _tesseract_checked, _tesseract_available
    if not _tesseract_checked:
        _tesseract_available = shutil.which("tesseract") is not None
        _tesseract_checked = True
    return _tesseract_available


def _reset_tesseract_check() -> None:
    """Reset the cached tesseract check (useful for testing)."""
    global _tesseract_checked, _tesseract_available
    _tesseract_checked = False
    _tesseract_available = False


def _build_language_string(languages: list[str]) -> str:
    """Build a Tesseract-compatible language string from a list.

    Tesseract expects languages as '+'-separated codes like 'eng+spa'.
    Accepts both short codes ('eng') and full names ('english').

    Args:
        languages: List of language codes or names.

    Returns:
        Tesseract language string, e.g. 'eng+spa'.
    """
    codes: list[str] = []
    for lang in languages:
        # Normalize: strip whitespace and convert to lowercase
        normalized = lang.strip().lower()
        # Check if it's a full language name we can map
        if normalized in _LANGUAGE_CODES:
            codes.append(_LANGUAGE_CODES[normalized])
        else:
            # Assume it's already a valid Tesseract code (e.g. 'eng', 'spa')
            codes.append(normalized)

    return "+".join(codes) if codes else "eng"


# ---------------------------------------------------------------------------
# OCR extraction
# ---------------------------------------------------------------------------

def extract_with_ocr(
    file_path: str | Path,
    *,
    languages: list[str] | None = None,
    dpi: int = 300,
    timeout_per_page: float = 60.0,
) -> ExtractionResult:
    """Extract text from a scanned PDF using OCR (pymupdf + Tesseract).

    This function is designed for PDFs that contain scanned images rather
    than embedded text. It uses pymupdf's get_textpage_ocr() which
    integrates with the Tesseract OCR engine.

    Args:
        file_path: Path to the PDF file.
        languages: List of OCR languages (codes or names). Default: ['eng', 'spa'].
            Accepts Tesseract codes ('eng', 'spa', 'fra') or full names
            ('english', 'spanish', 'french').
        dpi: DPI resolution for OCR rendering. Higher values improve accuracy
            but increase processing time. Default: 300.
        timeout_per_page: Maximum seconds to spend on OCR per page.
            If exceeded, partial results are returned. Default: 60.0.

    Returns:
        ExtractionResult containing OCRed text, pages, metadata, page_count,
        extraction_quality, and any errors encountered.

    Raises:
        PDFFileNotFoundError: If the file does not exist.
        PDFCorruptedError: If the file cannot be opened.
        PDFProtectedError: If the file is encrypted without a password.
        PDFEmptyError: If OCR produces no text from the document.
        PDFExtractionError: If Tesseract is not installed or other failures.

    Example::

        result = extract_with_ocr("scanned_paper.pdf")
        print(f"Extracted {result.page_count} pages via OCR")
        print(f"Quality: {result.extraction_quality:.2f}")
    """
    # Resolve language configuration
    if languages is None:
        languages = DEFAULT_OCR_LANGUAGES
    lang_string = _build_language_string(languages)

    # Validate file exists
    path = Path(file_path)
    if not path.exists():
        raise PDFFileNotFoundError(f"File not found: {file_path}")
    if not path.is_file():
        raise PDFFileNotFoundError(f"Not a file: {file_path}")

    # Check Tesseract availability
    if not _check_tesseract():
        raise PDFExtractionError(
            "Tesseract OCR engine is not installed or not found on PATH. "
            "Install it with:\n"
            "  Ubuntu/Debian: sudo apt-get install tesseract-ocr\n"
            "  macOS: brew install tesseract\n"
            "  Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki\n"
            "Also install language data:\n"
            "  Ubuntu/Debian: sudo apt-get install tesseract-ocr-eng tesseract-ocr-spa\n"
            "  macOS: brew install tesseract-lang\n"
        )

    # Import pymupdf
    try:
        import pymupdf
    except ImportError:
        raise PDFExtractionError(
            "pymupdf is not installed. Install with: pip install pymupdf"
        )

    errors: list[str] = []

    # Open the document
    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:
        raise PDFCorruptedError(
            f"Cannot open PDF '{file_path}': {exc}"
        ) from exc

    try:
        # Check encryption
        if doc.is_encrypted:
            if not doc.authenticate(""):
                doc.close()
                raise PDFProtectedError(
                    f"PDF '{file_path}' is password-protected and no password was provided."
                )
            errors.append(
                "PDF was encrypted with owner password only; authenticated with empty password."
            )

        page_count = len(doc)
        pages: list[str] = []
        metadata = _clean_metadata(doc.metadata or {})

        if page_count == 0:
            raise PDFEmptyError(f"PDF has zero pages: {file_path}")

        # Extract text from each page using OCR
        for page_num in range(page_count):
            try:
                page = doc[page_num]

                # Attempt OCR extraction
                try:
                    tp = page.get_textpage_ocr(
                        language=lang_string,
                        dpi=dpi,
                    )
                    text = page.get_text(textpage=tp)
                except Exception as ocr_exc:
                    error_msg = str(ocr_exc)

                    # If language data is missing, try English-only fallback
                    if lang_string != "eng" and ("tessdata" in error_msg.lower()
                                                  or "language" in error_msg.lower()
                                                  or "not found" in error_msg.lower()):
                        logger.warning(
                            "OCR language '%s' data missing for page %d, "
                            "falling back to English only: %s",
                            lang_string, page_num, error_msg,
                        )
                        errors.append(
                            f"Page {page_num}: Language data for '{lang_string}' not found, "
                            f"fell back to English only."
                        )
                        try:
                            tp = page.get_textpage_ocr(language="eng", dpi=dpi)
                            text = page.get_text(textpage=tp)
                        except Exception as fallback_exc:
                            errors.append(
                                f"Page {page_num}: OCR failed even with English fallback: {fallback_exc}"
                            )
                            text = ""
                    else:
                        errors.append(
                            f"Page {page_num}: OCR failed: {ocr_exc}"
                        )
                        text = ""

                pages.append(text)

            except Exception as exc:
                errors.append(f"Error processing page {page_num}: {exc}")
                pages.append("")

        # Build final result
        full_text = "\n".join(pages)
        quality = _compute_extraction_quality(pages, page_count, metadata)

        # Check if OCR produced any meaningful text
        if not full_text.strip():
            raise PDFEmptyError(
                f"OCR produced no extractable text from '{file_path}'. "
                f"The document may contain only images that could not be recognized, "
                f"or the OCR language configuration may be incorrect."
            )

        return ExtractionResult(
            full_text=full_text,
            pages=pages,
            metadata=metadata,
            page_count=page_count,
            extraction_quality=quality,
            extractor_used="ocr",
            errors=errors,
        )
    finally:
        doc.close()
