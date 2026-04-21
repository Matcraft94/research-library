"""Unit tests for PDF text extraction.

Tests cover:
- Quality heuristics (_compute_extraction_quality)
- Metadata cleaning (_clean_metadata)
- Error handling (missing files, corrupted, protected, empty)
- Primary + fallback extraction flow
- ExtractionResult data model
"""

from __future__ import annotations

import tempfile
import os
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from src.ingestion.extractors.pdf_extractor import (
    ExtractionResult,
    PDFCorruptedError,
    PDFEmptyError,
    PDFExtractionError,
    PDFFileNotFoundError,
    PDFProtectedError,
    _clean_metadata,
    _compute_extraction_quality,
    extract_pdf,
)


# ===========================================================================
# Quality heuristics tests
# ===========================================================================

class TestComputeExtractionQuality:
    """Tests for _compute_extraction_quality."""

    def test_perfect_quality(self):
        """High-quality extraction with metadata should score near 1.0."""
        pages = [
            "This is a well-formed paragraph with enough content to pass "
            "the minimum threshold for quality scoring. " * 5
            for _ in range(10)
        ]
        metadata = {"title": "Test Doc", "author": "Test Author"}
        quality = _compute_extraction_quality(pages, 10, metadata)
        assert quality >= 0.8
        assert quality <= 1.0

    def test_empty_pages_quality(self):
        """Empty pages should score 0.0."""
        quality = _compute_extraction_quality([], 0, {})
        assert quality == 0.0

    def test_all_empty_pages_list(self):
        """List of empty strings should score very low."""
        pages = ["", "", "", ""]
        quality = _compute_extraction_quality(pages, 4, {})
        assert quality < 0.3

    def test_partial_content(self):
        """Some pages with content, some empty."""
        pages = [
            "Enough text to pass the minimum threshold for content quality. " * 3,
            "",
            "",
        ]
        metadata = {}
        quality = _compute_extraction_quality(pages, 3, metadata)
        assert 0.0 < quality < 0.7

    def test_metadata_bonus(self):
        """Having metadata should increase quality."""
        pages = ["Some content here that is long enough. " * 5 for _ in range(3)]
        quality_no_meta = _compute_extraction_quality(pages, 3, {})
        quality_with_meta = _compute_extraction_quality(
            pages, 3, {"title": "Test", "author": "Author"}
        )
        assert quality_with_meta > quality_no_meta

    def test_quality_bounded_0_to_1(self):
        """Quality should always be between 0.0 and 1.0."""
        # Extreme case: lots of garbage
        pages = ["\x00\x01\x02\x03\x04\x05" * 100 for _ in range(50)]
        quality = _compute_extraction_quality(pages, 50, {})
        assert 0.0 <= quality <= 1.0

    def test_single_page(self):
        """Single page extraction should work."""
        pages = ["A" * 500]
        quality = _compute_extraction_quality(pages, 1, {"title": "Doc"})
        assert quality > 0.3


# ===========================================================================
# Metadata cleaning tests
# ===========================================================================

class TestCleanMetadata:
    """Tests for _clean_metadata."""

    def test_normal_metadata(self):
        raw = {"title": "  My Title  ", "author": "Author Name"}
        cleaned = _clean_metadata(raw)
        assert cleaned == {"title": "My Title", "author": "Author Name"}

    def test_none_values_skipped(self):
        raw = {"title": "Title", "author": None, "subject": None}
        cleaned = _clean_metadata(raw)
        assert "author" not in cleaned
        assert "subject" not in cleaned
        assert cleaned["title"] == "Title"

    def test_bytes_values_decoded(self):
        raw = {"creationDate": b"D:20240101000000"}
        cleaned = _clean_metadata(raw)
        assert cleaned["creation_date"] == "D:20240101000000"

    def test_empty_string_skipped(self):
        raw = {"title": "   ", "author": "Real Author"}
        cleaned = _clean_metadata(raw)
        assert "title" not in cleaned
        assert cleaned["author"] == "Real Author"

    def test_empty_dict(self):
        assert _clean_metadata({}) == {}

    def test_numeric_values_preserved(self):
        raw = {"format": "PDF 1.6", "encryption": 1}
        cleaned = _clean_metadata(raw)
        assert cleaned["format"] == "PDF 1.6"

    def test_key_mapping(self):
        """Keys should be mapped to snake_case."""
        raw = {
            "creationDate": "2024-01-01",
            "modDate": "2024-06-01",
        }
        cleaned = _clean_metadata(raw)
        assert "creation_date" in cleaned
        assert "modification_date" in cleaned


# ===========================================================================
# Error handling tests
# ===========================================================================

class TestErrorHandling:
    """Tests for error conditions."""

    def test_file_not_found(self):
        with pytest.raises(PDFFileNotFoundError, match="File not found"):
            extract_pdf("/nonexistent/path/document.pdf")

    def test_not_a_file(self, tmp_path):
        """Directory path should raise PDFFileNotFoundError."""
        with pytest.raises(PDFFileNotFoundError, match="Not a file"):
            extract_pdf(str(tmp_path))

    def test_corrupted_pdf(self, tmp_path):
        """Non-PDF content in a .pdf file should raise PDFCorruptedError."""
        bad_pdf = tmp_path / "bad.pdf"
        bad_pdf.write_text("This is not a PDF file at all")
        with pytest.raises(PDFCorruptedError):
            extract_pdf(str(bad_pdf))


# ===========================================================================
# ExtractionResult model tests
# ===========================================================================

class TestExtractionResult:
    """Tests for ExtractionResult dataclass."""

    def test_creation(self):
        result = ExtractionResult(
            full_text="Hello",
            pages=["Hello"],
            metadata={"title": "Test"},
            page_count=1,
            extraction_quality=0.9,
            extractor_used="pymupdf",
        )
        assert result.full_text == "Hello"
        assert result.page_count == 1
        assert result.extractor_used == "pymupdf"
        assert result.errors == []  # default

    def test_with_errors(self):
        result = ExtractionResult(
            full_text="",
            pages=[""],
            metadata={},
            page_count=1,
            extraction_quality=0.0,
            extractor_used="pymupdf",
            errors=["Page 0 failed"],
        )
        assert len(result.errors) == 1


# ===========================================================================
# Integration-level tests with real PDF
# ===========================================================================

class TestExtractPDFReal:
    """Tests using a real PDF file (if pymupdf is available)."""

    @pytest.fixture
    def sample_pdf_path(self):
        """Find a real PDF for testing."""
        import glob
        pdfs = glob.glob(
            "/home/lucy/Respaldos_Disco/Completo_Documentos/Biblioteca/**/*.pdf",
            recursive=True,
        )
        if not pdfs:
            pytest.skip("No PDF files available for testing")
        return pdfs[0]

    def test_real_extraction(self, sample_pdf_path):
        """Test extraction with a real PDF file."""
        result = extract_pdf(sample_pdf_path)
        assert isinstance(result, ExtractionResult)
        assert result.page_count > 0
        assert len(result.pages) == result.page_count
        assert result.extractor_used in ("pymupdf", "pdfplumber")
        assert 0.0 <= result.extraction_quality <= 1.0
        assert isinstance(result.metadata, dict)

    def test_fallback_false(self, sample_pdf_path):
        """With fallback=False, should still extract if pymupdf works."""
        result = extract_pdf(sample_pdf_path, fallback=False)
        assert result.extractor_used == "pymupdf"

    def test_pathlib_path(self, sample_pdf_path):
        """Should accept pathlib.Path objects."""
        result = extract_pdf(Path(sample_pdf_path))
        assert isinstance(result, ExtractionResult)


# ===========================================================================
# Mocked fallback tests
# ===========================================================================

class TestFallbackBehavior:
    """Tests for fallback logic using mocks."""

    def test_pymupdf_failure_tries_fallback(self, tmp_path):
        """When pymupdf fails, pdfplumber should be tried."""
        fake_pdf = tmp_path / "test.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4 fake")  # Minimal PDF header

        mock_result = ExtractionResult(
            full_text="Fallback text",
            pages=["Fallback text"],
            metadata={},
            page_count=1,
            extraction_quality=0.8,
            extractor_used="pdfplumber",
        )

        with patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pymupdf",
            side_effect=PDFCorruptedError("pymupdf failed"),
        ), patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pdfplumber",
            return_value=mock_result,
        ):
            result = extract_pdf(str(fake_pdf), fallback=True)
            assert result.extractor_used == "pdfplumber"
            assert result.full_text == "Fallback text"

    def test_no_fallback_when_disabled(self, tmp_path):
        """When fallback=False, should raise on pymupdf failure."""
        fake_pdf = tmp_path / "test.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4 fake")

        with patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pymupdf",
            side_effect=PDFCorruptedError("pymupdf failed"),
        ):
            with pytest.raises(PDFCorruptedError):
                extract_pdf(str(fake_pdf), fallback=False)

    def test_pymupdf_low_quality_triggers_fallback(self, tmp_path):
        """Low quality from pymupdf should trigger pdfplumber fallback."""
        fake_pdf = tmp_path / "test.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4 fake")

        low_quality_result = ExtractionResult(
            full_text="   ",  # Mostly whitespace
            pages=["   "],
            metadata={},
            page_count=1,
            extraction_quality=0.1,
            extractor_used="pymupdf",
        )

        better_result = ExtractionResult(
            full_text="Real content from pdfplumber with enough text to pass quality checks",
            pages=["Real content from pdfplumber with enough text to pass quality checks"],
            metadata={"title": "Recovered"},
            page_count=1,
            extraction_quality=0.85,
            extractor_used="pdfplumber",
        )

        with patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pymupdf",
            return_value=low_quality_result,
        ), patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pdfplumber",
            return_value=better_result,
        ):
            result = extract_pdf(str(fake_pdf), fallback=True)
            assert result.extractor_used == "pdfplumber"
            assert result.extraction_quality > low_quality_result.extraction_quality

    def test_both_fail_raises_primary_error(self, tmp_path):
        """When both extractors fail, primary error should be raised."""
        fake_pdf = tmp_path / "test.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4 fake")

        with patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pymupdf",
            side_effect=PDFCorruptedError("pymupdf: corrupted"),
        ), patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pdfplumber",
            side_effect=PDFExtractionError("pdfplumber: not installed"),
        ):
            with pytest.raises(PDFCorruptedError, match="pymupdf: corrupted"):
                extract_pdf(str(fake_pdf), fallback=True)

    def test_protected_error_no_fallback(self, tmp_path):
        """PDFProtectedError should NOT trigger fallback."""
        fake_pdf = tmp_path / "test.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4 fake")

        with patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pymupdf",
            side_effect=PDFProtectedError("Password required"),
        ):
            with pytest.raises(PDFProtectedError, match="Password required"):
                extract_pdf(str(fake_pdf), fallback=True)


# ===========================================================================
# OCR integration tests
# ===========================================================================

class TestOCRFallback:
    """Tests for OCR fallback integration in extract_pdf."""

    @pytest.fixture
    def fake_pdf(self, tmp_path):
        """Create a minimal fake PDF file for testing."""
        pdf = tmp_path / "test.pdf"
        pdf.write_bytes(b"%PDF-1.4 fake")
        return pdf

    def _make_low_quality_result(self, extractor="pymupdf"):
        """Create a low-quality ExtractionResult simulating failed text extraction."""
        return ExtractionResult(
            full_text="   ",
            pages=["   "],
            metadata={},
            page_count=1,
            extraction_quality=0.1,
            extractor_used=extractor,
        )

    def _make_ocr_result(self):
        """Create a good OCR ExtractionResult."""
        return ExtractionResult(
            full_text="OCR extracted text with sufficient content for quality scoring " * 5,
            pages=["OCR extracted text with sufficient content for quality scoring " * 5],
            metadata={"title": "Scanned Doc"},
            page_count=1,
            extraction_quality=0.7,
            extractor_used="ocr",
        )

    def test_ocr_attempted_when_quality_low(self, fake_pdf):
        """OCR should be attempted when extraction quality is below 0.3."""
        low_quality = self._make_low_quality_result()
        ocr_result = self._make_ocr_result()

        with patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pymupdf",
            return_value=low_quality,
        ), patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pdfplumber",
            return_value=low_quality,
        ), patch(
            "src.ingestion.extractors.ocr_extractor.extract_with_ocr",
            return_value=ocr_result,
        ):
            result = extract_pdf(str(fake_pdf))
            assert result.extractor_used == "ocr"
            assert result.ocr_attempted is True
            assert result.ocr_success is True

    def test_ocr_not_attempted_when_disabled(self, fake_pdf):
        """OCR should NOT be attempted when ocr=False."""
        # Use a result with some text but low quality — so it returns
        # instead of raising PDFEmptyError
        low_result = ExtractionResult(
            full_text="Some minimal text",
            pages=["Some minimal text"],
            metadata={},
            page_count=1,
            extraction_quality=0.1,
            extractor_used="pymupdf",
        )

        with patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pymupdf",
            return_value=low_result,
        ):
            result = extract_pdf(str(fake_pdf), ocr=False, fallback=False)
            assert result.extractor_used == "pymupdf"
            assert result.ocr_attempted is False
            assert result.ocr_success is False

    def test_ocr_not_attempted_raises_empty_when_no_text(self, fake_pdf):
        """When OCR is disabled and no text exists, PDFEmptyError should be raised."""
        low_quality = self._make_low_quality_result()

        with patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pymupdf",
            return_value=low_quality,
        ):
            with pytest.raises(PDFEmptyError):
                extract_pdf(str(fake_pdf), ocr=False, fallback=False)

    def test_good_quality_skips_ocr(self, fake_pdf):
        """Good quality extraction should skip OCR for performance."""
        good_result = ExtractionResult(
            full_text="This is a good quality extraction with plenty of text content " * 5,
            pages=["This is a good quality extraction with plenty of text content " * 5],
            metadata={"title": "Test", "author": "Author"},
            page_count=1,
            extraction_quality=0.85,
            extractor_used="pymupdf",
        )

        with patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pymupdf",
            return_value=good_result,
        ), patch(
            "src.ingestion.extractors.ocr_extractor.extract_with_ocr",
        ) as mock_ocr:
            result = extract_pdf(str(fake_pdf))
            assert result.extractor_used == "pymupdf"
            assert result.extraction_quality >= 0.3
            assert result.ocr_attempted is False
            mock_ocr.assert_not_called()

    def test_ocr_fallback_with_mocked_extractor(self, fake_pdf):
        """OCR fallback should be called and its result returned."""
        empty_result = ExtractionResult(
            full_text="",
            pages=[""],
            metadata={},
            page_count=1,
            extraction_quality=0.0,
            extractor_used="pymupdf",
        )
        ocr_result = self._make_ocr_result()

        with patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pymupdf",
            return_value=empty_result,
        ), patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pdfplumber",
            return_value=empty_result,
        ), patch(
            "src.ingestion.extractors.ocr_extractor.extract_with_ocr",
            return_value=ocr_result,
        ) as mock_ocr:
            result = extract_pdf(str(fake_pdf))
            assert result.extractor_used == "ocr"
            assert result.ocr_attempted is True
            assert result.ocr_success is True
            assert result.full_text.startswith("OCR extracted text")
            mock_ocr.assert_called_once()

    def test_ocr_errors_dont_break_pipeline(self, fake_pdf):
        """If OCR fails, pipeline should return best available result or raise PDFEmptyError."""
        empty_result = ExtractionResult(
            full_text="",
            pages=[""],
            metadata={},
            page_count=1,
            extraction_quality=0.0,
            extractor_used="pymupdf",
            errors=["pymupdf returned empty text"],
        )

        with patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pymupdf",
            return_value=empty_result,
        ), patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pdfplumber",
            return_value=empty_result,
        ), patch(
            "src.ingestion.extractors.ocr_extractor.extract_with_ocr",
            side_effect=PDFExtractionError("Tesseract not installed"),
        ):
            with pytest.raises(PDFEmptyError):
                extract_pdf(str(fake_pdf))

    def test_ocr_error_returns_best_result_when_text_exists(self, fake_pdf):
        """When OCR fails but we have some low-quality text, return it."""
        low_result = ExtractionResult(
            full_text="Some minimal text",
            pages=["Some minimal text"],
            metadata={},
            page_count=1,
            extraction_quality=0.15,
            extractor_used="pymupdf",
        )

        with patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pymupdf",
            return_value=low_result,
        ), patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pdfplumber",
            return_value=low_result,
        ), patch(
            "src.ingestion.extractors.ocr_extractor.extract_with_ocr",
            side_effect=PDFExtractionError("OCR engine not available"),
        ):
            result = extract_pdf(str(fake_pdf))
            assert result.ocr_attempted is True
            assert result.ocr_success is False
            assert result.full_text == "Some minimal text"

    def test_ocr_languages_forwarded(self, fake_pdf):
        """ocr_languages parameter should be forwarded to extract_with_ocr."""
        empty_result = self._make_low_quality_result()
        ocr_result = self._make_ocr_result()

        with patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pymupdf",
            return_value=empty_result,
        ), patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pdfplumber",
            return_value=empty_result,
        ), patch(
            "src.ingestion.extractors.ocr_extractor.extract_with_ocr",
            return_value=ocr_result,
        ) as mock_ocr:
            result = extract_pdf(str(fake_pdf), ocr_languages=["eng", "fra"])
            assert result.extractor_used == "ocr"
            mock_ocr.assert_called_once()
            # Verify languages were forwarded
            call_kwargs = mock_ocr.call_args
            assert call_kwargs.kwargs.get("languages") == ["eng", "fra"]

    def test_default_ocr_languages(self, fake_pdf):
        """Default OCR languages should be ['eng', 'spa']."""
        empty_result = self._make_low_quality_result()
        ocr_result = self._make_ocr_result()

        with patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pymupdf",
            return_value=empty_result,
        ), patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pdfplumber",
            return_value=empty_result,
        ), patch(
            "src.ingestion.extractors.ocr_extractor.extract_with_ocr",
            return_value=ocr_result,
        ) as mock_ocr:
            extract_pdf(str(fake_pdf))
            call_kwargs = mock_ocr.call_args
            assert call_kwargs.kwargs.get("languages") == ["eng", "spa"]

    def test_ocr_attempted_when_pymupdf_fails_entirely(self, fake_pdf):
        """OCR should be attempted when pymupdf fails with an exception."""
        ocr_result = self._make_ocr_result()

        with patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pymupdf",
            side_effect=PDFCorruptedError("Corrupted"),
        ), patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pdfplumber",
            side_effect=PDFExtractionError("pdfplumber failed"),
        ), patch(
            "src.ingestion.extractors.ocr_extractor.extract_with_ocr",
            return_value=ocr_result,
        ):
            result = extract_pdf(str(fake_pdf))
            assert result.extractor_used == "ocr"
            assert result.ocr_attempted is True
            assert result.ocr_success is True

    def test_ocr_result_merges_prior_errors(self, fake_pdf):
        """OCR result should include errors from prior extraction attempts."""
        empty_result = ExtractionResult(
            full_text="",
            pages=[""],
            metadata={},
            page_count=1,
            extraction_quality=0.0,
            extractor_used="pymupdf",
            errors=["pymupdf returned empty text; attempting fallback."],
        )
        ocr_result = ExtractionResult(
            full_text="OCR text with enough content for quality scoring " * 5,
            pages=["OCR text with enough content for quality scoring " * 5],
            metadata={},
            page_count=1,
            extraction_quality=0.6,
            extractor_used="ocr",
            errors=["Page 0: Language data fallback"],
        )

        with patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pymupdf",
            return_value=empty_result,
        ), patch(
            "src.ingestion.extractors.pdf_extractor._extract_with_pdfplumber",
            return_value=empty_result,
        ), patch(
            "src.ingestion.extractors.ocr_extractor.extract_with_ocr",
            return_value=ocr_result,
        ):
            result = extract_pdf(str(fake_pdf))
            assert result.extractor_used == "ocr"
            # Should contain errors from both pymupdf and OCR
            assert any("pymupdf" in e for e in result.errors)
            assert any("Language data" in e for e in result.errors)
