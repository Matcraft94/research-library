"""Unit tests for OCR-based PDF text extraction.

Tests cover:
- Initialization and configuration (language codes, defaults)
- OCR extraction with mocked pymupdf/Tesseract
- Tesseract not installed handling
- Language configuration and fallback
- Error handling (corrupted, protected, empty)
- Integration with ExtractionResult format
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from src.ingestion.extractors.pdf_extractor import (
    ExtractionResult,
    PDFCorruptedError,
    PDFEmptyError,
    PDFExtractionError,
    PDFFileNotFoundError,
    PDFProtectedError,
)
from src.ingestion.extractors.ocr_extractor import (
    DEFAULT_OCR_LANGUAGES,
    _build_language_string,
    _check_tesseract,
    _reset_tesseract_check,
    extract_with_ocr,
)


# ===========================================================================
# Language configuration tests
# ===========================================================================

class TestBuildLanguageString:
    """Tests for _build_language_string helper."""

    def test_default_codes(self):
        """Standard Tesseract codes should pass through."""
        result = _build_language_string(["eng", "spa"])
        assert result == "eng+spa"

    def test_full_language_names(self):
        """Full language names should be mapped to codes."""
        result = _build_language_string(["english", "spanish"])
        assert result == "eng+spa"

    def test_single_language(self):
        """Single language should not have separator."""
        result = _build_language_string(["eng"])
        assert result == "eng"

    def test_empty_list_returns_eng(self):
        """Empty language list should default to English."""
        result = _build_language_string([])
        assert result == "eng"

    def test_mixed_codes_and_names(self):
        """Mix of codes and full names should work."""
        result = _build_language_string(["eng", "french"])
        assert result == "eng+fra"

    def test_whitespace_handling(self):
        """Leading/trailing whitespace should be stripped."""
        result = _build_language_string([" eng ", " spa "])
        assert result == "eng+spa"

    def test_chinese_mapping(self):
        """Chinese should map to chi_sim."""
        result = _build_language_string(["chinese"])
        assert result == "chi_sim"


class TestDefaultConfig:
    """Tests for default configuration values."""

    def test_default_languages(self):
        """Default languages should be English and Spanish."""
        assert DEFAULT_OCR_LANGUAGES == ["eng", "spa"]

    def test_default_languages_is_list(self):
        """Default languages should be a list."""
        assert isinstance(DEFAULT_OCR_LANGUAGES, list)


# ===========================================================================
# Tesseract availability tests
# ===========================================================================

class TestTesseractCheck:
    """Tests for Tesseract availability checking."""

    def setup_method(self):
        """Reset cached tesseract check before each test."""
        _reset_tesseract_check()

    def test_tesseract_not_found(self):
        """Should return False when tesseract is not on PATH."""
        with patch("shutil.which", return_value=None):
            assert _check_tesseract() is False

    def test_tesseract_found(self):
        """Should return True when tesseract is on PATH."""
        with patch("shutil.which", return_value="/usr/bin/tesseract"):
            assert _check_tesseract() is True

    def test_tesseract_check_cached(self):
        """Second call should use cached result."""
        with patch("shutil.which", return_value=None) as mock_which:
            _check_tesseract()
            _check_tesseract()
            # shutil.which should only be called once due to caching
            assert mock_which.call_count == 1


# ===========================================================================
# Error handling tests
# ===========================================================================

class TestOCRErrorHandling:
    """Tests for error conditions in OCR extraction."""

    def setup_method(self):
        """Reset cached tesseract check before each test."""
        _reset_tesseract_check()

    def test_file_not_found(self):
        """Should raise PDFFileNotFoundError for missing files."""
        with pytest.raises(PDFFileNotFoundError, match="File not found"):
            extract_with_ocr("/nonexistent/scanned.pdf")

    def test_not_a_file(self, tmp_path):
        """Directory path should raise PDFFileNotFoundError."""
        with pytest.raises(PDFFileNotFoundError, match="Not a file"):
            extract_with_ocr(str(tmp_path))

    def test_tesseract_not_installed(self, tmp_path):
        """Should raise PDFExtractionError with install instructions."""
        fake_pdf = tmp_path / "scanned.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4 fake")

        with patch("shutil.which", return_value=None):
            with pytest.raises(PDFExtractionError, match="Tesseract OCR engine is not installed"):
                extract_with_ocr(str(fake_pdf))

    def test_tesseract_install_instructions(self, tmp_path):
        """Error message should include install instructions for major platforms."""
        fake_pdf = tmp_path / "scanned.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4 fake")

        with patch("shutil.which", return_value=None):
            with pytest.raises(PDFExtractionError) as exc_info:
                extract_with_ocr(str(fake_pdf))

            error_msg = str(exc_info.value)
            assert "apt-get" in error_msg  # Ubuntu/Debian
            assert "brew" in error_msg  # macOS
            assert "tesseract" in error_msg.lower()


# ===========================================================================
# Mocked OCR extraction tests
# ===========================================================================

class TestOCRExtraction:
    """Tests for OCR extraction using mocked pymupdf."""

    def setup_method(self):
        """Reset cached tesseract check before each test."""
        _reset_tesseract_check()

    def _make_fake_pdf(self, tmp_path: Path) -> Path:
        """Create a minimal fake PDF file for testing."""
        fake_pdf = tmp_path / "scanned.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4 fake content for testing")
        return fake_pdf

    def test_successful_ocr_extraction(self, tmp_path):
        """Should return ExtractionResult with OCRed text."""
        fake_pdf = self._make_fake_pdf(tmp_path)

        # Mock pymupdf document
        mock_page = MagicMock()
        mock_tp = MagicMock()
        mock_page.get_textpage_ocr.return_value = mock_tp
        mock_page.get_text.return_value = "OCRed text from scanned page"

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=1)
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)
        mock_doc.is_encrypted = False
        mock_doc.metadata = {"title": "Scanned Doc"}

        with patch("shutil.which", return_value="/usr/bin/tesseract"), \
             patch("pymupdf.open", return_value=mock_doc):
            result = extract_with_ocr(str(fake_pdf))

        assert isinstance(result, ExtractionResult)
        assert result.full_text == "OCRed text from scanned page"
        assert result.page_count == 1
        assert result.extractor_used == "ocr"
        assert result.metadata.get("title") == "Scanned Doc"
        assert 0.0 <= result.extraction_quality <= 1.0

    def test_multi_page_ocr(self, tmp_path):
        """Should handle multi-page scanned PDFs."""
        fake_pdf = self._make_fake_pdf(tmp_path)

        mock_pages = []
        for i in range(3):
            page = MagicMock()
            tp = MagicMock()
            page.get_textpage_ocr.return_value = tp
            page.get_text.return_value = f"Page {i} OCRed content with enough text to pass"
            mock_pages.append(page)

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=3)
        mock_doc.__getitem__ = lambda self, idx: mock_pages[idx]
        mock_doc.is_encrypted = False
        mock_doc.metadata = {}

        with patch("shutil.which", return_value="/usr/bin/tesseract"), \
             patch("pymupdf.open", return_value=mock_doc):
            result = extract_with_ocr(str(fake_pdf))

        assert result.page_count == 3
        assert len(result.pages) == 3
        assert "Page 0" in result.pages[0]
        assert "Page 1" in result.pages[1]
        assert "Page 2" in result.pages[2]

    def test_language_passed_to_pymupdf(self, tmp_path):
        """Should pass configured languages to pymupdf OCR."""
        fake_pdf = self._make_fake_pdf(tmp_path)

        mock_page = MagicMock()
        mock_tp = MagicMock()
        mock_page.get_textpage_ocr.return_value = mock_tp
        mock_page.get_text.return_value = "Texte en français"

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=1)
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)
        mock_doc.is_encrypted = False
        mock_doc.metadata = {}

        with patch("shutil.which", return_value="/usr/bin/tesseract"), \
             patch("pymupdf.open", return_value=mock_doc):
            extract_with_ocr(str(fake_pdf), languages=["eng", "fra"])

        # Verify language string was passed to get_textpage_ocr
        mock_page.get_textpage_ocr.assert_called_once()
        call_kwargs = mock_page.get_textpage_ocr.call_args
        assert call_kwargs.kwargs.get("language") == "eng+fra"

    def test_default_languages(self, tmp_path):
        """Should use default languages when none specified."""
        fake_pdf = self._make_fake_pdf(tmp_path)

        mock_page = MagicMock()
        mock_tp = MagicMock()
        mock_page.get_textpage_ocr.return_value = mock_tp
        mock_page.get_text.return_value = "Default lang text"

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=1)
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)
        mock_doc.is_encrypted = False
        mock_doc.metadata = {}

        with patch("shutil.which", return_value="/usr/bin/tesseract"), \
             patch("pymupdf.open", return_value=mock_doc):
            extract_with_ocr(str(fake_pdf))

        call_kwargs = mock_page.get_textpage_ocr.call_args
        assert call_kwargs.kwargs.get("language") == "eng+spa"

    def test_empty_ocr_result_raises_error(self, tmp_path):
        """Should raise PDFEmptyError when OCR produces no text."""
        fake_pdf = self._make_fake_pdf(tmp_path)

        mock_page = MagicMock()
        mock_tp = MagicMock()
        mock_page.get_textpage_ocr.return_value = mock_tp
        mock_page.get_text.return_value = "   "  # Only whitespace

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=1)
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)
        mock_doc.is_encrypted = False
        mock_doc.metadata = {}

        with patch("shutil.which", return_value="/usr/bin/tesseract"), \
             patch("pymupdf.open", return_value=mock_doc):
            with pytest.raises(PDFEmptyError, match="OCR produced no extractable text"):
                extract_with_ocr(str(fake_pdf))

    def test_zero_pages_raises_error(self, tmp_path):
        """Should raise PDFEmptyError for PDFs with zero pages."""
        fake_pdf = self._make_fake_pdf(tmp_path)

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=0)
        mock_doc.is_encrypted = False
        mock_doc.metadata = {}

        with patch("shutil.which", return_value="/usr/bin/tesseract"), \
             patch("pymupdf.open", return_value=mock_doc):
            with pytest.raises(PDFEmptyError, match="zero pages"):
                extract_with_ocr(str(fake_pdf))

    def test_protected_pdf_raises_error(self, tmp_path):
        """Should raise PDFProtectedError for encrypted PDFs."""
        fake_pdf = self._make_fake_pdf(tmp_path)

        mock_doc = MagicMock()
        mock_doc.is_encrypted = True
        mock_doc.authenticate.return_value = False

        with patch("shutil.which", return_value="/usr/bin/tesseract"), \
             patch("pymupdf.open", return_value=mock_doc):
            with pytest.raises(PDFProtectedError, match="password-protected"):
                extract_with_ocr(str(fake_pdf))

    def test_corrupted_pdf_raises_error(self, tmp_path):
        """Should raise PDFCorruptedError for unopenable files."""
        fake_pdf = self._make_fake_pdf(tmp_path)

        with patch("shutil.which", return_value="/usr/bin/tesseract"), \
             patch("pymupdf.open", side_effect=Exception("corrupt data")):
            with pytest.raises(PDFCorruptedError, match="Cannot open PDF"):
                extract_with_ocr(str(fake_pdf))

    def test_page_ocr_error_records_but_continues(self, tmp_path):
        """Should continue to other pages if one page's OCR fails."""
        fake_pdf = self._make_fake_pdf(tmp_path)

        # First page fails, second succeeds
        page0 = MagicMock()
        page0.get_textpage_ocr.side_effect = RuntimeError("OCR engine error")

        page1 = MagicMock()
        tp1 = MagicMock()
        page1.get_textpage_ocr.return_value = tp1
        page1.get_text.return_value = "Successfully OCRed text from page 1"

        pages = [page0, page1]

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=2)
        mock_doc.__getitem__ = lambda self, idx: pages[idx]
        mock_doc.is_encrypted = False
        mock_doc.metadata = {}

        with patch("shutil.which", return_value="/usr/bin/tesseract"), \
             patch("pymupdf.open", return_value=mock_doc):
            result = extract_with_ocr(str(fake_pdf))

        # Page 0 should be empty (failed), page 1 should have text
        assert result.page_count == 2
        assert result.pages[0] == ""
        assert result.pages[1] == "Successfully OCRed text from page 1"
        assert "Page 0: OCR failed" in result.errors[0]

    def test_language_fallback_on_missing_data(self, tmp_path):
        """Should fall back to English when requested language data is missing."""
        fake_pdf = self._make_fake_pdf(tmp_path)

        # First call fails with language-related error, second (English) succeeds
        mock_page = MagicMock()
        mock_tp_eng = MagicMock()

        call_count = 0

        def mock_get_textpage_ocr(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1 and kwargs.get("language") != "eng":
                raise RuntimeError("tessdata language data not found")
            return mock_tp_eng

        mock_page.get_textpage_ocr.side_effect = mock_get_textpage_ocr
        mock_page.get_text.return_value = "Fallback English text"

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=1)
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)
        mock_doc.is_encrypted = False
        mock_doc.metadata = {}

        with patch("shutil.which", return_value="/usr/bin/tesseract"), \
             patch("pymupdf.open", return_value=mock_doc):
            result = extract_with_ocr(str(fake_pdf), languages=["eng", "fra"])

        assert result.full_text == "Fallback English text"
        assert len(result.errors) >= 1
        assert "fell back to English" in result.errors[0]

    def test_pathlib_path(self, tmp_path):
        """Should accept pathlib.Path objects."""
        fake_pdf = self._make_fake_pdf(tmp_path)

        mock_page = MagicMock()
        mock_tp = MagicMock()
        mock_page.get_textpage_ocr.return_value = mock_tp
        mock_page.get_text.return_value = "Path test text"

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=1)
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)
        mock_doc.is_encrypted = False
        mock_doc.metadata = {}

        with patch("shutil.which", return_value="/usr/bin/tesseract"), \
             patch("pymupdf.open", return_value=mock_doc):
            result = extract_with_ocr(fake_pdf)

        assert isinstance(result, ExtractionResult)
        assert result.full_text == "Path test text"

    def test_dpi_parameter_passed(self, tmp_path):
        """Should pass DPI parameter to pymupdf."""
        fake_pdf = self._make_fake_pdf(tmp_path)

        mock_page = MagicMock()
        mock_tp = MagicMock()
        mock_page.get_textpage_ocr.return_value = mock_tp
        mock_page.get_text.return_value = "High DPI text"

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=1)
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)
        mock_doc.is_encrypted = False
        mock_doc.metadata = {}

        with patch("shutil.which", return_value="/usr/bin/tesseract"), \
             patch("pymupdf.open", return_value=mock_doc):
            extract_with_ocr(str(fake_pdf), dpi=600)

        call_kwargs = mock_page.get_textpage_ocr.call_args
        assert call_kwargs.kwargs.get("dpi") == 600

    def test_doc_closed_after_extraction(self, tmp_path):
        """Should close the document even if extraction succeeds."""
        fake_pdf = self._make_fake_pdf(tmp_path)

        mock_page = MagicMock()
        mock_tp = MagicMock()
        mock_page.get_textpage_ocr.return_value = mock_tp
        mock_page.get_text.return_value = "Text"

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=1)
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)
        mock_doc.is_encrypted = False
        mock_doc.metadata = {}

        with patch("shutil.which", return_value="/usr/bin/tesseract"), \
             patch("pymupdf.open", return_value=mock_doc):
            extract_with_ocr(str(fake_pdf))

        mock_doc.close.assert_called_once()

    def test_doc_closed_on_error(self, tmp_path):
        """Should close the document even if extraction fails."""
        fake_pdf = self._make_fake_pdf(tmp_path)

        mock_page = MagicMock()
        mock_page.get_textpage_ocr.side_effect = RuntimeError("unexpected")

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=1)
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)
        mock_doc.is_encrypted = False
        mock_doc.metadata = {}

        with patch("shutil.which", return_value="/usr/bin/tesseract"), \
             patch("pymupdf.open", return_value=mock_doc):
            with pytest.raises(PDFEmptyError):
                extract_with_ocr(str(fake_pdf))

        mock_doc.close.assert_called_once()


# ===========================================================================
# ExtractionResult compatibility tests
# ===========================================================================

class TestExtractionResultCompat:
    """Tests ensuring OCR extractor returns ExtractionResult compatible with pipeline."""

    def setup_method(self):
        _reset_tesseract_check()

    def test_result_has_all_required_fields(self, tmp_path):
        """ExtractionResult should have all required fields."""
        fake_pdf = tmp_path / "test.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4 fake")

        mock_page = MagicMock()
        mock_tp = MagicMock()
        mock_page.get_textpage_ocr.return_value = mock_tp
        mock_page.get_text.return_value = "Complete result test"

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=1)
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)
        mock_doc.is_encrypted = False
        mock_doc.metadata = {"title": "Test Title", "author": "Test Author"}

        with patch("shutil.which", return_value="/usr/bin/tesseract"), \
             patch("pymupdf.open", return_value=mock_doc):
            result = extract_with_ocr(str(fake_pdf))

        # Verify all ExtractionResult fields are present and correct types
        assert isinstance(result.full_text, str)
        assert isinstance(result.pages, list)
        assert isinstance(result.metadata, dict)
        assert isinstance(result.page_count, int)
        assert isinstance(result.extraction_quality, float)
        assert isinstance(result.extractor_used, str)
        assert isinstance(result.errors, list)
        assert result.extractor_used == "ocr"
