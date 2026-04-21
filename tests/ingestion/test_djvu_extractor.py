"""Unit tests for DJVU text extraction.

Tests cover:
- Quality heuristics (_compute_djvu_quality)
- Error handling (missing files, corrupted, empty, no text layer)
- Extraction flow with mocked djvulibre
- ExtractionResult data model
- Low quality (0.1) for documents without text layer
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.ingestion.extractors.djvu_extractor import (
    DJVUCorruptedError,
    DJVUEmptyError,
    DJVUExtractionError,
    DJVUFileNotFoundError,
    ExtractionResult,
    _compute_djvu_quality,
    extract_djvu,
)


# ===========================================================================
# Quality heuristics tests
# ===========================================================================


class TestComputeDJVUQuality:
    """Tests for _compute_djvu_quality."""

    def test_perfect_quality(self):
        """High-quality extraction with metadata should score near 1.0."""
        pages = [
            "This is a well-formed paragraph with enough content to pass "
            "the minimum threshold for quality scoring. " * 5
            for _ in range(10)
        ]
        metadata = {"title": "Test DJVU", "author": "Test Author"}
        quality = _compute_djvu_quality(pages, 10, metadata)
        assert quality >= 0.8
        assert quality <= 1.0

    def test_empty_pages_quality(self):
        """Empty pages should score 0.0."""
        quality = _compute_djvu_quality([], 0, {})
        assert quality == 0.0

    def test_all_empty_pages_list(self):
        """List of empty strings should score very low."""
        pages = ["", "", "", ""]
        quality = _compute_djvu_quality(pages, 4, {})
        assert quality < 0.3

    def test_partial_content(self):
        """Some pages with content, some empty."""
        pages = [
            "Enough text to pass the minimum threshold for content quality. " * 3,
            "",
            "",
        ]
        metadata = {}
        quality = _compute_djvu_quality(pages, 3, metadata)
        assert 0.0 < quality < 0.7

    def test_metadata_bonus(self):
        """Having metadata should increase quality."""
        pages = ["Some content here that is long enough. " * 5 for _ in range(3)]
        quality_no_meta = _compute_djvu_quality(pages, 3, {})
        quality_with_meta = _compute_djvu_quality(
            pages, 3, {"title": "Test", "author": "Author"}
        )
        assert quality_with_meta > quality_no_meta

    def test_quality_bounded_0_to_1(self):
        """Quality should always be between 0.0 and 1.0."""
        pages = ["\x00\x01\x02\x03\x04\x05" * 100 for _ in range(50)]
        quality = _compute_djvu_quality(pages, 50, {})
        assert 0.0 <= quality <= 1.0

    def test_single_page(self):
        """Single page extraction should work."""
        pages = ["A" * 500]
        quality = _compute_djvu_quality(pages, 1, {"title": "Doc"})
        assert quality > 0.3


# ===========================================================================
# Error handling tests
# ===========================================================================


class TestErrorHandling:
    """Tests for error conditions."""

    def test_file_not_found(self):
        """Nonexistent file should raise DJVUFileNotFoundError."""
        with pytest.raises(DJVUFileNotFoundError, match="File not found"):
            extract_djvu("/nonexistent/path/document.djvu")

    def test_not_a_file(self, tmp_path):
        """Directory path should raise DJVUFileNotFoundError."""
        with pytest.raises(DJVUFileNotFoundError, match="Not a file"):
            extract_djvu(str(tmp_path))

    def test_wrong_extension_warning(self, tmp_path):
        """Non-.djvu extension should log a warning but proceed."""
        fake_file = tmp_path / "document.txt"
        fake_file.write_text("not a djvu")

        with patch(
            "src.ingestion.extractors.djvu_extractor._extract_with_djvulibre",
            side_effect=DJVUCorruptedError("bad format"),
        ):
            with pytest.raises(DJVUCorruptedError):
                extract_djvu(str(fake_file))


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
            extractor_used="djvulibre",
        )
        assert result.full_text == "Hello"
        assert result.page_count == 1
        assert result.extractor_used == "djvulibre"
        assert result.errors == []  # default

    def test_with_errors(self):
        result = ExtractionResult(
            full_text="",
            pages=[""],
            metadata={},
            page_count=1,
            extraction_quality=0.0,
            extractor_used="djvulibre",
            errors=["Page 0 failed"],
        )
        assert len(result.errors) == 1


# ===========================================================================
# Mocked extraction tests
# ===========================================================================


class TestExtractDJVUWithMocks:
    """Tests for extract_djvu using mocks for djvulibre."""

    @pytest.fixture
    def fake_djvu(self, tmp_path):
        """Create a minimal fake DJVU file for testing."""
        djvu = tmp_path / "test.djvu"
        djvu.write_bytes(b"AT&TFORM\x00\x00\x00\x00DJVU")  # DJVU magic header
        return djvu

    def _make_good_result(self):
        """Create a good-quality ExtractionResult."""
        return ExtractionResult(
            full_text="This is a well-extracted DJVU page with enough content to pass quality. " * 5,
            pages=["This is a well-extracted DJVU page with enough content to pass quality. " * 5],
            metadata={"title": "Test DJVU", "author": "Author"},
            page_count=1,
            extraction_quality=0.85,
            extractor_used="djvulibre",
        )

    def _make_no_text_layer_result(self):
        """Create result for DJVU without text layer (scanned images)."""
        return ExtractionResult(
            full_text="",
            pages=[""],
            metadata={},
            page_count=1,
            extraction_quality=0.1,
            extractor_used="djvulibre",
            errors=["No text layer found in DJVU document"],
        )

    def test_successful_extraction(self, fake_djvu):
        """Successful extraction should return ExtractionResult with good quality."""
        good_result = self._make_good_result()

        with patch(
            "src.ingestion.extractors.djvu_extractor._extract_with_djvulibre",
            return_value=good_result,
        ):
            result = extract_djvu(str(fake_djvu))
            assert result.extractor_used == "djvulibre"
            assert result.extraction_quality >= 0.3
            assert result.full_text != ""

    def test_pathlib_path(self, fake_djvu):
        """Should accept pathlib.Path objects."""
        good_result = self._make_good_result()

        with patch(
            "src.ingestion.extractors.djvu_extractor._extract_with_djvulibre",
            return_value=good_result,
        ):
            result = extract_djvu(Path(fake_djvu))
            assert isinstance(result, ExtractionResult)

    def test_corrupted_file_raises(self, fake_djvu):
        """Corrupted DJVU should raise DJVUCorruptedError."""
        with patch(
            "src.ingestion.extractors.djvu_extractor._extract_with_djvulibre",
            side_effect=DJVUCorruptedError("Cannot open DJVU"),
        ):
            with pytest.raises(DJVUCorruptedError, match="Cannot open DJVU"):
                extract_djvu(str(fake_djvu))

    def test_empty_djvu_raises(self, fake_djvu):
        """DJVU with zero pages should raise DJVUEmptyError."""
        empty_result = ExtractionResult(
            full_text="",
            pages=[],
            metadata={},
            page_count=0,
            extraction_quality=0.0,
            extractor_used="djvulibre",
        )

        with patch(
            "src.ingestion.extractors.djvu_extractor._extract_with_djvulibre",
            return_value=empty_result,
        ):
            with pytest.raises(DJVUEmptyError, match="zero pages"):
                extract_djvu(str(fake_djvu))

    def test_no_text_layer_returns_low_quality(self, fake_djvu):
        """DJVU without text layer should return quality 0.1, not raise."""
        no_text_result = self._make_no_text_layer_result()

        with patch(
            "src.ingestion.extractors.djvu_extractor._extract_with_djvulibre",
            return_value=no_text_result,
        ):
            result = extract_djvu(str(fake_djvu))
            assert result.extraction_quality == 0.1
            assert result.full_text == ""
            assert any("No text layer" in e for e in result.errors)

    def test_djvulibre_not_installed(self, fake_djvu):
        """When djvulibre is not installed, should raise DJVUExtractionError."""
        with patch(
            "src.ingestion.extractors.djvu_extractor._extract_with_djvulibre",
            side_effect=DJVUExtractionError(
                "djvulibre is not installed. Install with: pip install djvulibre-python"
            ),
        ):
            with pytest.raises(DJVUExtractionError, match="djvulibre is not installed"):
                extract_djvu(str(fake_djvu))

    def test_page_error_continues(self, fake_djvu):
        """Per-page errors should be recorded but extraction should continue."""
        partial_result = ExtractionResult(
            full_text="\nGood page content with enough text for quality checks " * 3,
            pages=["", "Good page content with enough text for quality checks " * 3],
            metadata={},
            page_count=2,
            extraction_quality=0.4,
            extractor_used="djvulibre",
            errors=["Page 0: no text layer"],
        )

        with patch(
            "src.ingestion.extractors.djvu_extractor._extract_with_djvulibre",
            return_value=partial_result,
        ):
            result = extract_djvu(str(fake_djvu))
            assert result.page_count == 2
            assert len(result.errors) == 1
            assert "Page 0" in result.errors[0]


# ===========================================================================
# djvulibre mock tests (deeper integration)
# ===========================================================================


class TestExtractWithDjvulibreMocked:
    """Tests that directly mock the djvu module to test _extract_with_djvulibre."""

    @pytest.fixture
    def fake_djvu(self, tmp_path):
        """Create a minimal fake DJVU file."""
        djvu = tmp_path / "test.djvu"
        djvu.write_bytes(b"AT&TFORM\x00\x00\x00\x08DJVUINFO")
        return djvu

    def test_successful_text_extraction(self, fake_djvu):
        """Test extraction with text layer present."""
        # Mock the djvu module
        mock_djvu = MagicMock()
        mock_context = MagicMock()
        mock_document = MagicMock()
        mock_page = MagicMock()

        # Setup the mock chain
        mock_djvu.Context.return_value = mock_context
        mock_djvu.Document.return_value = mock_document
        mock_document.pages = 3
        mock_document.get_page.return_value = mock_page
        mock_page.text.return_value = "Page text content with enough to be meaningful"

        # Mock annotations (metadata)
        mock_annotations = MagicMock()
        mock_annotations.get_ant.return_value = {
            "title": "Test Title",
            "author": "Test Author",
        }
        mock_document.get_annotations = MagicMock(return_value=mock_annotations)

        with patch.dict("sys.modules", {"djvu": mock_djvu}):
            # Import and call the internal function
            from src.ingestion.extractors import djvu_extractor

            # Force reimport to pick up the mock
            result = djvu_extractor._extract_with_djvulibre(fake_djvu)

            assert result.page_count == 3
            assert result.extractor_used == "djvulibre"
            assert len(result.pages) == 3
            assert result.extraction_quality > 0.0

    def test_no_text_layer_returns_empty_pages(self, fake_djvu):
        """When DJVU has no text layer, pages should be empty but quality should be 0.1."""
        mock_djvu = MagicMock()
        mock_context = MagicMock()
        mock_document = MagicMock()
        mock_page = MagicMock()

        mock_djvu.Context.return_value = mock_context
        mock_djvu.Document.return_value = mock_document
        mock_document.pages = 2
        mock_document.get_page.return_value = mock_page

        # Simulate no text layer - text returns empty
        mock_page.text.return_value = ""

        # No annotations
        mock_document.get_annotations = MagicMock(return_value=None)

        with patch.dict("sys.modules", {"djvu": mock_djvu}):
            from src.ingestion.extractors import djvu_extractor

            result = djvu_extractor._extract_with_djvulibre(fake_djvu)

            assert result.page_count == 2
            assert result.full_text.strip() == ""
            assert result.extraction_quality <= 0.15
            assert any("No text layer" in e for e in result.errors)


# ===========================================================================
# Custom exception hierarchy tests
# ===========================================================================


class TestExceptionHierarchy:
    """Tests for DJVU exception classes."""

    def test_base_exception(self):
        exc = DJVUExtractionError("test")
        assert isinstance(exc, Exception)
        assert str(exc) == "test"

    def test_corrupted_is_subclass(self):
        exc = DJVUCorruptedError("corrupted")
        assert isinstance(exc, DJVUExtractionError)

    def test_empty_is_subclass(self):
        exc = DJVUEmptyError("empty")
        assert isinstance(exc, DJVUExtractionError)

    def test_not_found_is_subclass(self):
        exc = DJVUFileNotFoundError("not found")
        assert isinstance(exc, DJVUExtractionError)
