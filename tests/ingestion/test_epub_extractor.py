"""Unit tests for EPUB text extraction.

Tests cover:
- Quality heuristics (_compute_extraction_quality)
- Metadata cleaning (_clean_metadata)
- Error handling (missing files, corrupted, empty)
- EPUB extraction with mocked ebooklib
- ExtractionResult data model
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.ingestion.extractors.epub_extractor import (
    EPUBCorruptedError,
    EPUBEmptyError,
    EPUBExtractionError,
    EPUBFileNotFoundError,
    ExtractionResult,
    _clean_metadata,
    _compute_extraction_quality,
    extract_epub,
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
        metadata = {"title": "Test Book", "author": "Test Author"}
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
        quality = _compute_extraction_quality(pages, 1, {"title": "Book"})
        assert quality > 0.3


# ===========================================================================
# Metadata cleaning tests
# ===========================================================================

class TestCleanMetadata:
    """Tests for _clean_metadata."""

    def test_normal_metadata(self):
        raw = {"title": "  My Book  ", "creator": "Author Name"}
        cleaned = _clean_metadata(raw)
        assert cleaned == {"title": "My Book", "author": "Author Name"}

    def test_none_values_skipped(self):
        raw = {"title": "Title", "author": None, "language": None}
        cleaned = _clean_metadata(raw)
        assert "author" not in cleaned
        assert "language" not in cleaned
        assert cleaned["title"] == "Title"

    def test_empty_string_skipped(self):
        raw = {"title": "   ", "creator": "Real Author"}
        cleaned = _clean_metadata(raw)
        assert "title" not in cleaned
        assert cleaned["author"] == "Real Author"

    def test_empty_dict(self):
        assert _clean_metadata({}) == {}

    def test_key_mapping(self):
        """Keys should be mapped to snake_case."""
        raw = {
            "creator": "John Doe",
            "contributor": "Jane Doe",
            "date": "2024-01-01",
            "identifier": "urn:isbn:123",
        }
        cleaned = _clean_metadata(raw)
        assert cleaned.get("author") == "John Doe"
        assert cleaned.get("contributor") == "Jane Doe"
        assert cleaned.get("date") == "2024-01-01"
        assert cleaned.get("identifier") == "urn:isbn:123"

    def test_numeric_values_preserved(self):
        raw = {"language": "en"}
        cleaned = _clean_metadata(raw)
        assert cleaned["language"] == "en"

    def test_subjects_list_handled(self):
        """Subjects may come as a list or string."""
        raw = {"subject": "Fiction, Science"}
        cleaned = _clean_metadata(raw)
        assert cleaned["subject"] == "Fiction, Science"


# ===========================================================================
# Error handling tests
# ===========================================================================

class TestErrorHandling:
    """Tests for error conditions."""

    def test_file_not_found(self):
        with pytest.raises(EPUBFileNotFoundError, match="File not found"):
            extract_epub("/nonexistent/path/book.epub")

    def test_not_a_file(self, tmp_path):
        """Directory path should raise EPUBFileNotFoundError."""
        with pytest.raises(EPUBFileNotFoundError, match="Not a file"):
            extract_epub(str(tmp_path))

    def test_corrupted_epub(self, tmp_path):
        """Non-EPUB content in a .epub file should raise EPUBCorruptedError."""
        bad_epub = tmp_path / "bad.epub"
        bad_epub.write_text("This is not an EPUB file at all")

        with patch(
            "src.ingestion.extractors.epub_extractor.ebooklib"
        ) as mock_ebooklib:
            mock_ebooklib.epub.read_epub.side_effect = Exception("Not a valid EPUB")
            with pytest.raises(EPUBCorruptedError):
                extract_epub(str(bad_epub))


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
            extractor_used="ebooklib",
        )
        assert result.full_text == "Hello"
        assert result.page_count == 1
        assert result.extractor_used == "ebooklib"
        assert result.errors == []  # default

    def test_with_errors(self):
        result = ExtractionResult(
            full_text="",
            pages=[""],
            metadata={},
            page_count=1,
            extraction_quality=0.0,
            extractor_used="ebooklib",
            errors=["Chapter 0 failed"],
        )
        assert len(result.errors) == 1


# ===========================================================================
# Mocked extraction tests
# ===========================================================================

class TestExtractEPUBWithMocks:
    """Tests for extract_epub using mocked ebooklib."""

    def _make_mock_book(
        self,
        title: str = "Test Book",
        author: str = "Test Author",
        language: str = "en",
        chapters: list[str] | None = None,
    ) -> MagicMock:
        """Create a mock epub book object.

        Args:
            title: Book title metadata.
            author: Book author metadata.
            language: Book language metadata.
            chapters: List of HTML content strings for each chapter.
        """
        mock_book = MagicMock()

        # Set up metadata — ebooklib uses get_metadata("DC", field_name)
        def get_metadata(namespace: str, meta_name: str) -> list[tuple]:
            mapping = {
                "title": [(title, {})],
                "creator": [(author, {})],
                "language": [(language, {})],
            }
            return mapping.get(meta_name, [])

        mock_book.get_metadata = get_metadata

        # Set up chapters (spine items)
        if chapters is None:
            chapters = [
                "<html><body><p>Chapter 1 content with enough text for quality.</p></body></html>",
                "<html><body><p>Chapter 2 content with enough text for quality.</p></body></html>",
            ]

        mock_items = []
        for i, content in enumerate(chapters):
            mock_item = MagicMock()
            mock_item.get_type.return_value = 9  # ITEM_DOCUMENT
            mock_item.get_content.return_value = content.encode("utf-8")
            mock_item.get_name.return_value = f"chapter_{i}.xhtml"
            mock_items.append(mock_item)

        # Add a non-document item (e.g. image) that should be skipped
        mock_image = MagicMock()
        mock_image.get_type.return_value = 1  # ITEM_IMAGE
        mock_image.get_content.return_value = b"image data"
        mock_image.get_name.return_value = "cover.png"

        mock_book.get_items.return_value = mock_items + [mock_image]

        # Spine returns pairs of (item, linear)
        mock_book.spine = [(item, "yes") for item in mock_items]

        return mock_book

    def test_successful_extraction(self, tmp_path):
        """Basic successful extraction should return ExtractionResult."""
        fake_epub = tmp_path / "test.epub"
        fake_epub.write_bytes(b"PK fake epub")

        mock_book = self._make_mock_book()

        with patch(
            "src.ingestion.extractors.epub_extractor.ebooklib"
        ) as mock_ebooklib:
            mock_ebooklib.epub.read_epub.return_value = mock_book
            mock_ebooklib.ITEM_DOCUMENT = 9
            mock_ebooklib.ITEM_IMAGE = 1

            result = extract_epub(str(fake_epub))

        assert isinstance(result, ExtractionResult)
        assert result.extractor_used == "ebooklib"
        assert result.page_count > 0
        assert result.full_text.strip() != ""
        assert 0.0 <= result.extraction_quality <= 1.0
        assert isinstance(result.metadata, dict)

    def test_metadata_extraction(self, tmp_path):
        """Should extract title, author, language from EPUB metadata."""
        fake_epub = tmp_path / "test.epub"
        fake_epub.write_bytes(b"PK fake epub")

        mock_book = self._make_mock_book(
            title="The Great Gatsby",
            author="F. Scott Fitzgerald",
            language="en",
        )

        with patch(
            "src.ingestion.extractors.epub_extractor.ebooklib"
        ) as mock_ebooklib:
            mock_ebooklib.epub.read_epub.return_value = mock_book
            mock_ebooklib.ITEM_DOCUMENT = 9
            mock_ebooklib.ITEM_IMAGE = 1

            result = extract_epub(str(fake_epub))

        assert result.metadata.get("title") == "The Great Gatsby"
        assert result.metadata.get("author") == "F. Scott Fitzgerald"
        assert result.metadata.get("language") == "en"

    def test_empty_epub_raises(self, tmp_path):
        """EPUB with no chapters should raise EPUBEmptyError."""
        fake_epub = tmp_path / "empty.epub"
        fake_epub.write_bytes(b"PK fake epub")

        mock_book = self._make_mock_book(chapters=[])

        with patch(
            "src.ingestion.extractors.epub_extractor.ebooklib"
        ) as mock_ebooklib:
            mock_ebooklib.epub.read_epub.return_value = mock_book
            mock_ebooklib.ITEM_DOCUMENT = 9
            mock_ebooklib.ITEM_IMAGE = 1

            with pytest.raises(EPUBEmptyError):
                extract_epub(str(fake_epub))

    def test_text_extraction_from_html(self, tmp_path):
        """Should properly extract text from HTML content."""
        fake_epub = tmp_path / "test.epub"
        fake_epub.write_bytes(b"PK fake epub")

        chapters = [
            "<html><body><h1>Title</h1><p>Paragraph with important content.</p></body></html>",
        ]

        mock_book = self._make_mock_book(chapters=chapters)

        with patch(
            "src.ingestion.extractors.epub_extractor.ebooklib"
        ) as mock_ebooklib:
            mock_ebooklib.epub.read_epub.return_value = mock_book
            mock_ebooklib.ITEM_DOCUMENT = 9
            mock_ebooklib.ITEM_IMAGE = 1

            result = extract_epub(str(fake_epub))

        assert "Title" in result.full_text
        assert "Paragraph with important content." in result.full_text

    def test_multiple_chapters(self, tmp_path):
        """Should extract text from multiple chapters in order."""
        fake_epub = tmp_path / "test.epub"
        fake_epub.write_bytes(b"PK fake epub")

        chapters = [
            "<html><body><p>First chapter content here.</p></body></html>",
            "<html><body><p>Second chapter content here.</p></body></html>",
            "<html><body><p>Third chapter content here.</p></body></html>",
        ]

        mock_book = self._make_mock_book(chapters=chapters)

        with patch(
            "src.ingestion.extractors.epub_extractor.ebooklib"
        ) as mock_ebooklib:
            mock_ebooklib.epub.read_epub.return_value = mock_book
            mock_ebooklib.ITEM_DOCUMENT = 9
            mock_ebooklib.ITEM_IMAGE = 1

            result = extract_epub(str(fake_epub))

        assert result.page_count == 3
        assert "First chapter" in result.full_text
        assert "Second chapter" in result.full_text
        assert "Third chapter" in result.full_text
        assert len(result.pages) == 3

    def test_pathlib_path(self, tmp_path):
        """Should accept pathlib.Path objects."""
        fake_epub = tmp_path / "test.epub"
        fake_epub.write_bytes(b"PK fake epub")

        mock_book = self._make_mock_book()

        with patch(
            "src.ingestion.extractors.epub_extractor.ebooklib"
        ) as mock_ebooklib:
            mock_ebooklib.epub.read_epub.return_value = mock_book
            mock_ebooklib.ITEM_DOCUMENT = 9
            mock_ebooklib.ITEM_IMAGE = 1

            result = extract_epub(Path(str(fake_epub)))
            assert isinstance(result, ExtractionResult)

    def test_chapter_error_continues(self, tmp_path):
        """Should continue extraction when individual chapters fail."""
        fake_epub = tmp_path = tmp_path / "test.epub"
        fake_epub.write_bytes(b"PK fake epub")

        # We need a fresh tmp_path fixture, let's use the one from param
        fake_epub = Path(str(fake_epub))

        mock_book = MagicMock()

        # Set up metadata
        mock_book.get_metadata = lambda name, _: {
            "title": [("Test", {})],
            "creator": [("Author", {})],
            "language": [("en", {})],
        }.get(name, [])

        # First item: works fine
        good_item = MagicMock()
        good_item.get_type.return_value = 9
        good_item.get_content.return_value = b"<html><body><p>Good content here with enough text.</p></body></html>"
        good_item.get_name.return_value = "chapter_0.xhtml"

        # Second item: raises error
        bad_item = MagicMock()
        bad_item.get_type.return_value = 9
        bad_item.get_content.side_effect = Exception("Broken chapter")
        bad_item.get_name.return_value = "chapter_1.xhtml"

        mock_book.get_items.return_value = [good_item, bad_item]
        mock_book.spine = [(good_item, "yes"), (bad_item, "yes")]

        with patch(
            "src.ingestion.extractors.epub_extractor.ebooklib"
        ) as mock_ebooklib:
            mock_ebooklib.epub.read_epub.return_value = mock_book
            mock_ebooklib.ITEM_DOCUMENT = 9
            mock_ebooklib.ITEM_IMAGE = 1

            result = extract_epub(str(fake_epub))

        assert result.page_count == 2
        assert "Good content" in result.full_text
        assert len(result.errors) > 0
        assert any("chapter_1" in e for e in result.errors)

    def test_extension_warning(self, tmp_path):
        """Non-.epub extension should log warning but still proceed."""
        fake_file = tmp_path / "book.txt"
        fake_file.write_bytes(b"PK fake epub")

        mock_book = self._make_mock_book()

        with patch(
            "src.ingestion.extractors.epub_extractor.ebooklib"
        ) as mock_ebooklib, patch(
            "src.ingestion.extractors.epub_extractor.logger"
        ) as mock_logger:
            mock_ebooklib.epub.read_epub.return_value = mock_book
            mock_ebooklib.ITEM_DOCUMENT = 9
            mock_ebooklib.ITEM_IMAGE = 1

            result = extract_epub(str(fake_file))
            mock_logger.warning.assert_called()
            assert isinstance(result, ExtractionResult)

    def test_all_empty_chapters_raises(self, tmp_path):
        """EPUB where all chapters yield empty text should raise EPUBEmptyError."""
        fake_epub = tmp_path / "empty_text.epub"
        fake_epub.write_bytes(b"PK fake epub")

        chapters = [
            "<html><body></body></html>",
            "<html><body>   </body></html>",
        ]

        mock_book = self._make_mock_book(chapters=chapters)

        with patch(
            "src.ingestion.extractors.epub_extractor.ebooklib"
        ) as mock_ebooklib:
            mock_ebooklib.epub.read_epub.return_value = mock_book
            mock_ebooklib.ITEM_DOCUMENT = 9
            mock_ebooklib.ITEM_IMAGE = 1

            with pytest.raises(EPUBEmptyError):
                extract_epub(str(fake_epub))

    def test_missing_metadata_defaults(self, tmp_path):
        """Should handle EPUBs with missing metadata gracefully."""
        fake_epub = tmp_path / "nometadata.epub"
        fake_epub.write_bytes(b"PK fake epub")

        mock_book = MagicMock()
        mock_book.get_metadata = lambda name, _: []  # No metadata at all

        chapters = ["<html><body><p>Content with enough text for quality scoring.</p></body></html>"]
        mock_items = []
        for i, content in enumerate(chapters):
            mock_item = MagicMock()
            mock_item.get_type.return_value = 9
            mock_item.get_content.return_value = content.encode("utf-8")
            mock_item.get_name.return_value = f"ch_{i}.xhtml"
            mock_items.append(mock_item)

        mock_book.get_items.return_value = mock_items
        mock_book.spine = [(item, "yes") for item in mock_items]

        with patch(
            "src.ingestion.extractors.epub_extractor.ebooklib"
        ) as mock_ebooklib:
            mock_ebooklib.epub.read_epub.return_value = mock_book
            mock_ebooklib.ITEM_DOCUMENT = 9
            mock_ebooklib.ITEM_IMAGE = 1

            result = extract_epub(str(fake_epub))

        assert isinstance(result, ExtractionResult)
        assert result.metadata == {}
