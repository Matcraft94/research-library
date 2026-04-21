"""End-to-end integration tests for EPUB and DJVU extraction pipeline.

Tests the full workflow: CLI scan → extractor dispatch → extraction → indexing
for EPUB and DJVU file formats.

Marked with ``@pytest.mark.integration`` so they can be excluded from fast
test runs::

    pytest -m "not integration"      # skip E2E
    pytest -m integration            # run only E2E
    pytest                            # run all

Uses mocks for external dependencies (ebooklib, djvulibre) so tests run
without those libraries installed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from src.cli.utils import SUPPORTED_EXTENSIONS, extract_document as _extract_document
from src.core.database import Database
from src.core.models import Chunk
from src.ingestion.extractors.epub_extractor import (
    EPUBCorruptedError,
    EPUBEmptyError,
    EPUBFileNotFoundError,
    ExtractionResult as EPUBExtractionResult,
)
from src.ingestion.extractors.djvu_extractor import (
    DJVUCorruptedError,
    DJVUEmptyError,
    DJVUFileNotFoundError,
    ExtractionResult as DJVUExtractionResult,
)

runner = CliRunner()

# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------

pytestmark = pytest.mark.integration

# ebooklib.ITEM_DOCUMENT constant value used by ebooklib
ITEM_DOCUMENT = 9


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_epub_result(
    *,
    full_text: str = "Extracted EPUB chapter text about machine learning.",
    pages: list[str] | None = None,
    metadata: dict | None = None,
    page_count: int = 3,
    quality: float = 0.85,
    extractor_used: str = "ebooklib",
    errors: list[str] | None = None,
) -> EPUBExtractionResult:
    """Create a mock EPUB ExtractionResult."""
    return EPUBExtractionResult(
        full_text=full_text,
        pages=pages or [full_text],
        metadata=metadata or {"title": "Test EPUB Book", "author": "Test Author"},
        page_count=page_count,
        extraction_quality=quality,
        extractor_used=extractor_used,
        errors=errors or [],
    )


def _make_djvu_result(
    *,
    full_text: str = "Extracted DJVU page text about neural networks.",
    pages: list[str] | None = None,
    metadata: dict | None = None,
    page_count: int = 5,
    quality: float = 0.78,
    extractor_used: str = "djvulibre",
    errors: list[str] | None = None,
    has_text_layer: bool = True,
) -> DJVUExtractionResult:
    """Create a mock DJVU ExtractionResult."""
    return DJVUExtractionResult(
        full_text=full_text,
        pages=pages or [full_text],
        metadata=metadata or {"title": "Test DJVU Paper", "author": "Researcher"},
        page_count=page_count,
        extraction_quality=quality,
        extractor_used=extractor_used,
        errors=errors or [],
        has_text_layer=has_text_layer,
    )


def _setup_ebooklib_mocks(mock_ebooklib, mock_bs, chapters_text):
    """Configure ebooklib and BeautifulSoup mocks for EPUB extraction.

    Args:
        mock_ebooklib: The mocked ebooklib module.
        mock_bs: The mocked BeautifulSoup class.
        chapters_text: List of strings, one per chapter.
    """
    # Set ITEM_DOCUMENT first so references to it get the correct value
    mock_ebooklib.ITEM_DOCUMENT = ITEM_DOCUMENT

    items = []
    for i, text in enumerate(chapters_text):
        item = MagicMock()
        item.get_type.return_value = ITEM_DOCUMENT  # Use literal, not the mock attribute
        item.get_content.return_value = f"<html><body><p>{text}</p></body></html>".encode()
        item.get_name.return_value = f"chapter{i + 1}.xhtml"
        items.append(item)

    mock_book = MagicMock()
    mock_book.get_items.return_value = items
    mock_book.get_metadata.return_value = [("Test Book", {})]
    mock_ebooklib.epub.read_epub.return_value = mock_book

    # Each BeautifulSoup call returns a soup whose get_text returns the chapter text
    mock_bs.side_effect = [
        MagicMock(**{"get_text.return_value": text}) for text in chapters_text
    ]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_db(tmp_path):
    """Create a temporary database and return its path string."""
    db_path = tmp_path / "test_epub_djvu.db"
    db = Database(str(db_path))
    db.initialize()
    db.close()
    return str(db_path)


@pytest.fixture
def epub_file(tmp_path):
    """Create a minimal dummy EPUB file."""
    f = tmp_path / "book.epub"
    f.write_bytes(b"PK\x03\x04 dummy epub content for testing")
    return f


@pytest.fixture
def djvu_file(tmp_path):
    """Create a minimal dummy DJVU file."""
    f = tmp_path / "paper.djvu"
    f.write_bytes(b"AT&TFORM dummy djvu content for testing")
    return f


@pytest.fixture
def pdf_file(tmp_path):
    """Create a minimal dummy PDF file."""
    f = tmp_path / "paper.pdf"
    f.write_bytes(b"%PDF-1.4 dummy pdf content")
    return f


# ---------------------------------------------------------------------------
# Test: EPUB extraction E2E
# ---------------------------------------------------------------------------


class TestEPUBExtractionE2E:
    """E2E tests for EPUB extraction via CLI scan."""

    @patch("src.ingestion.chunker.chunk_from_extraction")
    @patch("src.search.indexer.Indexer")
    @patch("src.ingestion.extractors.epub_extractor.ebooklib")
    @patch("src.ingestion.extractors.epub_extractor.BeautifulSoup")
    def test_scan_epub_extracts_and_indexes(
        self, mock_bs, mock_ebooklib, mock_indexer_cls, mock_chunk, epub_file, tmp_db,
    ):
        """rl scan indexes an EPUB file using ebooklib extractor."""
        _setup_ebooklib_mocks(mock_ebooklib, mock_bs, ["Chapter one text about AI."])

        mock_chunk.return_value = [
            Chunk(document_id="test-doc", content="Chapter one text about AI.", chunk_index=0, page_start=0)
        ]
        mock_indexer = MagicMock()
        mock_indexer.index_chunks.return_value = 1
        mock_indexer_cls.return_value = mock_indexer

        result = runner.invoke(
            app, ["scan", str(epub_file), "--db", tmp_db, "--no-enrich"]
        )

        assert result.exit_code == 0, f"Scan failed:\n{result.output}"
        assert "Scan complete" in result.output
        # The output uses Rich formatting; check for "Indexed: 1"
        assert "Indexed:       1" in result.output or "Files indexed: 1 / 1" in result.output

    @patch("src.ingestion.chunker.chunk_from_extraction")
    @patch("src.search.indexer.Indexer")
    @patch("src.ingestion.extractors.epub_extractor.ebooklib")
    @patch("src.ingestion.extractors.epub_extractor.BeautifulSoup")
    def test_scan_epub_multi_chapter(
        self, mock_bs, mock_ebooklib, mock_indexer_cls, mock_chunk, epub_file, tmp_db,
    ):
        """rl scan correctly handles EPUB with multiple chapters."""
        _setup_ebooklib_mocks(
            mock_ebooklib, mock_bs,
            ["Chapter 1 content.", "Chapter 2 content.", "Chapter 3 content."],
        )

        mock_chunk.return_value = [
            Chunk(document_id="test-doc", content="Chapter content.", chunk_index=0, page_start=0)
        ]
        mock_indexer = MagicMock()
        mock_indexer.index_chunks.return_value = 1
        mock_indexer_cls.return_value = mock_indexer

        result = runner.invoke(
            app, ["scan", str(epub_file), "--db", tmp_db, "--no-enrich"]
        )

        assert result.exit_code == 0, f"Scan failed:\n{result.output}"
        assert "Scan complete" in result.output


# ---------------------------------------------------------------------------
# Test: DJVU extraction E2E
# ---------------------------------------------------------------------------


class TestDJVUExtractionE2E:
    """E2E tests for DJVU extraction via CLI scan."""

    @patch("src.ingestion.extractors.djvu_extractor.extract_djvu")
    @patch("src.ingestion.chunker.chunk_from_extraction")
    @patch("src.search.indexer.Indexer")
    def test_scan_djvu_extracts_and_indexes(
        self, mock_indexer_cls, mock_chunk, mock_extract_djvu, djvu_file, tmp_db,
    ):
        """rl scan indexes a DJVU file using djvulibre extractor."""
        mock_extract_djvu.return_value = _make_djvu_result()

        mock_chunk.return_value = [
            Chunk(document_id="test-doc", content="Extracted DJVU page text.", chunk_index=0, page_start=0)
        ]
        mock_indexer = MagicMock()
        mock_indexer.index_chunks.return_value = 1
        mock_indexer_cls.return_value = mock_indexer

        result = runner.invoke(
            app, ["scan", str(djvu_file), "--db", tmp_db, "--no-enrich"]
        )

        assert result.exit_code == 0, f"Scan failed:\n{result.output}"
        assert "Scan complete" in result.output
        assert "Indexed:       1" in result.output or "Files indexed: 1 / 1" in result.output

    @patch("src.ingestion.extractors.djvu_extractor.extract_djvu")
    @patch("src.ingestion.chunker.chunk_from_extraction")
    @patch("src.search.indexer.Indexer")
    def test_scan_djvu_with_text_layer(
        self, mock_indexer_cls, mock_chunk, mock_extract_djvu, djvu_file, tmp_db,
    ):
        """DJVU with text layer produces high quality extraction."""
        mock_extract_djvu.return_value = _make_djvu_result(
            full_text="This is OCRed text from the DJVU document.",
            quality=0.92,
            has_text_layer=True,
            page_count=10,
        )

        mock_chunk.return_value = [
            Chunk(document_id="test-doc", content="This is OCRed text from the DJVU document.", chunk_index=0, page_start=0)
        ]
        mock_indexer = MagicMock()
        mock_indexer.index_chunks.return_value = 1
        mock_indexer_cls.return_value = mock_indexer

        result = runner.invoke(
            app, ["scan", str(djvu_file), "--db", tmp_db, "--no-enrich"]
        )

        assert result.exit_code == 0
        mock_extract_djvu.assert_called_once()

    @patch("src.ingestion.extractors.djvu_extractor.extract_djvu")
    @patch("src.ingestion.chunker.chunk_from_extraction")
    @patch("src.search.indexer.Indexer")
    def test_scan_djvu_no_text_layer(
        self, mock_indexer_cls, mock_chunk, mock_extract_djvu, djvu_file, tmp_db,
    ):
        """DJVU without text layer (scanned) still indexes with low quality."""
        mock_extract_djvu.return_value = _make_djvu_result(
            full_text="Placeholder text for no-layer DJVU.",
            quality=0.1,
            has_text_layer=False,
            page_count=5,
            pages=["Placeholder text for no-layer DJVU."],
        )

        mock_chunk.return_value = [
            Chunk(document_id="test-doc", content="Placeholder text for no-layer DJVU.", chunk_index=0, page_start=0)
        ]
        mock_indexer = MagicMock()
        mock_indexer.index_chunks.return_value = 1
        mock_indexer_cls.return_value = mock_indexer

        result = runner.invoke(
            app, ["scan", str(djvu_file), "--db", tmp_db, "--no-enrich"]
        )

        # Should succeed — the pipeline handles low-quality extractions
        assert result.exit_code == 0

    @patch("src.ingestion.extractors.djvu_extractor.extract_djvu")
    @patch("src.ingestion.chunker.chunk_from_extraction")
    @patch("src.search.indexer.Indexer")
    def test_scan_djv_extension(
        self, mock_indexer_cls, mock_chunk, mock_extract_djvu, tmp_path, tmp_db,
    ):
        """rl scan accepts .djv extension as well as .djvu."""
        djv_file = tmp_path / "document.djv"
        djv_file.write_bytes(b"AT&TFORM dummy djv content")

        mock_extract_djvu.return_value = _make_djvu_result()

        mock_chunk.return_value = [
            Chunk(document_id="test-doc", content="Text.", chunk_index=0, page_start=0)
        ]
        mock_indexer = MagicMock()
        mock_indexer.index_chunks.return_value = 1
        mock_indexer_cls.return_value = mock_indexer

        result = runner.invoke(
            app, ["scan", str(djv_file), "--db", tmp_db, "--no-enrich"]
        )

        assert result.exit_code == 0, f"Scan failed:\n{result.output}"
        assert "Scan complete" in result.output


# ---------------------------------------------------------------------------
# Test: Same filename, different format → separate documents
# ---------------------------------------------------------------------------


class TestSameNameDifferentFormat:
    """Verify that PDF and EPUB with the same stem get different hashes."""

    @patch("src.ingestion.extractors.epub_extractor.extract_epub")
    @patch("src.ingestion.extractors.pdf_extractor.extract_pdf")
    @patch("src.ingestion.chunker.chunk_from_extraction")
    @patch("src.search.indexer.Indexer")
    def test_pdf_and_epub_same_name_different_documents(
        self,
        mock_indexer_cls,
        mock_chunk,
        mock_extract_pdf,
        mock_extract_epub,
        tmp_path,
        tmp_db,
    ):
        """PDF and EPUB with same filename stem index as separate documents.

        This verifies that the hash-based deduplication correctly distinguishes
        between different formats even when the filename stem is identical.
        The file_hash is computed from file content (SHA-256), so different
        formats with same name produce different hashes.
        """
        # Create both paper.pdf and paper.epub in the same directory
        pdf_file = tmp_path / "paper.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 unique pdf content for paper")

        epub_file = tmp_path / "paper.epub"
        epub_file.write_bytes(b"PK\x03\x04 unique epub content for paper")

        # Verify they'd produce different hashes
        pdf_hash = hashlib.sha256(pdf_file.read_bytes()).hexdigest()
        epub_hash = hashlib.sha256(epub_file.read_bytes()).hexdigest()
        assert pdf_hash != epub_hash, "PDF and EPUB should have different content hashes"

        # Mock PDF extraction
        pdf_result = MagicMock()
        pdf_result.full_text = "PDF text about quantum computing."
        pdf_result.pages = ["PDF text about quantum computing."]
        pdf_result.metadata = {"title": "Paper (PDF)"}
        pdf_result.page_count = 1
        pdf_result.extraction_quality = 0.9
        pdf_result.extractor_used = "pymupdf"
        mock_extract_pdf.return_value = pdf_result

        # Mock EPUB extraction
        mock_extract_epub.return_value = _make_epub_result(
            full_text="EPUB text about quantum computing.",
            metadata={"title": "Paper (EPUB)"},
        )

        mock_chunk.return_value = [
            Chunk(document_id="test-doc", content="chunk text", chunk_index=0, page_start=0)
        ]
        mock_indexer = MagicMock()
        mock_indexer.index_chunks.return_value = 1
        mock_indexer_cls.return_value = mock_indexer

        # Scan the directory
        result = runner.invoke(
            app, ["scan", str(tmp_path), "--db", tmp_db, "--no-enrich"]
        )

        assert result.exit_code == 0, f"Scan failed:\n{result.output}"
        assert "Scan complete" in result.output
        assert "Indexed:       2" in result.output

        # Verify both documents exist in DB with different hashes
        db = Database(tmp_db)
        docs = db.fetchall("SELECT file_path, file_hash FROM documents ORDER BY file_path")
        db.close()

        assert len(docs) == 2, f"Expected 2 documents, got {len(docs)}"
        hashes = {d["file_hash"] for d in docs}
        assert len(hashes) == 2, "Expected 2 different hashes for PDF and EPUB"


# ---------------------------------------------------------------------------
# Test: CLI scan accepts EPUB and DJVU extensions
# ---------------------------------------------------------------------------


class TestCLISupportedExtensions:
    """Verify CLI scan command accepts EPUB and DJVU file extensions."""

    def test_supported_extensions_includes_epub(self):
        """SUPPORTED_EXTENSIONS includes .epub."""
        assert ".epub" in SUPPORTED_EXTENSIONS

    def test_supported_extensions_includes_djvu(self):
        """SUPPORTED_EXTENSIONS includes .djvu."""
        assert ".djvu" in SUPPORTED_EXTENSIONS

    def test_supported_extensions_includes_djv(self):
        """SUPPORTED_EXTENSIONS includes .djv (alternate extension)."""
        assert ".djv" in SUPPORTED_EXTENSIONS

    def test_scan_rejects_unsupported_extension(self, tmp_path, tmp_db):
        """rl scan rejects a file with an unsupported extension."""
        txt_file = tmp_path / "document.txt"
        txt_file.write_text("Not a supported format")

        result = runner.invoke(
            app, ["scan", str(txt_file), "--db", tmp_db]
        )

        assert result.exit_code == 1
        assert "Unsupported" in result.output or "supported" in result.output

    @patch("src.ingestion.extractors.epub_extractor.extract_epub")
    @patch("src.ingestion.extractors.djvu_extractor.extract_djvu")
    @patch("src.ingestion.chunker.chunk_from_extraction")
    @patch("src.search.indexer.Indexer")
    def test_scan_directory_finds_epub_and_djvu(
        self,
        mock_indexer_cls,
        mock_chunk,
        mock_extract_djvu,
        mock_extract_epub,
        tmp_path,
        tmp_db,
    ):
        """rl scan on a directory discovers both EPUB and DJVU files."""
        # Create files of each type
        epub_file = tmp_path / "book.epub"
        epub_file.write_bytes(b"PK\x03\x04 epub content")

        djvu_file = tmp_path / "paper.djvu"
        djvu_file.write_bytes(b"AT&TFORM djvu content")

        # Also create a file that should NOT be picked up
        txt_file = tmp_path / "notes.txt"
        txt_file.write_text("Should be ignored")

        mock_extract_epub.return_value = _make_epub_result()
        mock_extract_djvu.return_value = _make_djvu_result()

        mock_chunk.return_value = [
            Chunk(document_id="test-doc", content="text", chunk_index=0, page_start=0)
        ]
        mock_indexer = MagicMock()
        mock_indexer.index_chunks.return_value = 1
        mock_indexer_cls.return_value = mock_indexer

        result = runner.invoke(
            app, ["scan", str(tmp_path), "--db", tmp_db, "--no-enrich"]
        )

        assert result.exit_code == 0, f"Scan failed:\n{result.output}"
        assert "Scan complete" in result.output
        assert "Indexed:       2" in result.output


# ---------------------------------------------------------------------------
# Test: _extract_document dispatches correctly
# ---------------------------------------------------------------------------


class TestExtractDocumentRouter:
    """Tests for _extract_document routing logic."""

    @patch("src.ingestion.extractors.epub_extractor.extract_epub")
    def test_dispatches_epub(self, mock_extract_epub, epub_file):
        """_extract_document dispatches .epub to extract_epub."""
        mock_extract_epub.return_value = _make_epub_result()

        result = _extract_document(str(epub_file))

        assert result.extractor_used == "ebooklib"
        mock_extract_epub.assert_called_once()

    @patch("src.ingestion.extractors.djvu_extractor.extract_djvu")
    def test_dispatches_djvu(self, mock_extract_djvu, djvu_file):
        """_extract_document dispatches .djvu to extract_djvu."""
        mock_extract_djvu.return_value = _make_djvu_result()

        result = _extract_document(str(djvu_file))

        assert result.extractor_used == "djvulibre"
        mock_extract_djvu.assert_called_once_with(str(djvu_file))

    @patch("src.ingestion.extractors.djvu_extractor.extract_djvu")
    def test_dispatches_djv_extension(self, mock_extract_djvu, tmp_path):
        """_extract_document dispatches .djv to extract_djvu."""
        djv_file = tmp_path / "doc.djv"
        djv_file.write_bytes(b"AT&TFORM content")
        mock_extract_djvu.return_value = _make_djvu_result()

        result = _extract_document(str(djv_file))

        assert result.extractor_used == "djvulibre"
        mock_extract_djvu.assert_called_once()

    def test_rejects_unsupported_extension(self, tmp_path):
        """_extract_document raises ValueError for unsupported extensions."""
        txt_file = tmp_path / "file.txt"
        txt_file.write_text("text")

        with pytest.raises(ValueError, match="Unsupported file format"):
            _extract_document(str(txt_file))

    def test_rejects_unsupported_extension_json(self, tmp_path):
        """_extract_document raises ValueError for .json files."""
        json_file = tmp_path / "data.json"
        json_file.write_text("{}")

        with pytest.raises(ValueError, match="Unsupported file format"):
            _extract_document(str(json_file))


# ---------------------------------------------------------------------------
# Test: Error handling
# ---------------------------------------------------------------------------


class TestErrorHandling:
    """Tests for error handling when files are corrupt or missing."""

    def test_epub_file_not_found(self):
        """extract_epub raises EPUBFileNotFoundError for missing files."""
        with pytest.raises(EPUBFileNotFoundError, match="File not found"):
            from src.ingestion.extractors.epub_extractor import extract_epub
            extract_epub("/nonexistent/path/book.epub")

    def test_djvu_file_not_found(self):
        """extract_djvu raises DJVUFileNotFoundError for missing files."""
        with pytest.raises(DJVUFileNotFoundError, match="File not found"):
            from src.ingestion.extractors.djvu_extractor import extract_djvu
            extract_djvu("/nonexistent/path/paper.djvu")

    @patch("src.ingestion.extractors.epub_extractor.ebooklib")
    def test_epub_corrupted_file(self, mock_ebooklib, epub_file):
        """extract_epub raises EPUBCorruptedError when ebooklib fails."""
        mock_ebooklib.epub.read_epub.side_effect = Exception("corrupt epub")
        mock_ebooklib.ITEM_DOCUMENT = ITEM_DOCUMENT

        with pytest.raises(EPUBCorruptedError, match="Cannot read EPUB"):
            from src.ingestion.extractors.epub_extractor import extract_epub
            extract_epub(str(epub_file))

    @patch("src.ingestion.extractors.epub_extractor.ebooklib")
    def test_epub_empty_no_chapters(self, mock_ebooklib, epub_file):
        """extract_epub raises EPUBEmptyError when there are no chapters."""
        mock_book = MagicMock()
        mock_book.get_items.return_value = []  # No items at all
        mock_book.get_metadata.return_value = []
        mock_ebooklib.epub.read_epub.return_value = mock_book
        mock_ebooklib.ITEM_DOCUMENT = ITEM_DOCUMENT

        with pytest.raises(EPUBEmptyError, match="no document chapters"):
            from src.ingestion.extractors.epub_extractor import extract_epub
            extract_epub(str(epub_file))

    @patch("src.ingestion.extractors.epub_extractor.ebooklib")
    @patch("src.ingestion.extractors.epub_extractor.BeautifulSoup")
    def test_epub_empty_all_whitespace(self, mock_bs, mock_ebooklib, epub_file):
        """extract_epub raises EPUBEmptyError when all chapters are whitespace."""
        mock_ebooklib.ITEM_DOCUMENT = ITEM_DOCUMENT

        mock_item = MagicMock()
        mock_item.get_type.return_value = ITEM_DOCUMENT
        mock_item.get_content.return_value = b"<html><body>   </body></html>"
        mock_item.get_name.return_value = "blank.xhtml"

        mock_book = MagicMock()
        mock_book.get_items.return_value = [mock_item]
        mock_book.get_metadata.return_value = []
        mock_ebooklib.epub.read_epub.return_value = mock_book

        # The _extract_text_from_html function calls BeautifulSoup; mock it
        # to return a soup whose get_text returns whitespace-only text
        mock_soup = MagicMock()
        mock_soup.get_text.return_value = "   "  # All whitespace
        mock_bs.return_value = mock_soup

        with pytest.raises(EPUBEmptyError, match="no extractable text"):
            from src.ingestion.extractors.epub_extractor import extract_epub
            extract_epub(str(epub_file))

    @patch("src.ingestion.extractors.djvu_extractor._extract_with_djvulibre")
    def test_djvu_corrupted_file(self, mock_extract, djvu_file):
        """extract_djvu raises DJVUCorruptedError for corrupted files."""
        mock_extract.side_effect = DJVUCorruptedError("Cannot open DJVU")

        with pytest.raises(DJVUCorruptedError, match="Cannot open DJVU"):
            from src.ingestion.extractors.djvu_extractor import extract_djvu
            extract_djvu(str(djvu_file))

    @patch("src.ingestion.extractors.djvu_extractor._extract_with_djvulibre")
    def test_djvu_zero_pages(self, mock_extract, djvu_file):
        """extract_djvu raises DJVUEmptyError for documents with zero pages."""
        mock_extract.return_value = _make_djvu_result(
            page_count=0,
            full_text="",
            pages=[],
            quality=0.0,
        )

        with pytest.raises(DJVUEmptyError, match="zero pages"):
            from src.ingestion.extractors.djvu_extractor import extract_djvu
            extract_djvu(str(djvu_file))

    @patch("src.ingestion.extractors.epub_extractor.ebooklib")
    @patch("src.ingestion.chunker.chunk_from_extraction")
    @patch("src.search.indexer.Indexer")
    def test_scan_epub_corrupted_reports_error(
        self, mock_indexer_cls, mock_chunk, mock_ebooklib, epub_file, tmp_db,
    ):
        """rl scan reports an error when EPUB is corrupted."""
        mock_ebooklib.epub.read_epub.side_effect = Exception("Corrupt EPUB")
        mock_ebooklib.ITEM_DOCUMENT = ITEM_DOCUMENT

        result = runner.invoke(
            app, ["scan", str(epub_file), "--db", tmp_db, "--no-enrich"]
        )

        assert "Failed" in result.output or "Extraction failed" in result.output

    @patch("src.ingestion.extractors.djvu_extractor.extract_djvu")
    @patch("src.ingestion.chunker.chunk_from_extraction")
    @patch("src.search.indexer.Indexer")
    def test_scan_djvu_corrupted_reports_error(
        self, mock_indexer_cls, mock_chunk, mock_extract_djvu, djvu_file, tmp_db,
    ):
        """rl scan reports an error when DJVU is corrupted."""
        mock_extract_djvu.side_effect = DJVUCorruptedError("Cannot open DJVU")

        result = runner.invoke(
            app, ["scan", str(djvu_file), "--db", tmp_db, "--no-enrich"]
        )

        assert "Failed" in result.output or "Extraction failed" in result.output

    def test_scan_nonexistent_path(self, tmp_db):
        """rl scan reports error for non-existent path."""
        result = runner.invoke(
            app, ["scan", "/nonexistent/file.epub", "--db", tmp_db]
        )
        assert result.exit_code == 1


# ---------------------------------------------------------------------------
# Import for CLI app (used above)
# ---------------------------------------------------------------------------

from src.cli.main import app
