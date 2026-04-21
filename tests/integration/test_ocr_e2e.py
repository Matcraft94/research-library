"""End-to-end integration tests for the OCR pipeline.

Tests the full OCR workflow: CLI flags → config → extraction → OCR fallback.

Marked with ``@pytest.mark.integration`` so they can be excluded from fast
test runs::

    pytest -m "not integration"      # skip E2E
    pytest -m integration            # run only E2E
    pytest                            # run all

Uses mocks for the actual OCR engine (Tesseract) since it may not be
installed in CI environments, but exercises all surrounding logic.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from src.cli.main import app
from src.core.database import Database
from src.core.models import Chunk

runner = CliRunner()

# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_db(tmp_path):
    """Create a temporary database and return its path string."""
    db_path = tmp_path / "test_ocr.db"
    db = Database(str(db_path))
    db.initialize()
    db.close()
    return str(db_path)


@pytest.fixture
def pdf_file(tmp_path):
    """Create a minimal dummy PDF file."""
    f = tmp_path / "scanned.pdf"
    f.write_bytes(b"%PDF-1.4 dummy scanned content")
    return f


def _make_extraction_result(
    *,
    full_text="Extracted text from PDF",
    pages=None,
    quality=0.9,
    extractor_used="pymupdf",
    ocr_attempted=False,
    ocr_success=False,
):
    """Create a mock ExtractionResult."""
    result = MagicMock()
    result.full_text = full_text
    result.pages = pages or [full_text]
    result.metadata = {"title": "Test Document"}
    result.page_count = 1
    result.extraction_quality = quality
    result.extractor_used = extractor_used
    result.ocr_attempted = ocr_attempted
    result.ocr_success = ocr_success
    return result


# ---------------------------------------------------------------------------
# Test: rl scan --ocr indexes a scanned PDF
# ---------------------------------------------------------------------------


class TestOCRScanE2E:
    """E2E tests for rl scan with OCR enabled."""

    @patch("src.ingestion.extractors.pdf_extractor.extract_pdf")
    @patch("src.ingestion.extractors.ocr_extractor.extract_with_ocr")
    @patch("src.ingestion.chunker.chunk_from_extraction")
    @patch("src.search.indexer.Indexer")
    def test_scan_ocr_indexes_scanned_pdf(
        self, mock_indexer_cls, mock_chunk, mock_ocr, mock_extract,
        pdf_file, tmp_db,
    ):
        """rl scan --ocr indexes a scanned PDF using OCR fallback.

        Simulates a scanned PDF where regular extraction yields very low
        quality text, triggering OCR fallback which produces good results.
        """
        # Regular extraction returns poor quality (scanned PDF)
        mock_extract.return_value = _make_extraction_result(
            full_text="   ", quality=0.05, extractor_used="pymupdf",
        )

        # OCR returns good quality text
        mock_ocr.return_value = _make_extraction_result(
            full_text="This is OCRed text from a scanned document about neural networks.",
            quality=0.85,
            extractor_used="ocr",
            ocr_attempted=True,
            ocr_success=True,
        )

        mock_chunk.return_value = [
            Chunk(
                document_id="test-doc",
                content="This is OCRed text from a scanned document about neural networks.",
                chunk_index=0,
                page_start=0,
            )
        ]
        mock_indexer = MagicMock()
        mock_indexer.index_chunks.return_value = 1
        mock_indexer_cls.return_value = mock_indexer

        result = runner.invoke(
            app, ["scan", str(pdf_file), "--db", tmp_db, "--no-enrich", "--ocr"]
        )

        assert result.exit_code == 0
        assert "Scan complete" in result.output
        assert "OCR:" in result.output
        assert "On" in result.output
        # OCR should have been called
        mock_ocr.assert_called_once()

    @patch("src.ingestion.extractors.pdf_extractor.extract_pdf")
    @patch("src.ingestion.chunker.chunk_from_extraction")
    @patch("src.search.indexer.Indexer")
    def test_scan_no_ocr_skips_ocr(
        self, mock_indexer_cls, mock_chunk, mock_extract,
        pdf_file, tmp_db,
    ):
        """rl scan --no-ocr skips OCR even for low-quality extraction.

        Even when regular extraction produces poor results (low quality),
        OCR should NOT be triggered when --no-ocr is used.
        """
        mock_extract.return_value = _make_extraction_result(
            full_text="  ", quality=0.05,
        )

        mock_chunk.return_value = [
            Chunk(document_id="test-doc", content="  ", chunk_index=0, page_start=0)
        ]
        mock_indexer = MagicMock()
        mock_indexer.index_chunks.return_value = 1
        mock_indexer_cls.return_value = mock_indexer

        with patch("src.ingestion.extractors.ocr_extractor.extract_with_ocr") as mock_ocr:
            result = runner.invoke(
                app, ["scan", str(pdf_file), "--db", tmp_db, "--no-enrich", "--no-ocr"]
            )

            assert result.exit_code == 0
            assert "OCR:" in result.output
            assert "Off" in result.output
            # OCR should NOT have been called
            mock_ocr.assert_not_called()

    @patch("src.ingestion.extractors.pdf_extractor.extract_pdf")
    @patch("src.ingestion.extractors.ocr_extractor.extract_with_ocr")
    @patch("src.ingestion.chunker.chunk_from_extraction")
    @patch("src.search.indexer.Indexer")
    def test_scan_ocr_languages_override(
        self, mock_indexer_cls, mock_chunk, mock_ocr, mock_extract,
        pdf_file, tmp_db,
    ):
        """rl scan --ocr-languages overrides default languages."""
        # Poor extraction to trigger OCR
        mock_extract.return_value = _make_extraction_result(quality=0.02)

        mock_ocr.return_value = _make_extraction_result(
            full_text="Bonjour le monde",
            quality=0.9,
            extractor_used="ocr",
        )

        mock_chunk.return_value = [
            Chunk(document_id="test-doc", content="Bonjour le monde", chunk_index=0, page_start=0)
        ]
        mock_indexer = MagicMock()
        mock_indexer.index_chunks.return_value = 1
        mock_indexer_cls.return_value = mock_indexer

        result = runner.invoke(
            app, ["scan", str(pdf_file), "--db", tmp_db, "--no-enrich",
                  "--ocr", "--ocr-languages", "eng"]
        )

        assert result.exit_code == 0
        assert "eng" in result.output
        # Verify OCR was called with the specified language
        call_kwargs = mock_ocr.call_args
        assert call_kwargs[1]["languages"] == ["eng"]

    @patch("src.ingestion.extractors.pdf_extractor.extract_pdf")
    @patch("src.ingestion.extractors.ocr_extractor.extract_with_ocr")
    @patch("src.ingestion.chunker.chunk_from_extraction")
    @patch("src.search.indexer.Indexer")
    def test_ocr_fallback_regular_fails_ocr_succeeds(
        self, mock_indexer_cls, mock_chunk, mock_ocr, mock_extract,
        pdf_file, tmp_db,
    ):
        """OCR fallback: regular extraction fails, OCR succeeds.

        When regular extraction produces very low quality (simulating a
        fully scanned image PDF), OCR should be invoked and its better
        result should be used for indexing.
        """
        # Regular extraction produces near-empty result
        mock_extract.return_value = _make_extraction_result(
            full_text="\n\n\n",
            quality=0.02,
            extractor_used="pymupdf",
        )

        # OCR produces good text
        ocr_text = "This is a scanned academic paper about transformer attention mechanisms."
        mock_ocr.return_value = _make_extraction_result(
            full_text=ocr_text,
            quality=0.92,
            extractor_used="ocr",
            ocr_attempted=True,
            ocr_success=True,
        )

        mock_chunk.return_value = [
            Chunk(document_id="test-doc", content=ocr_text, chunk_index=0, page_start=0)
        ]
        mock_indexer = MagicMock()
        mock_indexer.index_chunks.return_value = 1
        mock_indexer_cls.return_value = mock_indexer

        result = runner.invoke(
            app, ["scan", str(pdf_file), "--db", tmp_db, "--no-enrich", "--ocr"]
        )

        assert result.exit_code == 0
        assert "Indexed:       1" in result.output
        # Verify OCR was used
        mock_ocr.assert_called_once()
        # Verify the OCR result was used (chunks contain OCR text)
        mock_chunk.assert_called_once()
        chunk_call = mock_chunk.call_args
        assert chunk_call[1]["extraction_result"].full_text == ocr_text


# ---------------------------------------------------------------------------
# Test: OCR config integration
# ---------------------------------------------------------------------------


class TestOCRConfigIntegration:
    """Tests for OCR settings read from config.toml."""

    def test_ocr_config_defaults(self):
        """OCRConfig has correct defaults: enabled=False, languages=['eng','spa']."""
        from src.core.config import OCRConfig

        cfg = OCRConfig()
        assert cfg.enabled is False
        assert cfg.languages == ["eng", "spa"]

    def test_ocr_config_custom_values(self):
        """OCRConfig accepts custom values."""
        from src.core.config import OCRConfig

        cfg = OCRConfig(enabled=True, languages=["eng", "fra", "deu"])
        assert cfg.enabled is True
        assert cfg.languages == ["eng", "fra", "deu"]

    def test_config_has_ocr_section(self):
        """Top-level Config includes the ocr section."""
        from src.core.config import Config

        cfg = Config()
        assert hasattr(cfg, "ocr")
        assert cfg.ocr.enabled is False
        assert cfg.ocr.languages == ["eng", "spa"]

    def test_ocr_config_from_toml(self, tmp_path):
        """OCR settings are loaded from config.toml [ocr] section."""
        import toml

        from src.core.config import load_config

        config_file = tmp_path / "config.toml"
        config_file.write_text(toml.dumps({
            "ocr": {
                "enabled": True,
                "languages": ["eng", "jpn"],
            }
        }))

        cfg = load_config(str(config_file))
        assert cfg.ocr.enabled is True
        assert cfg.ocr.languages == ["eng", "jpn"]

    def test_ocr_config_partial_from_toml(self, tmp_path):
        """Partial [ocr] config uses defaults for missing fields."""
        import toml

        from src.core.config import load_config

        config_file = tmp_path / "config.toml"
        config_file.write_text(toml.dumps({
            "ocr": {
                "enabled": True,
            }
        }))

        cfg = load_config(str(config_file))
        assert cfg.ocr.enabled is True
        # Languages should fall back to default
        assert cfg.ocr.languages == ["eng", "spa"]


# ---------------------------------------------------------------------------
# Test: OCR extractor integration
# ---------------------------------------------------------------------------


class TestOCRExtractorIntegration:
    """Integration tests for the OCR extractor module."""

    def test_build_language_string_defaults(self):
        """_build_language_string with default languages."""
        from src.ingestion.extractors.ocr_extractor import _build_language_string

        result = _build_language_string(["eng", "spa"])
        assert result == "eng+spa"

    def test_build_language_string_single(self):
        """_build_language_string with a single language."""
        from src.ingestion.extractors.ocr_extractor import _build_language_string

        result = _build_language_string(["eng"])
        assert result == "eng"

    def test_build_language_string_full_names(self):
        """_build_language_string converts full language names to codes."""
        from src.ingestion.extractors.ocr_extractor import _build_language_string

        result = _build_language_string(["english", "spanish"])
        assert result == "eng+spa"

    def test_build_language_string_mixed(self):
        """_build_language_string handles mixed codes and names."""
        from src.ingestion.extractors.ocr_extractor import _build_language_string

        result = _build_language_string(["eng", "french"])
        assert result == "eng+fra"

    def test_build_language_string_empty(self):
        """_build_language_string with empty list defaults to 'eng'."""
        from src.ingestion.extractors.ocr_extractor import _build_language_string

        result = _build_language_string([])
        assert result == "eng"

    @patch("src.ingestion.extractors.ocr_extractor._check_tesseract", return_value=False)
    def test_ocr_raises_when_tesseract_missing(self, _mock_check, tmp_path):
        """extract_with_ocr raises when Tesseract is not installed."""
        from src.ingestion.extractors.ocr_extractor import _reset_tesseract_check, extract_with_ocr
        from src.ingestion.extractors.pdf_extractor import PDFExtractionError

        _reset_tesseract_check()

        # Create a real file so the existence check passes
        pdf = tmp_path / "dummy.pdf"
        pdf.write_bytes(b"%PDF-1.4 dummy")

        with pytest.raises(PDFExtractionError, match="Tesseract OCR engine is not installed"):
            extract_with_ocr(str(pdf))
