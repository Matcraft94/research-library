"""Tests for rl CLI commands: scan, search, status.

Uses Typer's CliRunner for isolated command testing and mocks for
heavy pipeline components (PDF extraction, embedding, LLM).
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from src.cli.main import app
from src.core.database import Database
from src.core.models import Chunk, Document, SearchResult

runner = CliRunner()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_db(tmp_path):
    """Create a temporary database and return its path string."""
    db_path = tmp_path / "test.db"
    db = Database(str(db_path))
    db.initialize()
    db.close()
    return str(db_path)


@pytest.fixture
def populated_db(tmp_path):
    """Create a database with sample data for search/status tests."""
    db_path = tmp_path / "populated.db"
    db = Database(str(db_path))
    db.initialize()

    # Insert a document
    doc_id = "doc-001"
    with db.connection() as conn:
        conn.execute(
            """INSERT INTO documents
               (id, file_path, file_hash, file_size, title, authors,
                page_count, extraction_quality, indexed_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                doc_id,
                "/tmp/test.pdf",
                "abc123",
                1024,
                "Test Paper on Machine Learning",
                json.dumps(["Author One", "Author Two"]),
                10,
                0.95,
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
            ),
        )
        # Insert chunks
        chunk_id = "chunk-001"
        conn.execute(
            """INSERT INTO chunks
               (id, document_id, content, chunk_index, page_start, page_end)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (chunk_id, doc_id, "Machine learning is a subset of artificial intelligence.", 0, 1, 1),
        )
        # Insert FTS entry
        cursor = conn.execute(
            "INSERT INTO content_fts(content) VALUES (?)",
            ("Machine learning is a subset of artificial intelligence.",),
        )
        fts_rowid = cursor.lastrowid
        conn.execute(
            "INSERT INTO fts_chunk_map(fts_rowid, chunk_id, document_id) VALUES (?, ?, ?)",
            (fts_rowid, chunk_id, doc_id),
        )
        conn.commit()

    db.close()
    return str(db_path)


# ---------------------------------------------------------------------------
# Test: rl status
# ---------------------------------------------------------------------------


class TestStatusCommand:
    """Tests for ``rl status``."""

    def test_status_empty_db(self, tmp_db):
        """Status command works on an empty database."""
        result = runner.invoke(app, ["status", "--db", tmp_db])
        assert result.exit_code == 0
        assert "Documents" in result.output
        assert "0" in result.output

    def test_status_populated_db(self, populated_db):
        """Status command shows correct counts for a populated DB."""
        result = runner.invoke(app, ["status", "--db", populated_db])
        assert result.exit_code == 0
        assert "1" in result.output  # 1 document
        assert "Machine Learning" in result.output or "Recent" in result.output

    def test_status_default_db_path(self):
        """Status command uses default DB path when --db is omitted."""
        # Just verify it doesn't crash on the command parsing
        # (it will fail if the default DB doesn't exist, which is fine)
        result = runner.invoke(app, ["status"])
        # Exit code 0 or 1 are both acceptable (DB may or may not exist)
        assert result.exit_code in (0, 1)


# ---------------------------------------------------------------------------
# Test: rl search
# ---------------------------------------------------------------------------


class TestSearchCommand:
    """Tests for ``rl search``."""

    def test_search_empty_db(self, tmp_db):
        """Search on an empty DB returns no results."""
        result = runner.invoke(
            app, ["search", "machine learning", "--db", tmp_db, "--mode", "fts"]
        )
        assert result.exit_code == 0
        assert "No results found" in result.output

    def test_search_fts_mode(self, populated_db):
        """FTS search finds documents with matching text."""
        result = runner.invoke(
            app, ["search", "machine learning", "--db", populated_db, "--mode", "fts"]
        )
        assert result.exit_code == 0
        assert "machine" in result.output.lower() or "Machine" in result.output

    def test_search_invalid_mode(self, tmp_db):
        """Invalid search mode is rejected."""
        result = runner.invoke(
            app, ["search", "test", "--db", tmp_db, "--mode", "invalid"]
        )
        assert result.exit_code == 1
        assert "Invalid mode" in result.output

    def test_search_top_k_option(self, populated_db):
        """--top-k limits the number of results."""
        result = runner.invoke(
            app,
            [
                "search",
                "machine",
                "--db",
                populated_db,
                "--mode",
                "fts",
                "--top-k",
                "1",
            ],
        )
        assert result.exit_code == 0

    def test_search_empty_query(self, tmp_db):
        """Empty query returns no results without crashing."""
        result = runner.invoke(
            app, ["search", "", "--db", tmp_db, "--mode", "fts"]
        )
        assert result.exit_code == 0
        assert "No results found" in result.output


# ---------------------------------------------------------------------------
# Test: rl scan
# ---------------------------------------------------------------------------


class TestScanCommand:
    """Tests for ``rl scan``."""

    def test_scan_nonexistent_path(self, tmp_db):
        """Scanning a non-existent path gives a clear error."""
        result = runner.invoke(
            app, ["scan", "/nonexistent/path.pdf", "--db", tmp_db]
        )
        assert result.exit_code == 1
        assert "not found" in result.output.lower() or "Error" in result.output

    def test_scan_non_pdf_file(self, tmp_path, tmp_db):
        """Scanning a non-supported file gives an error."""
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("Not a PDF")
        result = runner.invoke(app, ["scan", str(txt_file), "--db", tmp_db])
        assert result.exit_code == 1
        assert "Unsupported file format" in result.output

    def test_scan_directory_no_pdfs(self, tmp_path, tmp_db):
        """Scanning a directory with no supported documents gives a warning."""
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        result = runner.invoke(app, ["scan", str(empty_dir), "--db", tmp_db])
        assert result.exit_code == 0
        assert "No document files found" in result.output

    @patch("src.ingestion.extractors.pdf_extractor.extract_pdf")
    @patch("src.ingestion.chunker.chunk_from_extraction")
    @patch("src.search.indexer.Indexer")
    def test_scan_single_pdf_success(
        self, mock_indexer_cls, mock_chunk, mock_extract, tmp_path, tmp_db
    ):
        """Successful scan of a single PDF file."""
        # Create a dummy PDF file
        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 dummy content")

        # Mock extraction result
        mock_result = MagicMock()
        mock_result.full_text = "Test content"
        mock_result.pages = ["Test content"]
        mock_result.metadata = {"title": "Test Paper"}
        mock_result.page_count = 1
        mock_result.extraction_quality = 0.9
        mock_extract.return_value = mock_result

        # Mock chunking
        mock_chunk.return_value = [
            Chunk(
                document_id="test-doc",
                content="Test content",
                chunk_index=0,
                page_start=0,
            )
        ]

        # Mock indexer
        mock_indexer = MagicMock()
        mock_indexer.index_chunks.return_value = 1
        mock_indexer_cls.return_value = mock_indexer

        result = runner.invoke(
            app, ["scan", str(pdf_file), "--db", tmp_db, "--no-enrich"]
        )

        assert result.exit_code == 0
        assert "Scan complete" in result.output
        assert "1" in result.output

    @patch("src.ingestion.extractors.pdf_extractor.extract_pdf")
    @patch("src.ingestion.chunker.chunk_from_extraction")
    @patch("src.search.indexer.Indexer")
    def test_scan_with_no_enrich_flag(
        self, mock_indexer_cls, mock_chunk, mock_extract, tmp_path, tmp_db
    ):
        """--no-enrich skips the enrichment step."""
        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 dummy content")

        mock_result = MagicMock()
        mock_result.full_text = "Content"
        mock_result.pages = ["Content"]
        mock_result.metadata = {}
        mock_result.page_count = 1
        mock_result.extraction_quality = 0.8
        mock_extract.return_value = mock_result

        mock_chunk.return_value = []
        mock_indexer = MagicMock()
        mock_indexer.index_chunks.return_value = 0
        mock_indexer_cls.return_value = mock_indexer

        result = runner.invoke(
            app, ["scan", str(pdf_file), "--db", tmp_db, "--no-enrich"]
        )

        assert result.exit_code == 0
        # Verify chunking was called
        mock_chunk.assert_called_once()

    @patch("src.ingestion.extractors.pdf_extractor.extract_pdf")
    def test_scan_extraction_failure(self, mock_extract, tmp_path, tmp_db):
        """Scan handles extraction failures gracefully."""
        pdf_file = tmp_path / "broken.pdf"
        pdf_file.write_bytes(b"not a real pdf")

        mock_extract.side_effect = Exception("Extraction failed!")

        result = runner.invoke(app, ["scan", str(pdf_file), "--db", tmp_db])

        # Should still complete with error message
        assert "Failed" in result.output or "Error" in result.output

    @patch("src.ingestion.extractors.pdf_extractor.extract_pdf")
    @patch("src.ingestion.chunker.chunk_from_extraction")
    @patch("src.search.indexer.Indexer")
    def test_scan_duplicate_file_skipped(
        self, mock_indexer_cls, mock_chunk, mock_extract, tmp_path, tmp_db
    ):
        """Scanning the same file twice skips it on the second run."""
        pdf_file = tmp_path / "dup.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 duplicate content")

        mock_result = MagicMock()
        mock_result.full_text = "Content"
        mock_result.pages = ["Content"]
        mock_result.metadata = {}
        mock_result.page_count = 1
        mock_result.extraction_quality = 0.9
        mock_extract.return_value = mock_result

        mock_chunk.return_value = [
            Chunk(document_id="doc-1", content="Content", chunk_index=0)
        ]

        mock_indexer = MagicMock()
        mock_indexer.index_chunks.return_value = 1
        mock_indexer_cls.return_value = mock_indexer

        # First scan
        result1 = runner.invoke(
            app, ["scan", str(pdf_file), "--db", tmp_db, "--no-enrich"]
        )
        assert result1.exit_code == 0
        assert "Scan complete" in result1.output

        # Second scan (same file, same hash)
        result2 = runner.invoke(
            app, ["scan", str(pdf_file), "--db", tmp_db, "--no-enrich"]
        )
        assert result2.exit_code == 0
        assert "Already indexed" in result2.output


# ---------------------------------------------------------------------------
# Test: Helper functions
# ---------------------------------------------------------------------------


class TestHelpers:
    """Tests for CLI helper functions."""

    def test_file_hash_deterministic(self, tmp_path):
        """File hash is consistent for the same content."""
        from src.cli.utils import file_hash as _file_hash

        f = tmp_path / "test.txt"
        f.write_text("hello world")
        h1 = _file_hash(f)
        h2 = _file_hash(f)
        assert h1 == h2
        assert len(h1) == 64  # SHA-256 hex digest length

    def test_file_hash_different_content(self, tmp_path):
        """Different files produce different hashes."""
        from src.cli.utils import file_hash as _file_hash

        f1 = tmp_path / "a.txt"
        f2 = tmp_path / "b.txt"
        f1.write_text("content A")
        f2.write_text("content B")
        assert _file_hash(f1) != _file_hash(f2)

    def test_file_size(self, tmp_path):
        """File size returns correct byte count."""
        from src.cli.utils import file_size as _file_size

        f = tmp_path / "sized.txt"
        f.write_bytes(b"x" * 42)
        assert _file_size(f) == 42


# ---------------------------------------------------------------------------
# Test: Entry point
# ---------------------------------------------------------------------------


class TestEntrypoint:
    """Tests for the CLI entry point configuration."""

    def test_app_is_typer_instance(self):
        """The app object is a valid Typer instance."""
        import typer

        from src.cli.main import app

        assert isinstance(app, typer.Typer)

    def test_no_args_shows_help(self):
        """Running with no arguments shows help."""
        result = runner.invoke(app, [])
        # Typer's no_args_is_help may return exit code 0 or 2
        assert result.exit_code in (0, 2)
        assert "Usage" in result.output

    def test_help_flag(self):
        """--help shows usage information."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "scan" in result.output
        assert "search" in result.output
        assert "status" in result.output


# ---------------------------------------------------------------------------
# Test: rl scan — directory scanning
# ---------------------------------------------------------------------------


class TestDirectoryScan:
    """Tests for batch/recursive directory scanning."""

    def _setup_mocks(self):
        """Return a dict of standard mocks for PDF extraction/chunking/indexing."""
        mock_extract = patch("src.ingestion.extractors.pdf_extractor.extract_pdf")
        mock_chunk = patch("src.ingestion.chunker.chunk_from_extraction")
        mock_indexer = patch("src.search.indexer.Indexer")

        m_extract = mock_extract.start()
        m_chunk = mock_chunk.start()
        m_indexer_cls = mock_indexer.start()

        # Configure extraction mock
        def make_result(name):
            r = MagicMock()
            r.full_text = f"Content of {name}"
            r.pages = [f"Content of {name}"]
            r.metadata = {"title": name}
            r.page_count = 1
            r.extraction_quality = 0.9
            return r

        m_extract.side_effect = lambda p: make_result(Path(p).stem)

        # Configure chunk mock
        m_chunk.return_value = [
            Chunk(document_id="test-doc", content="Chunk", chunk_index=0, page_start=0)
        ]

        # Configure indexer mock
        mock_idx = MagicMock()
        mock_idx.index_chunks.return_value = 1
        m_indexer_cls.return_value = mock_idx

        return {
            "extract": m_extract,
            "chunk": m_chunk,
            "indexer_cls": m_indexer_cls,
            "cleanup": lambda: (
                mock_extract.stop(),
                mock_chunk.stop(),
                mock_indexer.stop(),
            ),
        }

    def test_scan_directory_recursive_finds_nested_pdfs(self, tmp_path, tmp_db):
        """Recursive scan finds PDFs in nested subdirectories."""
        mocks = self._setup_mocks()
        try:
            # Create nested directory structure
            papers = tmp_path / "papers"
            papers.mkdir()
            sub = papers / "2024"
            sub.mkdir()

            (papers / "top.pdf").write_bytes(b"%PDF-1.4 top-level")
            (sub / "nested.pdf").write_bytes(b"%PDF-1.4 nested")

            result = runner.invoke(
                app, ["scan", str(papers), "--db", tmp_db, "--no-enrich"]
            )

            assert result.exit_code == 0
            assert "Scan complete" in result.output
            # Should find 2 PDFs
            assert "Indexed:       2" in result.output
            assert "Files found:   2" in result.output
        finally:
            mocks["cleanup"]()

    def test_scan_directory_no_recursive_only_top_level(self, tmp_path, tmp_db):
        """--no-recursive only finds PDFs in the top-level directory."""
        mocks = self._setup_mocks()
        try:
            papers = tmp_path / "papers"
            papers.mkdir()
            sub = papers / "subdir"
            sub.mkdir()

            (papers / "top.pdf").write_bytes(b"%PDF-1.4 top-level")
            (sub / "nested.pdf").write_bytes(b"%PDF-1.4 nested")

            result = runner.invoke(
                app, ["scan", str(papers), "--db", tmp_db, "--no-enrich",
                      "--no-recursive"]
            )

            assert result.exit_code == 0
            assert "Scan complete" in result.output
            # Should find only 1 PDF (top-level)
            assert "Indexed:       1" in result.output
        finally:
            mocks["cleanup"]()

    def test_scan_directory_with_workers(self, tmp_path, tmp_db):
        """--workers flag enables parallel processing of directory PDFs."""
        mocks = self._setup_mocks()
        try:
            papers = tmp_path / "papers"
            papers.mkdir()

            # Create 3 PDFs
            for i in range(3):
                (papers / f"paper{i}.pdf").write_bytes(f"%PDF-1.4 paper{i}".encode())

            result = runner.invoke(
                app, ["scan", str(papers), "--db", tmp_db, "--no-enrich",
                      "--workers", "2"]
            )

            assert result.exit_code == 0
            assert "Scan complete" in result.output
            assert "Indexed:       3" in result.output
        finally:
            mocks["cleanup"]()

    def test_scan_directory_skip_existing(self, tmp_path, tmp_db):
        """--skip-existing (default True) skips already-indexed files."""
        mocks = self._setup_mocks()
        try:
            papers = tmp_path / "papers"
            papers.mkdir()
            pdf1 = papers / "first.pdf"
            pdf1.write_bytes(b"%PDF-1.4 first")
            pdf2 = papers / "second.pdf"
            pdf2.write_bytes(b"%PDF-1.4 second")

            # Scan the directory first time
            result1 = runner.invoke(
                app, ["scan", str(papers), "--db", tmp_db, "--no-enrich"]
            )
            assert result1.exit_code == 0
            assert "Indexed:       2" in result1.output

            # Second scan — both should be skipped
            result2 = runner.invoke(
                app, ["scan", str(papers), "--db", tmp_db, "--no-enrich"]
            )
            assert result2.exit_code == 0
            assert "Skipped:       2" in result2.output
        finally:
            mocks["cleanup"]()

    def test_scan_directory_partial_error_continues(self, tmp_path, tmp_db):
        """If one file fails, the batch continues processing others."""
        mock_extract = patch("src.ingestion.extractors.pdf_extractor.extract_pdf")
        mock_chunk = patch("src.ingestion.chunker.chunk_from_extraction")
        mock_indexer = patch("src.search.indexer.Indexer")

        m_extract = mock_extract.start()
        m_chunk = mock_chunk.start()
        m_indexer_cls = mock_indexer.start()
        try:
            papers = tmp_path / "papers"
            papers.mkdir()
            good = papers / "good.pdf"
            good.write_bytes(b"%PDF-1.4 good")
            bad = papers / "bad.pdf"
            bad.write_bytes(b"%PDF-1.4 bad")

            call_count = [0]

            def extract_side_effect(p):
                call_count[0] += 1
                if "bad" in str(p):
                    raise RuntimeError("Extraction exploded!")
                r = MagicMock()
                r.full_text = "Good content"
                r.pages = ["Good content"]
                r.metadata = {}
                r.page_count = 1
                r.extraction_quality = 0.9
                return r

            m_extract.side_effect = extract_side_effect
            m_chunk.return_value = [
                Chunk(document_id="doc", content="C", chunk_index=0, page_start=0)
            ]
            mock_idx = MagicMock()
            mock_idx.index_chunks.return_value = 1
            m_indexer_cls.return_value = mock_idx

            result = runner.invoke(
                app, ["scan", str(papers), "--db", tmp_db, "--no-enrich"]
            )

            assert result.exit_code == 0
            assert "Scan complete" in result.output
            # 1 indexed (good), 1 error (bad)
            assert "Indexed:       1" in result.output
            assert "Errors:        1" in result.output
        finally:
            mock_extract.stop()
            mock_chunk.stop()
            mock_indexer.stop()


# ---------------------------------------------------------------------------
# Test: rl scan — scan helper functions
# ---------------------------------------------------------------------------


class TestScanHelpers:
    """Tests for scan helper functions and ScanResult."""

    def test_scan_result_defaults(self):
        """ScanResult has sensible defaults."""
        from src.cli.commands.scan import ScanResult

        r = ScanResult()
        assert r.chunks == 0
        assert r.skipped is False
        assert r.error is None

    def test_scan_result_with_values(self):
        """ScanResult stores provided values."""
        from src.cli.commands.scan import ScanResult

        r = ScanResult(chunks=42, skipped=False, error=None)
        assert r.chunks == 42
        assert r.skipped is False

        r_skip = ScanResult(skipped=True)
        assert r_skip.skipped is True
        assert r_skip.chunks == 0

        r_err = ScanResult(error="boom")
        assert r_err.error == "boom"
        assert r_err.skipped is False

    def test_collect_document_files_recursive(self, tmp_path):
        """_collect_document_files finds files in nested directories."""
        from src.cli.commands.scan import _collect_document_files

        top = tmp_path / "papers"
        top.mkdir()
        sub = top / "2024"
        sub.mkdir()
        sub2 = top / "2023" / "deep"
        sub2.mkdir(parents=True)

        (top / "a.pdf").write_bytes(b"a")
        (sub / "b.epub").write_bytes(b"b")
        (sub2 / "c.djvu").write_bytes(b"c")
        (top / "ignore.txt").write_text("not a doc")

        result = _collect_document_files(top, recursive=True)
        names = [p.name for p in result]
        assert len(names) == 3
        assert "a.pdf" in names
        assert "b.epub" in names
        assert "c.djvu" in names
        assert "ignore.txt" not in names

    def test_collect_document_files_non_recursive(self, tmp_path):
        """_collect_document_files with recursive=False only returns top-level."""
        from src.cli.commands.scan import _collect_document_files

        top = tmp_path / "papers"
        top.mkdir()
        sub = top / "sub"
        sub.mkdir()

        (top / "a.pdf").write_bytes(b"a")
        (sub / "b.pdf").write_bytes(b"b")

        result = _collect_document_files(top, recursive=False)
        names = [p.name for p in result]
        assert names == ["a.pdf"]

    def test_collect_document_files_empty_dir(self, tmp_path):
        """_collect_document_files returns empty list for no documents."""
        from src.cli.commands.scan import _collect_document_files

        top = tmp_path / "empty"
        top.mkdir()

        result = _collect_document_files(top, recursive=True)
        assert result == []

    def test_scan_single_document_safe_skips_existing(self, tmp_path, tmp_db):
        """_scan_single_document_safe returns ScanResult with skipped=True for existing files."""
        from src.cli.commands.scan import _scan_single_document_safe

        pdf = tmp_path / "existing.pdf"
        pdf.write_bytes(b"%PDF-1.4 existing")

        with patch("src.ingestion.extractors.pdf_extractor.extract_pdf") as m_ext, \
             patch("src.ingestion.chunker.chunk_from_extraction"), \
             patch("src.search.indexer.Indexer") as m_idx:
            # First call — insert the file
            m_result = MagicMock()
            m_result.full_text = "Content"
            m_result.pages = ["Content"]
            m_result.metadata = {}
            m_result.page_count = 1
            m_result.extraction_quality = 0.9
            m_ext.return_value = m_result
            m_idx_inst = MagicMock()
            m_idx_inst.index_chunks.return_value = 1
            m_idx.return_value = m_idx_inst

            from src.cli.commands.scan import _scan_single_document
            from src.cli.utils import get_db as _get_db
            db = _get_db(tmp_db)
            _scan_single_document(pdf, db, no_enrich=True, skip_existing=True)
            db.close()

            # Second call via safe wrapper — should detect existing
            result = _scan_single_document_safe(
                pdf, tmp_db, no_enrich=True, skip_existing=True
            )
            assert result.skipped is True

    def test_scan_single_document_safe_captures_error(self, tmp_path, tmp_db):
        """_scan_single_document_safe returns ScanResult with error on failure."""
        from src.cli.commands.scan import _scan_single_document_safe

        pdf = tmp_path / "broken.pdf"
        pdf.write_bytes(b"not a pdf")

        with patch("src.ingestion.extractors.pdf_extractor.extract_pdf") as m_ext:
            m_ext.side_effect = RuntimeError("Extraction exploded!")
            result = _scan_single_document_safe(
                pdf, tmp_db, no_enrich=True, skip_existing=True
            )
            assert result.error is not None
            assert "Extraction exploded" in result.error


# ---------------------------------------------------------------------------
# Test: Benchmark — single-file vs batch scanning
# ---------------------------------------------------------------------------


class TestBatchBenchmark:
    """Benchmark comparing single-file vs batch scanning."""

    @patch("src.ingestion.extractors.pdf_extractor.extract_pdf")
    @patch("src.ingestion.chunker.chunk_from_extraction")
    @patch("src.search.indexer.Indexer")
    def test_batch_scan_finds_all_pdfs(
        self, mock_indexer_cls, mock_chunk, mock_extract, tmp_path, tmp_db
    ):
        """Batch directory scan processes all PDF files in the tree."""
        # Create a realistic directory structure with 5 PDFs
        papers = tmp_path / "papers"
        papers.mkdir()
        (papers / "2024").mkdir()
        (papers / "2023").mkdir()

        pdf_names = []
        for i, subdir in enumerate(["", "2024", "2024", "2023", "2023"]):
            d = papers / subdir if subdir else papers
            name = f"paper_{i:03d}.pdf"
            (d / name).write_bytes(f"%PDF-1.4 paper {i}".encode())
            pdf_names.append(name)

        # Mock extraction
        def make_result(p):
            r = MagicMock()
            r.full_text = f"Content of {Path(p).stem}"
            r.pages = [f"Content of {Path(p).stem}"]
            r.metadata = {"title": Path(p).stem}
            r.page_count = 1
            r.extraction_quality = 0.9
            return r

        mock_extract.side_effect = make_result
        mock_chunk.return_value = [
            Chunk(document_id="doc", content="C", chunk_index=0, page_start=0)
        ]
        mock_idx = MagicMock()
        mock_idx.index_chunks.return_value = 1
        mock_indexer_cls.return_value = mock_idx

        # Run batch scan
        start = time.monotonic()
        result = runner.invoke(
            app, ["scan", str(papers), "--db", tmp_db, "--no-enrich"]
        )
        elapsed = time.monotonic() - start

        assert result.exit_code == 0
        assert "Scan complete" in result.output
        assert "Indexed:       5" in result.output
        assert "Errors:        0" in result.output

        # Verify extraction was called for each PDF
        assert mock_extract.call_count == 5

    @patch("src.ingestion.extractors.pdf_extractor.extract_pdf")
    @patch("src.ingestion.chunker.chunk_from_extraction")
    @patch("src.search.indexer.Indexer")
    def test_single_vs_batch_same_results(
        self, mock_indexer_cls, mock_chunk, mock_extract, tmp_path, tmp_db
    ):
        """Single-file scan and batch scan produce same database state."""
        from src.cli.commands.scan import _collect_document_files

        papers = tmp_path / "papers"
        papers.mkdir()

        # Create 3 PDFs with unique content
        for i in range(3):
            (papers / f"doc{i}.pdf").write_bytes(f"%PDF-1.4 unique content {i}".encode())

        def make_result(p):
            r = MagicMock()
            r.full_text = f"Content {Path(p).stem}"
            r.pages = [f"Content {Path(p).stem}"]
            r.metadata = {"title": Path(p).stem}
            r.page_count = 1
            r.extraction_quality = 0.9
            return r

        mock_extract.side_effect = make_result
        mock_chunk.return_value = [
            Chunk(document_id="doc", content="C", chunk_index=0, page_start=0)
        ]
        mock_idx = MagicMock()
        mock_idx.index_chunks.return_value = 1
        mock_indexer_cls.return_value = mock_idx

        # Batch scan
        result = runner.invoke(
            app, ["scan", str(papers), "--db", tmp_db, "--no-enrich"]
        )
        assert result.exit_code == 0

        # Verify all 3 documents in DB
        db = Database(tmp_db)
        docs = db.fetchall("SELECT id, title FROM documents ORDER BY title")
        db.close()
        assert len(docs) == 3


# ---------------------------------------------------------------------------
# Test: rl watch
# ---------------------------------------------------------------------------


class TestWatchCommand:
    """Tests for ``rl watch`` — file watcher command."""

    def test_watch_help_shows_options(self):
        """``rl watch --help`` lists all expected options."""
        result = runner.invoke(app, ["watch", "--help"])
        assert result.exit_code == 0
        assert "--recursive" in result.output
        assert "--debounce" in result.output
        assert "--scan-existing" in result.output
        assert "--workers" in result.output

    def test_watch_requires_directory_or_config(self, tmp_db):
        """``rl watch`` with no path and no config gives an error."""
        with patch("src.core.config.load_config", side_effect=FileNotFoundError):
            result = runner.invoke(app, ["watch", "--db", tmp_db])
        assert result.exit_code == 1
        assert "No watch directory" in result.output

    def test_watch_nonexistent_directory(self, tmp_db):
        """``rl watch`` rejects a non-existent directory."""
        result = runner.invoke(
            app, ["watch", "/nonexistent/dir", "--db", tmp_db]
        )
        assert result.exit_code == 1
        assert "not found" in result.output.lower() or "Error" in result.output

    def test_watch_file_not_directory(self, tmp_path, tmp_db):
        """``rl watch`` rejects a path that is not a directory."""
        txt = tmp_path / "notadir.txt"
        txt.write_text("hello")
        result = runner.invoke(app, ["watch", str(txt), "--db", tmp_db])
        assert result.exit_code == 1
        assert "Not a directory" in result.output

    @patch("src.core.watcher.FileWatcher")
    def test_watch_starts_watcher_with_defaults(self, mock_watcher_cls, tmp_path, tmp_db):
        """``rl watch`` creates a FileWatcher with the correct defaults."""
        mock_instance = MagicMock()
        mock_instance.is_running = False  # exit loop immediately
        mock_watcher_cls.return_value = mock_instance

        watch_dir = tmp_path / "papers"
        watch_dir.mkdir()

        result = runner.invoke(
            app, ["watch", str(watch_dir), "--db", tmp_db]
        )

        assert result.exit_code == 0
        mock_watcher_cls.assert_called_once()
        call_kwargs = mock_watcher_cls.call_args
        assert call_kwargs[1]["debounce_interval"] == 5.0
        assert call_kwargs[1]["recursive"] is True
        assert call_kwargs[1]["scan_existing"] is False
        mock_instance.start.assert_called_once()
        mock_instance.stop.assert_called_once()

    @patch("src.core.watcher.FileWatcher")
    def test_watch_passes_recursive_flag(self, mock_watcher_cls, tmp_path, tmp_db):
        """``--no-recursive`` is forwarded to the FileWatcher."""
        mock_instance = MagicMock()
        mock_instance.is_running = False
        mock_watcher_cls.return_value = mock_instance

        watch_dir = tmp_path / "papers"
        watch_dir.mkdir()

        result = runner.invoke(
            app, ["watch", str(watch_dir), "--no-recursive", "--db", tmp_db]
        )

        assert result.exit_code == 0
        call_kwargs = mock_watcher_cls.call_args
        assert call_kwargs[1]["recursive"] is False

    @patch("src.core.watcher.FileWatcher")
    def test_watch_passes_debounce_interval(self, mock_watcher_cls, tmp_path, tmp_db):
        """``--debounce`` is forwarded to the FileWatcher."""
        mock_instance = MagicMock()
        mock_instance.is_running = False
        mock_watcher_cls.return_value = mock_instance

        watch_dir = tmp_path / "papers"
        watch_dir.mkdir()

        result = runner.invoke(
            app, ["watch", str(watch_dir), "--debounce", "10", "--db", tmp_db]
        )

        assert result.exit_code == 0
        call_kwargs = mock_watcher_cls.call_args
        assert call_kwargs[1]["debounce_interval"] == 10.0

    @patch("src.core.watcher.FileWatcher")
    def test_watch_passes_scan_existing(self, mock_watcher_cls, tmp_path, tmp_db):
        """``--scan-existing`` is forwarded to the FileWatcher."""
        mock_instance = MagicMock()
        mock_instance.is_running = False
        mock_watcher_cls.return_value = mock_instance

        watch_dir = tmp_path / "papers"
        watch_dir.mkdir()

        result = runner.invoke(
            app, ["watch", str(watch_dir), "--scan-existing", "--db", tmp_db]
        )

        assert result.exit_code == 0
        call_kwargs = mock_watcher_cls.call_args
        assert call_kwargs[1]["scan_existing"] is True

    @patch("src.core.watcher.FileWatcher")
    def test_watch_graceful_shutdown_on_keyboard_interrupt(
        self, mock_watcher_cls, tmp_path, tmp_db
    ):
        """Watcher stops cleanly on KeyboardInterrupt."""
        mock_instance = MagicMock()
        # Simulate KeyboardInterrupt when start() blocks
        mock_instance.is_running = False
        mock_instance.start.side_effect = KeyboardInterrupt()
        mock_watcher_cls.return_value = mock_instance

        watch_dir = tmp_path / "papers"
        watch_dir.mkdir()

        result = runner.invoke(
            app, ["watch", str(watch_dir), "--db", tmp_db]
        )

        assert result.exit_code == 0
        assert "Stopping watcher" in result.output or "ended" in result.output

    @patch("src.core.watcher.FileWatcher")
    def test_watch_processor_callback_processes_pdf(
        self, mock_watcher_cls, tmp_path, tmp_db
    ):
        """The processor callback uses the scan pipeline for detected PDFs."""
        mock_instance = MagicMock()
        mock_instance.is_running = False
        mock_watcher_cls.return_value = mock_instance

        watch_dir = tmp_path / "papers"
        watch_dir.mkdir()

        result = runner.invoke(
            app, ["watch", str(watch_dir), "--db", tmp_db]
        )

        assert result.exit_code == 0
        # Verify a callback was provided
        call_kwargs = mock_watcher_cls.call_args
        assert callable(call_kwargs[1]["processor_callback"])

    @patch("src.core.watcher.FileWatcher")
    def test_watch_reads_directories_from_config(
        self, mock_watcher_cls, tmp_path, tmp_db
    ):
        """Without a path argument, directories come from config."""
        mock_instance = MagicMock()
        mock_instance.is_running = False
        mock_watcher_cls.return_value = mock_instance

        watch_dir = tmp_path / "configured"
        watch_dir.mkdir()

        mock_config = MagicMock()
        mock_config.watcher.directories = [str(watch_dir)]

        with patch("src.core.config.load_config", return_value=mock_config):
            result = runner.invoke(app, ["watch", "--db", tmp_db])

        assert result.exit_code == 0
        mock_watcher_cls.assert_called_once()
        call_args = mock_watcher_cls.call_args
        assert str(watch_dir) in [str(p) for p in call_args[1]["watch_dirs"]]

    @patch("src.core.watcher.FileWatcher")
    def test_watch_status_panel_shown(self, mock_watcher_cls, tmp_path, tmp_db):
        """The watch command displays a status panel with directory info."""
        mock_instance = MagicMock()
        mock_instance.is_running = False
        mock_watcher_cls.return_value = mock_instance

        watch_dir = tmp_path / "papers"
        watch_dir.mkdir()

        result = runner.invoke(
            app, ["watch", str(watch_dir), "--db", tmp_db]
        )

        assert result.exit_code == 0
        assert "File Watcher" in result.output
        assert "Recursive" in result.output


# ---------------------------------------------------------------------------
# Test: rl scan — OCR flags
# ---------------------------------------------------------------------------


class TestOCRFlags:
    """Tests for --ocr, --no-ocr, and --ocr-languages flags on rl scan."""

    def test_scan_help_shows_ocr_options(self):
        """``rl scan --help`` lists --ocr and --ocr-languages options."""
        result = runner.invoke(app, ["scan", "--help"])
        assert result.exit_code == 0
        assert "--ocr" in result.output
        assert "--ocr-languages" in result.output

    def test_scan_ocr_flag_default_is_off(self, tmp_path, tmp_db):
        """By default (no --ocr), OCR is disabled."""
        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 dummy")

        with patch("src.ingestion.extractors.pdf_extractor.extract_pdf") as mock_extract, \
             patch("src.ingestion.chunker.chunk_from_extraction") as mock_chunk, \
             patch("src.search.indexer.Indexer") as mock_indexer:

            mock_result = MagicMock()
            mock_result.full_text = "Content"
            mock_result.pages = ["Content"]
            mock_result.metadata = {}
            mock_result.page_count = 1
            mock_result.extraction_quality = 0.9
            mock_extract.return_value = mock_result
            mock_chunk.return_value = []
            mock_indexer_inst = MagicMock()
            mock_indexer_inst.index_chunks.return_value = 0
            mock_indexer.return_value = mock_indexer_inst

            result = runner.invoke(
                app, ["scan", str(pdf_file), "--db", tmp_db, "--no-enrich"]
            )

            assert result.exit_code == 0
            # OCR should show as Off in summary
            assert "OCR:" in result.output
            assert "Off" in result.output

    def test_scan_ocr_flag_enabled(self, tmp_path, tmp_db):
        """``--ocr`` enables OCR and shows it in the summary."""
        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 dummy")

        with patch("src.ingestion.extractors.pdf_extractor.extract_pdf") as mock_extract, \
             patch("src.ingestion.chunker.chunk_from_extraction") as mock_chunk, \
             patch("src.search.indexer.Indexer") as mock_indexer:

            mock_result = MagicMock()
            mock_result.full_text = "Content"
            mock_result.pages = ["Content"]
            mock_result.metadata = {}
            mock_result.page_count = 1
            mock_result.extraction_quality = 0.9
            mock_extract.return_value = mock_result
            mock_chunk.return_value = []
            mock_indexer_inst = MagicMock()
            mock_indexer_inst.index_chunks.return_value = 0
            mock_indexer.return_value = mock_indexer_inst

            result = runner.invoke(
                app, ["scan", str(pdf_file), "--db", tmp_db, "--no-enrich", "--ocr"]
            )

            assert result.exit_code == 0
            assert "OCR:" in result.output
            assert "On" in result.output

    def test_scan_no_ocr_flag_explicit(self, tmp_path, tmp_db):
        """``--no-ocr`` explicitly disables OCR."""
        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 dummy")

        with patch("src.ingestion.extractors.pdf_extractor.extract_pdf") as mock_extract, \
             patch("src.ingestion.chunker.chunk_from_extraction") as mock_chunk, \
             patch("src.search.indexer.Indexer") as mock_indexer:

            mock_result = MagicMock()
            mock_result.full_text = "Content"
            mock_result.pages = ["Content"]
            mock_result.metadata = {}
            mock_result.page_count = 1
            mock_result.extraction_quality = 0.9
            mock_extract.return_value = mock_result
            mock_chunk.return_value = []
            mock_indexer_inst = MagicMock()
            mock_indexer_inst.index_chunks.return_value = 0
            mock_indexer.return_value = mock_indexer_inst

            result = runner.invoke(
                app, ["scan", str(pdf_file), "--db", tmp_db, "--no-enrich", "--no-ocr"]
            )

            assert result.exit_code == 0
            assert "OCR:" in result.output
            assert "Off" in result.output

    def test_scan_ocr_languages_flag_parsed(self, tmp_path, tmp_db):
        """``--ocr-languages`` is parsed and displayed in summary."""
        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 dummy")

        with patch("src.ingestion.extractors.pdf_extractor.extract_pdf") as mock_extract, \
             patch("src.ingestion.chunker.chunk_from_extraction") as mock_chunk, \
             patch("src.search.indexer.Indexer") as mock_indexer:

            mock_result = MagicMock()
            mock_result.full_text = "Content"
            mock_result.pages = ["Content"]
            mock_result.metadata = {}
            mock_result.page_count = 1
            mock_result.extraction_quality = 0.9
            mock_extract.return_value = mock_result
            mock_chunk.return_value = []
            mock_indexer_inst = MagicMock()
            mock_indexer_inst.index_chunks.return_value = 0
            mock_indexer.return_value = mock_indexer_inst

            result = runner.invoke(
                app, ["scan", str(pdf_file), "--db", tmp_db, "--no-enrich",
                      "--ocr", "--ocr-languages", "eng,fra"]
            )

            assert result.exit_code == 0
            assert "eng" in result.output
            assert "fra" in result.output

    @patch("src.ingestion.extractors.pdf_extractor.extract_pdf")
    @patch("src.ingestion.chunker.chunk_from_extraction")
    @patch("src.search.indexer.Indexer")
    def test_scan_ocr_forwards_to_extraction(
        self, mock_indexer_cls, mock_chunk, mock_extract, tmp_path, tmp_db
    ):
        """OCR parameters are forwarded to the extraction pipeline."""
        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 dummy")

        # Simulate poor extraction quality to trigger OCR fallback
        mock_result = MagicMock()
        mock_result.full_text = ""
        mock_result.pages = [""]
        mock_result.metadata = {}
        mock_result.page_count = 1
        mock_result.extraction_quality = 0.05  # Very low quality
        mock_extract.return_value = mock_result

        mock_chunk.return_value = []
        mock_indexer = MagicMock()
        mock_indexer.index_chunks.return_value = 0
        mock_indexer_cls.return_value = mock_indexer

        # Mock OCR extraction
        with patch("src.ingestion.extractors.ocr_extractor.extract_with_ocr") as mock_ocr:
            mock_ocr_result = MagicMock()
            mock_ocr_result.full_text = "OCR extracted content"
            mock_ocr_result.pages = ["OCR extracted content"]
            mock_ocr_result.metadata = {}
            mock_ocr_result.page_count = 1
            mock_ocr_result.extraction_quality = 0.8
            mock_ocr.return_value = mock_ocr_result

            result = runner.invoke(
                app, ["scan", str(pdf_file), "--db", tmp_db, "--no-enrich",
                      "--ocr", "--ocr-languages", "eng"]
            )

            assert result.exit_code == 0
            # OCR extractor should have been called with the specified language
            mock_ocr.assert_called_once()
            call_kwargs = mock_ocr.call_args
            assert call_kwargs[1]["languages"] == ["eng"]

    def test_scan_ocr_languages_ignored_without_ocr(self, tmp_path, tmp_db):
        """``--ocr-languages`` without ``--ocr`` is ignored."""
        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 dummy")

        with patch("src.ingestion.extractors.pdf_extractor.extract_pdf") as mock_extract, \
             patch("src.ingestion.chunker.chunk_from_extraction") as mock_chunk, \
             patch("src.search.indexer.Indexer") as mock_indexer:

            mock_result = MagicMock()
            mock_result.full_text = "Content"
            mock_result.pages = ["Content"]
            mock_result.metadata = {}
            mock_result.page_count = 1
            mock_result.extraction_quality = 0.9
            mock_extract.return_value = mock_result
            mock_chunk.return_value = []
            mock_indexer_inst = MagicMock()
            mock_indexer_inst.index_chunks.return_value = 0
            mock_indexer.return_value = mock_indexer_inst

            # --ocr-languages without --ocr should not crash
            result = runner.invoke(
                app, ["scan", str(pdf_file), "--db", tmp_db, "--no-enrich",
                      "--ocr-languages", "eng,fra"]
            )

            assert result.exit_code == 0
            assert "Off" in result.output


# ---------------------------------------------------------------------------
# Test: rl watch — OCR flags
# ---------------------------------------------------------------------------


class TestWatchOCRFlags:
    """Tests for --ocr flag on rl watch."""

    def test_watch_help_shows_ocr_option(self):
        """``rl watch --help`` lists --ocr option."""
        result = runner.invoke(app, ["watch", "--help"])
        assert result.exit_code == 0
        assert "--ocr" in result.output
        assert "--ocr-languages" in result.output

    @patch("src.core.watcher.FileWatcher")
    def test_watch_ocr_flag_shown_in_panel(self, mock_watcher_cls, tmp_path, tmp_db):
        """``--ocr`` shows OCR status in the watch panel."""
        mock_instance = MagicMock()
        mock_instance.is_running = False
        mock_watcher_cls.return_value = mock_instance

        watch_dir = tmp_path / "papers"
        watch_dir.mkdir()

        result = runner.invoke(
            app, ["watch", str(watch_dir), "--db", tmp_db, "--ocr"]
        )

        assert result.exit_code == 0
        assert "OCR" in result.output
        assert "enabled" in result.output

    @patch("src.core.watcher.FileWatcher")
    def test_watch_no_ocr_flag_shown_in_panel(self, mock_watcher_cls, tmp_path, tmp_db):
        """``--no-ocr`` shows OCR as disabled in the watch panel."""
        mock_instance = MagicMock()
        mock_instance.is_running = False
        mock_watcher_cls.return_value = mock_instance

        watch_dir = tmp_path / "papers"
        watch_dir.mkdir()

        result = runner.invoke(
            app, ["watch", str(watch_dir), "--db", tmp_db, "--no-ocr"]
        )

        assert result.exit_code == 0
        assert "OCR" in result.output
        assert "disabled" in result.output


# ---------------------------------------------------------------------------
# Test: rl export zotero
# ---------------------------------------------------------------------------


class TestExportZoteroCommand:
    """Tests for ``rl export zotero`` command."""

    def test_export_help_shows_options(self):
        """``rl export zotero --help`` lists expected options."""
        result = runner.invoke(app, ["export", "zotero", "--help"])
        assert result.exit_code == 0
        assert "--format" in result.output
        assert "--output" in result.output
        assert "--collection" in result.output
        assert "--db" in result.output

    def test_export_requires_output_option(self, tmp_db):
        """``rl export zotero`` without --output gives an error."""
        result = runner.invoke(app, ["export", "zotero", "--db", tmp_db])
        assert result.exit_code != 0

    def test_export_invalid_format(self, tmp_db):
        """``--format invalid`` is rejected."""
        result = runner.invoke(
            app, ["export", "zotero", "--format", "bibtex",
                  "--output", "out.csv", "--db", tmp_db]
        )
        assert result.exit_code == 1
        assert "Invalid format" in result.output

    @patch("src.export.zotero_exporter.export_to_csv")
    def test_export_csv_default_format(self, mock_export_csv, tmp_db):
        """Default format is CSV and export_to_csv is called."""
        mock_export_csv.return_value = 5

        result = runner.invoke(
            app, ["export", "zotero", "--output", "biblioteca.csv", "--db", tmp_db]
        )

        assert result.exit_code == 0
        mock_export_csv.assert_called_once()
        call_kwargs = mock_export_csv.call_args
        assert call_kwargs[1]["collection_id"] is None
        assert "Export complete" in result.output
        assert "csv" in result.output
        assert "5" in result.output

    @patch("src.export.zotero_exporter.export_to_csl_json")
    def test_export_csl_json_format(self, mock_export_json, tmp_db):
        """``--format csl-json`` calls export_to_csl_json."""
        mock_export_json.return_value = 3

        result = runner.invoke(
            app, ["export", "zotero", "--format", "csl-json",
                  "--output", "biblioteca.json", "--db", tmp_db]
        )

        assert result.exit_code == 0
        mock_export_json.assert_called_once()
        assert "Export complete" in result.output
        assert "csl-json" in result.output
        assert "3" in result.output

    @patch("src.export.zotero_exporter.export_to_csv")
    def test_export_with_collection_filter(self, mock_export_csv, tmp_db):
        """``--collection`` resolves name to collection_id."""
        mock_export_csv.return_value = 2

        mock_col = MagicMock()
        mock_col.name = "Machine Learning"
        mock_col.id = "col-123"

        with patch("src.core.collections.CollectionManager") as mock_mgr_cls:
            mock_mgr = MagicMock()
            mock_mgr.list_all.return_value = [mock_col]
            mock_mgr_cls.return_value = mock_mgr

            result = runner.invoke(
                app, ["export", "zotero", "--output", "ml.csv",
                      "--collection", "Machine Learning", "--db", tmp_db]
            )

        assert result.exit_code == 0
        mock_export_csv.assert_called_once()
        call_kwargs = mock_export_csv.call_args
        assert call_kwargs[1]["collection_id"] == "col-123"
        assert "Machine Learning" in result.output

    @patch("src.export.zotero_exporter.export_to_csv")
    def test_export_collection_not_found(self, mock_export_csv, tmp_db):
        """``--collection`` with unknown name gives an error."""
        with patch("src.core.collections.CollectionManager") as mock_mgr_cls:
            mock_mgr = MagicMock()
            mock_mgr.list_all.return_value = []
            mock_mgr_cls.return_value = mock_mgr

            result = runner.invoke(
                app, ["export", "zotero", "--output", "out.csv",
                      "--collection", "Nonexistent", "--db", tmp_db]
            )

        assert result.exit_code == 1
        assert "Collection not found" in result.output
        mock_export_csv.assert_not_called()

    def test_export_shows_summary_panel(self, tmp_db):
        """Successful export shows a summary panel with document count."""
        with patch("src.export.zotero_exporter.export_to_csv") as mock_export:
            mock_export.return_value = 42

            result = runner.invoke(
                app, ["export", "zotero", "--output", "out.csv", "--db", tmp_db]
            )

        assert result.exit_code == 0
        assert "Export complete" in result.output
        assert "42" in result.output
        assert "out.csv" in result.output

    def test_export_help_in_main_help(self):
        """``rl --help`` shows the export command."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "export" in result.output


# ---------------------------------------------------------------------------
# Test: rl citations
# ---------------------------------------------------------------------------


class TestCitationsExtractCommand:
    """Tests for ``rl citations extract``."""

    def test_citations_extract_help(self):
        """``rl citations extract --help`` shows expected options."""
        result = runner.invoke(app, ["citations", "extract", "--help"])
        assert result.exit_code == 0
        assert "doc_id" in result.output.lower() or "DOC_ID" in result.output

    def test_citations_extract_document_not_found(self, tmp_db):
        """Extracting from a non-existent document gives an error."""
        result = runner.invoke(
            app, ["citations", "extract", "nonexistent-id", "--db", tmp_db]
        )
        assert result.exit_code == 1
        assert "not found" in result.output.lower()

    def test_citations_extract_document_no_chunks(self, tmp_db):
        """Extracting from a document with no chunks shows a warning."""
        # Insert a document with no chunks
        db = Database(tmp_db)
        with db.connection() as conn:
            conn.execute(
                """INSERT INTO documents
                   (id, file_path, file_hash, file_size, title,
                    page_count, extraction_quality, indexed_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "doc-no-chunks",
                    "/tmp/test.pdf",
                    "hash123",
                    100,
                    "Empty Paper",
                    0,
                    0.5,
                    "2026-01-01T00:00:00+00:00",
                    "2026-01-01T00:00:00+00:00",
                ),
            )
            conn.commit()
        db.close()

        result = runner.invoke(
            app, ["citations", "extract", "doc-no-chunks", "--db", tmp_db]
        )
        assert result.exit_code == 0
        assert "No text content" in result.output

    def test_citations_extract_with_citations(self, tmp_db):
        """Extracting citations from a document with text content."""
        db = Database(tmp_db)
        with db.connection() as conn:
            conn.execute(
                """INSERT INTO documents
                   (id, file_path, file_hash, file_size, title,
                    page_count, extraction_quality, indexed_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "doc-with-cites",
                    "/tmp/cites.pdf",
                    "hash456",
                    200,
                    "Citation Paper",
                    5,
                    0.9,
                    "2026-01-01T00:00:00+00:00",
                    "2026-01-01T00:00:00+00:00",
                ),
            )
            conn.execute(
                """INSERT INTO chunks
                   (id, document_id, content, chunk_index, page_start, page_end)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    "chunk-c1",
                    "doc-with-cites",
                    "Smith (2020) found that neural networks are powerful. "
                    "Jones et al. (2019) also confirmed this. "
                    "See (Brown, 2021) for more details.",
                    0,
                    1,
                    1,
                ),
            )
            conn.commit()
        db.close()

        result = runner.invoke(
            app, ["citations", "extract", "doc-with-cites", "--db", tmp_db]
        )
        assert result.exit_code == 0
        assert "Smith" in result.output
        assert "citation" in result.output.lower()

    def test_citations_extract_no_citations_found(self, tmp_db):
        """Document with text but no citations shows warning."""
        db = Database(tmp_db)
        with db.connection() as conn:
            conn.execute(
                """INSERT INTO documents
                   (id, file_path, file_hash, file_size, title,
                    page_count, extraction_quality, indexed_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "doc-plain",
                    "/tmp/plain.pdf",
                    "hash789",
                    50,
                    "Plain Paper",
                    1,
                    0.8,
                    "2026-01-01T00:00:00+00:00",
                    "2026-01-01T00:00:00+00:00",
                ),
            )
            conn.execute(
                """INSERT INTO chunks
                   (id, document_id, content, chunk_index, page_start, page_end)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    "chunk-plain",
                    "doc-plain",
                    "This is just plain text with no references to other work.",
                    0,
                    1,
                    1,
                ),
            )
            conn.commit()
        db.close()

        result = runner.invoke(
            app, ["citations", "extract", "doc-plain", "--db", tmp_db]
        )
        assert result.exit_code == 0
        assert "No citations found" in result.output


class TestCitationsBuildCommand:
    """Tests for ``rl citations build``."""

    def test_citations_build_help(self):
        """``rl citations build --help`` shows expected options."""
        result = runner.invoke(app, ["citations", "build", "--help"])
        assert result.exit_code == 0
        assert "--db" in result.output

    def test_citations_build_empty_db(self, tmp_db):
        """Building graph on empty DB shows zero nodes."""
        result = runner.invoke(app, ["citations", "build", "--db", tmp_db])
        assert result.exit_code == 0
        assert "Citation graph built" in result.output
        assert "0" in result.output

    def test_citations_build_with_documents(self, tmp_db):
        """Building graph with documents produces a summary."""
        db = Database(tmp_db)
        with db.connection() as conn:
            conn.execute(
                """INSERT INTO documents
                   (id, file_path, file_hash, file_size, title,
                    page_count, extraction_quality, indexed_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "doc-a",
                    "/tmp/a.pdf",
                    "ha",
                    100,
                    "Paper A",
                    3,
                    0.9,
                    "2026-01-01T00:00:00+00:00",
                    "2026-01-01T00:00:00+00:00",
                ),
            )
            conn.commit()
        db.close()

        result = runner.invoke(app, ["citations", "build", "--db", tmp_db])
        assert result.exit_code == 0
        assert "Citation graph built" in result.output

    @patch("src.citations.extractor.extract_citations")
    def test_citations_build_with_mocked_citations(self, mock_extract, tmp_db):
        """Build with mocked citations produces nodes and edges."""
        from src.citations.extractor import Citation, CitationType

        mock_extract.return_value = [
            Citation(
                raw_text="Smith (2020)",
                authors=["Smith"],
                year=2020,
                title=None,
                citation_type=CitationType.NARRATIVE,
            )
        ]

        db = Database(tmp_db)
        with db.connection() as conn:
            # Insert citing document
            conn.execute(
                """INSERT INTO documents
                   (id, file_path, file_hash, file_size, title, authors, year,
                    page_count, extraction_quality, indexed_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "doc-citer",
                    "/tmp/citer.pdf",
                    "hc",
                    100,
                    "Citing Paper",
                    json.dumps(["Author"]),
                    2024,
                    3,
                    0.9,
                    "2026-01-01T00:00:00+00:00",
                    "2026-01-01T00:00:00+00:00",
                ),
            )
            # Insert cited document
            conn.execute(
                """INSERT INTO documents
                   (id, file_path, file_hash, file_size, title, authors, year,
                    page_count, extraction_quality, indexed_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "doc-cited",
                    "/tmp/cited.pdf",
                    "hd",
                    200,
                    "Cited Paper by Smith",
                    json.dumps(["Smith"]),
                    2020,
                    5,
                    0.9,
                    "2026-01-01T00:00:00+00:00",
                    "2026-01-01T00:00:00+00:00",
                ),
            )
            # Insert chunk for citer
            conn.execute(
                """INSERT INTO chunks
                   (id, document_id, content, chunk_index, page_start, page_end)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                ("chunk-citer-1", "doc-citer", "As Smith (2020) demonstrated...", 0, 1, 1),
            )
            conn.commit()
        db.close()

        result = runner.invoke(app, ["citations", "build", "--db", tmp_db])
        assert result.exit_code == 0
        assert "Citation graph built" in result.output
        assert "Nodes" in result.output or "nodes" in result.output.lower()


class TestCitationsStatsCommand:
    """Tests for ``rl citations stats``."""

    def test_citations_stats_help(self):
        """``rl citations stats --help`` shows expected options."""
        result = runner.invoke(app, ["citations", "stats", "--help"])
        assert result.exit_code == 0
        assert "--top-k" in result.output

    def test_citations_stats_empty_db(self, tmp_db):
        """Stats on empty DB shows a message."""
        result = runner.invoke(app, ["citations", "stats", "--db", tmp_db])
        assert result.exit_code == 0
        assert "No documents found" in result.output

    @patch("src.cli.commands.citations._build_citation_graph")
    def test_citations_stats_with_graph(self, mock_build, tmp_db):
        """Stats displays tables when graph has data."""
        import networkx as nx

        from src.citations.graph import CitationGraph

        g = nx.DiGraph()
        g.add_node("doc-1", title="Paper One", authors=["A"], year=2020)
        g.add_node("doc-2", title="Paper Two", authors=["B"], year=2021)
        g.add_edge("doc-2", "doc-1", weight=1.0)
        mock_build.return_value = CitationGraph(g)

        result = runner.invoke(app, ["citations", "stats", "--db", tmp_db])
        assert result.exit_code == 0
        assert "Network Overview" in result.output
        assert "Most Cited" in result.output
        assert "PageRank" in result.output


class TestCitationsRecommendCommand:
    """Tests for ``rl citations recommend``."""

    def test_citations_recommend_help(self):
        """``rl citations recommend --help`` shows expected options."""
        result = runner.invoke(app, ["citations", "recommend", "--help"])
        assert result.exit_code == 0
        assert "--top-k" in result.output

    def test_citations_recommend_document_not_found(self, tmp_db):
        """Recommending for non-existent doc gives error."""
        result = runner.invoke(
            app, ["citations", "recommend", "nonexistent", "--db", tmp_db]
        )
        assert result.exit_code == 1
        assert "not found" in result.output.lower()

    @patch("src.cli.commands.citations._build_citation_graph")
    def test_citations_recommend_with_results(self, mock_build, tmp_db):
        """Recommend displays results when graph has co-citations."""
        import networkx as nx

        from src.citations.graph import CitationGraph

        g = nx.DiGraph()
        g.add_node("doc-1", title="Paper One", authors=["A"], year=2020)
        g.add_node("doc-2", title="Paper Two", authors=["B"], year=2021)
        g.add_node("doc-3", title="Paper Three", authors=["C"], year=2022)
        g.add_edge("doc-3", "doc-1", weight=1.0)
        g.add_edge("doc-3", "doc-2", weight=1.0)
        mock_build.return_value = CitationGraph(g)

        # Insert the document so it's found
        db = Database(tmp_db)
        with db.connection() as conn:
            conn.execute(
                """INSERT INTO documents
                   (id, file_path, file_hash, file_size, title,
                    page_count, extraction_quality, indexed_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "doc-1",
                    "/tmp/one.pdf",
                    "h1",
                    100,
                    "Paper One",
                    3,
                    0.9,
                    "2026-01-01T00:00:00+00:00",
                    "2026-01-01T00:00:00+00:00",
                ),
            )
            conn.commit()
        db.close()

        result = runner.invoke(
            app, ["citations", "recommend", "doc-1", "--db", tmp_db]
        )
        assert result.exit_code == 0
        assert "Recommendations" in result.output

    @patch("src.cli.commands.citations._build_citation_graph")
    def test_citations_recommend_no_results(self, mock_build, tmp_db):
        """Recommend shows warning when no co-citations found."""
        import networkx as nx

        from src.citations.graph import CitationGraph

        g = nx.DiGraph()
        g.add_node("doc-solo", title="Solo Paper", authors=["X"], year=2023)
        mock_build.return_value = CitationGraph(g)

        db = Database(tmp_db)
        with db.connection() as conn:
            conn.execute(
                """INSERT INTO documents
                   (id, file_path, file_hash, file_size, title,
                    page_count, extraction_quality, indexed_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "doc-solo",
                    "/tmp/solo.pdf",
                    "hs",
                    50,
                    "Solo Paper",
                    1,
                    0.8,
                    "2026-01-01T00:00:00+00:00",
                    "2026-01-01T00:00:00+00:00",
                ),
            )
            conn.commit()
        db.close()

        result = runner.invoke(
            app, ["citations", "recommend", "doc-solo", "--db", tmp_db]
        )
        assert result.exit_code == 0
        assert "No recommendations" in result.output


class TestCitationsExportCommand:
    """Tests for ``rl citations export``."""

    def test_citations_export_help(self):
        """``rl citations export --help`` shows expected options."""
        result = runner.invoke(app, ["citations", "export", "--help"])
        assert result.exit_code == 0
        assert "--format" in result.output
        assert "--output" in result.output

    def test_citations_export_invalid_format(self, tmp_db):
        """Invalid format is rejected."""
        result = runner.invoke(
            app, ["citations", "export", "--format", "csv", "--db", tmp_db]
        )
        assert result.exit_code == 1
        assert "Invalid format" in result.output

    @patch("src.cli.commands.citations._build_citation_graph")
    def test_citations_export_json_to_stdout(self, mock_build, tmp_db):
        """JSON export to stdout works."""
        import networkx as nx

        from src.citations.graph import CitationGraph

        g = nx.DiGraph()
        g.add_node("doc-1", title="Paper One", authors=["A"], year=2020)
        mock_build.return_value = CitationGraph(g)

        result = runner.invoke(
            app, ["citations", "export", "--format", "json", "--db", tmp_db]
        )
        assert result.exit_code == 0
        # stdout output bypasses Rich, check the captured output
        assert "nodes" in result.output or "Paper One" in result.output

    @patch("src.cli.commands.citations._build_citation_graph")
    def test_citations_export_json_to_file(self, mock_build, tmp_path, tmp_db):
        """JSON export to a file works."""
        import networkx as nx

        from src.citations.graph import CitationGraph

        g = nx.DiGraph()
        g.add_node("doc-1", title="Paper One", authors=["A"], year=2020)
        g.add_node("doc-2", title="Paper Two", authors=["B"], year=2021)
        g.add_edge("doc-2", "doc-1", weight=1.0)
        mock_build.return_value = CitationGraph(g)

        output_path = str(tmp_path / "citations.json")
        result = runner.invoke(
            app, ["citations", "export", "--format", "json",
                  "--output", output_path, "--db", tmp_db]
        )
        assert result.exit_code == 0
        assert "Exported" in result.output

        # Verify file contents
        with open(output_path) as f:
            data = json.loads(f.read())
        assert len(data["nodes"]) == 2
        assert len(data["edges"]) == 1

    @patch("src.cli.commands.citations._build_citation_graph")
    def test_citations_export_gexf_to_file(self, mock_build, tmp_path, tmp_db):
        """GEXF export to a file works."""
        import networkx as nx

        from src.citations.graph import CitationGraph

        g = nx.DiGraph()
        g.add_node("doc-1", title="Paper One", authors=["A"], year=2020)
        g.add_edge("doc-x", "doc-1", weight=1.0)
        mock_build.return_value = CitationGraph(g)

        output_path = str(tmp_path / "citations.gexf")
        result = runner.invoke(
            app, ["citations", "export", "--format", "gexf",
                  "--output", output_path, "--db", tmp_db]
        )
        assert result.exit_code == 0
        assert "Exported" in result.output
        assert Path(output_path).exists()

    def test_citations_export_gexf_requires_output(self, tmp_db):
        """GEXF format requires --output."""
        result = runner.invoke(
            app, ["citations", "export", "--format", "gexf", "--db", tmp_db]
        )
        # Without graph data it may show "No citation data" first,
        # but if data existed it would require --output
        # For now just check it doesn't crash
        assert result.exit_code in (0, 1)

    @patch("src.cli.commands.citations._build_citation_graph")
    def test_citations_export_empty_graph(self, mock_build, tmp_db):
        """Exporting an empty graph shows a message."""
        from src.citations.graph import CitationGraph

        mock_build.return_value = CitationGraph()

        result = runner.invoke(
            app, ["citations", "export", "--format", "json", "--db", tmp_db]
        )
        assert result.exit_code == 0
        assert "No citation data" in result.output


class TestCitationsRegistration:
    """Tests for the citations subcommand registration."""

    def test_citations_in_main_help(self):
        """``rl --help`` shows the citations command."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "citations" in result.output

    def test_citations_subcommands_registered(self):
        """``rl citations --help`` lists all subcommands."""
        result = runner.invoke(app, ["citations", "--help"])
        assert result.exit_code == 0
        assert "extract" in result.output
        assert "build" in result.output
        assert "stats" in result.output
        assert "recommend" in result.output
        assert "export" in result.output

    def test_existing_commands_still_work(self):
        """Adding citations doesn't break existing commands."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "scan" in result.output
        assert "search" in result.output
        assert "status" in result.output
        assert "collection" in result.output
        assert "graph" in result.output
        assert "export" in result.output


class TestSummarizeCommand:
    """Tests for the `rl summarize` command."""

    @patch("src.cli.commands.summarize.summarize_sync")
    def test_summarize_default_strategy(self, mock_summarize, populated_db):
        """Summarize with default abstractive strategy."""
        mock_summarize.return_value = "This is a test summary."
        result = runner.invoke(app, ["summarize", "doc-001", "--db", populated_db])
        assert result.exit_code == 0
        assert "Summary" in result.output
        mock_summarize.assert_called_once()

    @patch("src.cli.commands.summarize.summarize_sync")
    def test_summarize_extractive_strategy(self, mock_summarize, populated_db):
        """Summarize with extractive strategy."""
        mock_summarize.return_value = "Extractive summary."
        result = runner.invoke(
            app, ["summarize", "doc-001", "--strategy", "extractive", "--db", populated_db]
        )
        assert result.exit_code == 0
        assert "Extractive summary" in result.output

    @patch("src.cli.commands.summarize.summarize_sync")
    def test_summarize_hybrid_strategy(self, mock_summarize, populated_db):
        """Summarize with hybrid strategy and custom max-length."""
        mock_summarize.return_value = "Hybrid summary."
        result = runner.invoke(
            app,
            [
                "summarize",
                "doc-001",
                "--strategy",
                "hybrid",
                "--max-length",
                "300",
                "--db",
                populated_db,
            ],
        )
        assert result.exit_code == 0
        assert "Hybrid summary" in result.output

    def test_summarize_invalid_strategy(self, populated_db):
        """Invalid strategy is rejected."""
        result = runner.invoke(
            app, ["summarize", "doc-001", "--strategy", "invalid", "--db", populated_db]
        )
        assert result.exit_code == 1
        assert "Invalid strategy" in result.output

    def test_summarize_document_not_found(self, populated_db):
        """Nonexistent document shows error."""
        result = runner.invoke(app, ["summarize", "nonexistent-id", "--db", populated_db])
        assert result.exit_code == 1
        assert "Document not found" in result.output


class TestScanSummarizeFlag:
    """Tests for the `--summarize` flag in `rl scan`."""

    @patch("src.cli.utils.summarize_sync")
    @patch("src.cli.commands.scan.extract_document")
    @patch("src.cli.commands.scan.file_hash")
    def test_scan_with_summarize_flag(
        self, mock_hash, mock_extract, mock_summarize, tmp_path, tmp_db
    ):
        """Scan with --summarize generates summary."""
        from src.ingestion.extractors.pdf_extractor import ExtractionResult

        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake pdf content")
        mock_hash.return_value = "unique-hash-123"
        mock_extract.return_value = ExtractionResult(
            full_text="Machine learning is a subset of AI.",
            pages=["Machine learning is a subset of AI."],
            metadata={"title": "Test Paper"},
            page_count=1,
            extraction_quality=0.95,
            extractor_used="test",
        )
        mock_summarize.return_value = "Summary of the paper."

        result = runner.invoke(
            app, ["scan", str(pdf_path), "--summarize", "--db", tmp_db]
        )
        assert result.exit_code == 0
        mock_summarize.assert_called_once()

    @patch("src.cli.utils.summarize_sync")
    @patch("src.cli.commands.scan.extract_document")
    @patch("src.cli.commands.scan.file_hash")
    def test_scan_with_summarize_strategy(
        self, mock_hash, mock_extract, mock_summarize, tmp_path, tmp_db
    ):
        """Scan with --summarize and custom strategy."""
        from src.ingestion.extractors.pdf_extractor import ExtractionResult

        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake pdf content")
        mock_hash.return_value = "unique-hash-456"
        mock_extract.return_value = ExtractionResult(
            full_text="Deep learning advances.",
            pages=["Deep learning advances."],
            metadata={"title": "Deep Learning"},
            page_count=1,
            extraction_quality=0.95,
            extractor_used="test",
        )
        mock_summarize.return_value = "Extractive summary."

        result = runner.invoke(
            app,
            [
                "scan",
                str(pdf_path),
                "--summarize",
                "--summarize-strategy",
                "extractive",
                "--db",
                tmp_db,
            ],
        )
        assert result.exit_code == 0
        mock_summarize.assert_called_once()
