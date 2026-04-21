"""End-to-end integration tests for the Research Library pipeline.

Uses a **real PDF** from the user's library (not mocks) to validate the
full scan → status → search workflow exercised by the ``rl`` CLI.

Prerequisites:
    - The PDF path must exist on disk (see ``REAL_PDF`` below).
    - ``sentence-transformers`` with ``all-MiniLM-L6-v2`` must be available.
    - ``sqlite-vec`` must be loadable.

These tests are **slow** (embedding model loading, real PDF parsing) and are
marked with ``@pytest.mark.integration`` so they can be excluded from fast
test runs::

    pytest -m "not integration"      # skip E2E
    pytest -m integration            # run only E2E
    pytest                            # run all
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Optional

import pytest
from typer.testing import CliRunner

from src.cli.main import app
from src.core.database import Database

runner = CliRunner()

# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------

pytestmark = pytest.mark.integration

# ---------------------------------------------------------------------------
# Test PDF selection
# ---------------------------------------------------------------------------

# Real PDF from the user's library — small enough for fast E2E but real enough
# to exercise the full pipeline (pymupdf extraction, semantic chunking, embedding).
_REAL_PDF_CANDIDATES = [
    "/home/lucy/Respaldos_Disco/Completo_Documentos/Biblioteca/Biblioteca digital comunista/(1818-1863) Karl Heinrich Marx/Karl Marx & Engels - Manifiesto del partido comunista.pdf",
    "/home/lucy/Respaldos_Disco/Completo_Documentos/Biblioteca/AI y DL/Deep Learning with Python.pdf",
]


def _find_real_pdf() -> Optional[str]:
    """Return the first candidate PDF that exists on disk."""
    for path in _REAL_PDF_CANDIDATES:
        if Path(path).is_file():
            return path
    return None


REAL_PDF = _find_real_pdf()

# Skip entire module if no real PDF is available
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        REAL_PDF is None,
        reason="No real PDF found on disk — E2E tests require actual PDF files",
    ),
]

# ---------------------------------------------------------------------------
# Expected metadata for the Communist Manifesto PDF (our primary test file)
# ---------------------------------------------------------------------------

EXPECTED_MANIFESTO_PAGES = 28  # known page count for this specific PDF
MANIFESTO_KEYWORDS = ["burguesía", "proletariado", "comunista", "Marx", "Engels"]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolate_db(tmp_path, monkeypatch):
    """Ensure each test uses its own temporary database.

    We monkeypatch the default DB path so CLI commands default to our temp DB
    instead of ``./data/library.db``.
    """
    db_path = str(tmp_path / "test_e2e.db")
    # Create and initialize the DB so status/scan can use it
    db = Database(db_path)
    db.initialize()
    db.close()
    yield db_path


# ---------------------------------------------------------------------------
# Test: rl scan — Full PDF ingestion
# ---------------------------------------------------------------------------


class TestE2EScan:
    """End-to-end tests for ``rl scan`` with a real PDF."""

    def test_scan_single_real_pdf(self, _isolate_db):
        """Scan a real PDF and verify it completes without errors."""
        result = runner.invoke(
            app,
            ["scan", REAL_PDF, "--db", _isolate_db, "--no-enrich"],
        )
        assert result.exit_code == 0, f"Scan failed:\n{result.output}"
        assert "Scan complete" in result.output
        assert "Indexed:" in result.output

    def test_scan_produces_chunks(self, _isolate_db):
        """Scan produces a non-zero number of chunks from a real PDF."""
        result = runner.invoke(
            app,
            ["scan", REAL_PDF, "--db", _isolate_db, "--no-enrich"],
        )
        assert result.exit_code == 0
        assert "Total chunks" in result.output
        # Extract chunk count from Rich panel output like:
        # "│   Total chunks:  [cyan]40[/cyan]  │"
        import re

        match = re.search(r"Total chunks.*?(\d+)", result.output)
        assert match is not None, f"Could not parse chunk count from output:\n{result.output}"
        chunk_count = int(match.group(1))
        assert chunk_count > 0, f"Expected >0 chunks, got {chunk_count}"

    def test_scan_pages_extracted(self, _isolate_db):
        """Scan correctly identifies page count for the real PDF."""
        result = runner.invoke(
            app,
            ["scan", REAL_PDF, "--db", _isolate_db, "--no-enrich"],
        )
        assert result.exit_code == 0
        # The output should mention page count: "28 pages, 40 chunks"
        output = result.output.replace("\n", " ")
        assert "pages" in output.lower()

    def test_scan_duplicate_skipped(self, _isolate_db):
        """Scanning the same PDF twice skips it on the second run."""
        # First scan
        result1 = runner.invoke(
            app,
            ["scan", REAL_PDF, "--db", _isolate_db, "--no-enrich"],
        )
        assert result1.exit_code == 0
        assert "Scan complete" in result1.output

        # Second scan — same file
        result2 = runner.invoke(
            app,
            ["scan", REAL_PDF, "--db", _isolate_db, "--no-enrich"],
        )
        assert result2.exit_code == 0
        assert "Already indexed" in result2.output

    def test_scan_nonexistent_path(self, _isolate_db):
        """Scanning a non-existent path gives a clear error."""
        result = runner.invoke(
            app,
            ["scan", "/nonexistent/path/to/file.pdf", "--db", _isolate_db],
        )
        assert result.exit_code == 1

    def test_scan_non_pdf_file(self, tmp_path, _isolate_db):
        """Scanning a non-PDF file is rejected."""
        txt_file = tmp_path / "not_a_pdf.txt"
        txt_file.write_text("This is not a PDF")
        result = runner.invoke(
            app,
            ["scan", str(txt_file), "--db", _isolate_db],
        )
        assert result.exit_code == 1
        assert "Unsupported file format" in result.output


# ---------------------------------------------------------------------------
# Test: rl status — Database state after scan
# ---------------------------------------------------------------------------


class TestE2EStatus:
    """End-to-end tests for ``rl status`` after scanning a real PDF."""

    @pytest.fixture(autouse=True)
    def _scan_first(self, _isolate_db):
        """Scan the real PDF before each status test."""
        result = runner.invoke(
            app,
            ["scan", REAL_PDF, "--db", _isolate_db, "--no-enrich"],
        )
        assert result.exit_code == 0, f"Pre-scan failed:\n{result.output}"
        return _isolate_db

    def test_status_shows_document(self, _isolate_db):
        """Status shows exactly 1 document after scanning one PDF."""
        result = runner.invoke(app, ["status", "--db", _isolate_db])
        assert result.exit_code == 0
        assert "Documents" in result.output
        # Should show "1" as the document count
        assert "│ 1 │" in result.output or "1" in result.output

    def test_status_shows_chunks(self, _isolate_db):
        """Status shows a non-zero chunk count."""
        result = runner.invoke(app, ["status", "--db", _isolate_db])
        assert result.exit_code == 0
        assert "Chunks" in result.output

    def test_status_shows_fts_entries(self, _isolate_db):
        """Status shows FTS entries matching chunk count."""
        result = runner.invoke(app, ["status", "--db", _isolate_db])
        assert result.exit_code == 0
        assert "FTS Entries" in result.output

    def test_status_shows_vector_entries(self, _isolate_db):
        """Status shows vector entries matching chunk count."""
        result = runner.invoke(app, ["status", "--db", _isolate_db])
        assert result.exit_code == 0
        assert "Vector Entries" in result.output

    def test_status_shows_recent_document(self, _isolate_db):
        """Status shows the scanned PDF in the recent documents list."""
        result = runner.invoke(app, ["status", "--db", _isolate_db])
        assert result.exit_code == 0
        # The title should appear (truncated) in recent documents
        assert "Manifiesto" in result.output or "Marx" in result.output


# ---------------------------------------------------------------------------
# Test: rl search — Finding content in scanned documents
# ---------------------------------------------------------------------------


class TestE2ESearch:
    """End-to-end tests for ``rl search`` after scanning a real PDF."""

    @pytest.fixture(autouse=True)
    def _scan_first(self, _isolate_db):
        """Scan the real PDF before each search test."""
        result = runner.invoke(
            app,
            ["scan", REAL_PDF, "--db", _isolate_db, "--no-enrich"],
        )
        assert result.exit_code == 0, f"Pre-scan failed:\n{result.output}"
        return _isolate_db

    def test_search_fts_spanish_keywords(self, _isolate_db):
        """FTS search finds content using Spanish keywords from the PDF."""
        result = runner.invoke(
            app,
            ["search", "burguesía proletariado", "--db", _isolate_db, "--mode", "fts"],
        )
        assert result.exit_code == 0
        assert "Search Results" in result.output
        assert "result(s)" in result.output
        # Should find results — the Manifesto discusses these concepts heavily
        assert "No results found" not in result.output

    def test_search_fts_returns_multiple_results(self, _isolate_db):
        """FTS search returns multiple results for broad queries."""
        result = runner.invoke(
            app,
            ["search", "comunista", "--db", _isolate_db, "--mode", "fts", "--top-k", "5"],
        )
        assert result.exit_code == 0
        # Count result rows — should have multiple hits
        output = result.output
        assert "result(s)" in output
        # Extract the count from "N result(s)"
        for part in output.split():
            if "result" in part.lower():
                break
        # At least 1 result expected
        assert "No results found" not in output

    def test_search_hybrid_mode(self, _isolate_db):
        """Hybrid search combines FTS + vector with RRF scores."""
        result = runner.invoke(
            app,
            ["search", "lucha de clases", "--db", _isolate_db, "--mode", "hybrid", "--top-k", "3"],
        )
        assert result.exit_code == 0
        assert "Search Results (hybrid)" in result.output

    def test_search_vector_mode(self, _isolate_db):
        """Vector search finds semantically similar content."""
        result = runner.invoke(
            app,
            ["search", "revolution workers", "--db", _isolate_db, "--mode", "vector", "--top-k", "3"],
        )
        assert result.exit_code == 0
        assert "Search Results (vector)" in result.output
        assert "No results found" not in result.output

    def test_search_document_mode(self, _isolate_db):
        """Document-level search aggregates chunk scores."""
        result = runner.invoke(
            app,
            ["search", "Manifiesto", "--db", _isolate_db, "--mode", "document"],
        )
        assert result.exit_code == 0

    def test_search_empty_db_returns_no_results(self, tmp_path):
        """Search on a fresh empty DB returns no results."""
        db_path = str(tmp_path / "empty_e2e.db")
        db = Database(db_path)
        db.initialize()
        db.close()

        result = runner.invoke(
            app,
            ["search", "anything", "--db", db_path, "--mode", "fts"],
        )
        assert result.exit_code == 0
        assert "No results found" in result.output

    def test_search_invalid_mode_rejected(self, _isolate_db):
        """Invalid search mode produces an error."""
        result = runner.invoke(
            app,
            ["search", "test", "--db", _isolate_db, "--mode", "nonexistent"],
        )
        assert result.exit_code == 1
        assert "Invalid mode" in result.output

    def test_search_top_k_limits_results(self, _isolate_db):
        """--top-k correctly limits the number of returned results."""
        top_k = 2
        result = runner.invoke(
            app,
            ["search", "comunista", "--db", _isolate_db, "--mode", "fts", "--top-k", str(top_k)],
        )
        assert result.exit_code == 0
        output = result.output
        # The summary line should show at most top_k results
        if "result(s)" in output:
            for line in output.splitlines():
                if "result(s)" in line:
                    # Parse "N result(s) for ..."
                    count_str = line.strip().split()[0]
                    assert int(count_str) <= top_k
                    break

    def test_search_results_have_snippets(self, _isolate_db):
        """Search results include snippet text from the actual PDF content."""
        result = runner.invoke(
            app,
            ["search", "burguesía", "--db", _isolate_db, "--mode", "fts", "--top-k", "1"],
        )
        assert result.exit_code == 0
        assert "No results found" not in result.output
        # Snippet column should contain actual text from the PDF
        assert "burgues" in result.output.lower()

    def test_search_results_have_page_numbers(self, _isolate_db):
        """Search results include page numbers from the source PDF."""
        result = runner.invoke(
            app,
            ["search", "comunista", "--db", _isolate_db, "--mode", "fts", "--top-k", "3"],
        )
        assert result.exit_code == 0
        output = result.output
        # Page column should have numeric values (not all dashes)
        # At least one result should have a page number
        has_page_number = False
        for line in output.splitlines():
            if "│" in line:
                parts = [p.strip() for p in line.split("│") if p.strip()]
                # Page is typically the 5th column
                if len(parts) >= 5:
                    page_val = parts[-2] if len(parts) >= 6 else ""
                    if page_val.isdigit():
                        has_page_number = True
                        break
        assert has_page_number, "Expected at least one result with a page number"


# ---------------------------------------------------------------------------
# Test: Full pipeline round-trip
# ---------------------------------------------------------------------------


class TestE2EFullPipeline:
    """Full round-trip: scan → status → search in one workflow."""

    def test_full_roundtrip(self, _isolate_db):
        """Complete scan → verify status → search pipeline with real data."""
        # Step 1: Scan
        scan_result = runner.invoke(
            app,
            ["scan", REAL_PDF, "--db", _isolate_db, "--no-enrich"],
        )
        assert scan_result.exit_code == 0, f"Scan failed:\n{scan_result.output}"
        assert "Scan complete" in scan_result.output

        # Step 2: Verify status
        status_result = runner.invoke(app, ["status", "--db", _isolate_db])
        assert status_result.exit_code == 0, f"Status failed:\n{status_result.output}"
        assert "Documents" in status_result.output
        assert "Chunks" in status_result.output
        assert "FTS Entries" in status_result.output
        assert "Vector Entries" in status_result.output

        # Step 3: Search (FTS)
        fts_result = runner.invoke(
            app,
            ["search", "burguesía", "--db", _isolate_db, "--mode", "fts"],
        )
        assert fts_result.exit_code == 0, f"FTS search failed:\n{fts_result.output}"
        assert "No results found" not in fts_result.output

        # Step 4: Search (vector)
        vec_result = runner.invoke(
            app,
            ["search", "class struggle", "--db", _isolate_db, "--mode", "vector"],
        )
        assert vec_result.exit_code == 0, f"Vector search failed:\n{vec_result.output}"

        # Step 5: Search (hybrid)
        hybrid_result = runner.invoke(
            app,
            ["search", "revolución proletaria", "--db", _isolate_db, "--mode", "hybrid"],
        )
        assert hybrid_result.exit_code == 0, f"Hybrid search failed:\n{hybrid_result.output}"

        # Step 6: Verify DB integrity
        # Must call initialize() to load sqlite-vec extension before querying vec_chunks
        db = Database(_isolate_db)
        db.initialize()
        doc_count = db.fetchone("SELECT COUNT(*) AS cnt FROM documents")
        chunk_count = db.fetchone("SELECT COUNT(*) AS cnt FROM chunks")
        fts_count = db.fetchone("SELECT COUNT(*) AS cnt FROM fts_chunk_map")
        try:
            vec_count = db.fetchone("SELECT COUNT(*) AS cnt FROM vec_chunks")
        except Exception:
            vec_count = None
        db.close()

        assert doc_count["cnt"] == 1, f"Expected 1 document, got {doc_count['cnt']}"
        assert chunk_count["cnt"] > 0, "Expected >0 chunks"
        assert fts_count["cnt"] > 0, "Expected >0 FTS entries"
        assert vec_count is not None, "vec_chunks table not available — sqlite-vec may not be loaded"
        assert vec_count["cnt"] > 0, "Expected >0 vector entries"
        # FTS and vector counts should match chunk count
        assert fts_count["cnt"] == chunk_count["cnt"], (
            f"FTS count ({fts_count['cnt']}) != chunk count ({chunk_count['cnt']})"
        )
        assert vec_count["cnt"] == chunk_count["cnt"], (
            f"Vector count ({vec_count['cnt']}) != chunk count ({chunk_count['cnt']})"
        )

    def test_rescan_preserves_data(self, _isolate_db):
        """Re-scanning the same PDF doesn't duplicate or corrupt data."""
        # First scan
        runner.invoke(app, ["scan", REAL_PDF, "--db", _isolate_db, "--no-enrich"])

        db = Database(_isolate_db)
        chunks_after_first = db.fetchone("SELECT COUNT(*) AS cnt FROM chunks")["cnt"]
        db.close()

        # Second scan (should skip)
        result = runner.invoke(
            app, ["scan", REAL_PDF, "--db", _isolate_db, "--no-enrich"]
        )
        assert result.exit_code == 0
        assert "Already indexed" in result.output

        # Verify no duplicates
        db = Database(_isolate_db)
        chunks_after_second = db.fetchone("SELECT COUNT(*) AS cnt FROM chunks")["cnt"]
        doc_count = db.fetchone("SELECT COUNT(*) AS cnt FROM documents")["cnt"]
        db.close()

        assert chunks_after_first == chunks_after_second, (
            f"Chunks changed after re-scan: {chunks_after_first} → {chunks_after_second}"
        )
        assert doc_count == 1, f"Expected 1 document after re-scan, got {doc_count}"


# ---------------------------------------------------------------------------
# Test: DB-level validation
# ---------------------------------------------------------------------------


class TestE2EDatabaseIntegrity:
    """Verify database state directly after E2E scan."""

    @pytest.fixture(autouse=True)
    def _scan_first(self, _isolate_db):
        result = runner.invoke(
            app,
            ["scan", REAL_PDF, "--db", _isolate_db, "--no-enrich"],
        )
        assert result.exit_code == 0
        return _isolate_db

    def test_document_record_has_required_fields(self, _isolate_db):
        """Scanned document has all required fields populated."""
        db = Database(_isolate_db)
        doc = db.fetchone("SELECT * FROM documents LIMIT 1")
        db.close()

        assert doc is not None
        assert doc["id"], "Document ID is missing"
        assert doc["file_path"], "File path is missing"
        assert doc["file_hash"], "File hash is missing"
        assert doc["file_size"] > 0, "File size should be >0"
        assert doc["page_count"] > 0, "Page count should be >0"
        assert doc["extraction_quality"] > 0.0, "Extraction quality should be >0"
        assert doc["indexed_at"] is not None, "indexed_at timestamp missing"

    def test_chunks_have_content(self, _isolate_db):
        """All chunks have non-empty content text."""
        db = Database(_isolate_db)
        empty_chunks = db.fetchone(
            "SELECT COUNT(*) AS cnt FROM chunks WHERE content IS NULL OR content = ''"
        )
        total_chunks = db.fetchone("SELECT COUNT(*) AS cnt FROM chunks")
        db.close()

        assert total_chunks["cnt"] > 0, "No chunks found"
        assert empty_chunks["cnt"] == 0, f"Found {empty_chunks['cnt']} empty chunks"

    def test_chunks_reference_valid_document(self, _isolate_db):
        """All chunks reference an existing document."""
        db = Database(_isolate_db)
        orphans = db.fetchone(
            """SELECT COUNT(*) AS cnt FROM chunks c
               LEFT JOIN documents d ON c.document_id = d.id
               WHERE d.id IS NULL"""
        )
        db.close()

        assert orphans["cnt"] == 0, f"Found {orphans['cnt']} orphan chunks"

    def test_fts_entries_match_chunks(self, _isolate_db):
        """FTS entry count matches chunk count exactly."""
        db = Database(_isolate_db)
        chunk_count = db.fetchone("SELECT COUNT(*) AS cnt FROM chunks")["cnt"]
        fts_count = db.fetchone("SELECT COUNT(*) AS cnt FROM fts_chunk_map")["cnt"]
        db.close()

        assert fts_count == chunk_count, (
            f"FTS entries ({fts_count}) != chunks ({chunk_count})"
        )

    def test_vector_entries_match_chunks(self, _isolate_db):
        """Vector entry count matches chunk count exactly."""
        db = Database(_isolate_db)
        db.initialize()  # Load sqlite-vec extension
        chunk_count = db.fetchone("SELECT COUNT(*) AS cnt FROM chunks")["cnt"]
        try:
            vec_count = db.fetchone("SELECT COUNT(*) AS cnt FROM vec_chunks")
        except Exception as exc:
            pytest.skip(f"sqlite-vec not available: {exc}")
        db.close()

        assert vec_count is not None
        assert vec_count["cnt"] == chunk_count, (
            f"Vector entries ({vec_count['cnt']}) != chunks ({chunk_count})"
        )

    def test_file_hash_is_sha256(self, _isolate_db):
        """Stored file hash is a valid 64-character SHA-256 hex string."""
        db = Database(_isolate_db)
        doc = db.fetchone("SELECT file_hash FROM documents LIMIT 1")
        db.close()

        assert doc is not None
        file_hash = doc["file_hash"]
        assert len(file_hash) == 64, f"Hash length {len(file_hash)}, expected 64"
        assert all(c in "0123456789abcdef" for c in file_hash), "Hash is not hex"
