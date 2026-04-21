"""End-to-end integration tests for Phase 5: Collections + Reading Tracker.

Validates the full workflow exercised by the ``rl`` CLI:

    1. Create a collection ("Favorites")
    2. Scan a real PDF with ``rl scan``
    3. Add the scanned document to the collection
    4. Mark document as "reading" → verify ``rl reading-list``
    5. Verify ``rl collection show`` reflects the added document
    6. Change status to "read" with rating → verify ``rl reading-stats``
    7. Filter search with ``--status reading``

Prerequisites:
    - A real PDF on disk (see ``REAL_PDF`` below).
    - ``sentence-transformers`` + ``all-MiniLM-L6-v2`` available.
    - ``sqlite-vec`` loadable.

These tests are **slow** and marked with ``@pytest.mark.integration``::

    pytest -m "not integration"      # skip E2E
    pytest -m integration            # run only E2E
    pytest tests/integration/test_fase5.py  # run just this file
"""

from __future__ import annotations

import re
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
# Test PDF selection (same pattern as test_e2e.py)
# ---------------------------------------------------------------------------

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
        reason="No real PDF found on disk — Fase 5 E2E tests require actual PDF files",
    ),
]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolate_db(tmp_path, monkeypatch):
    """Ensure each test uses its own temporary database."""
    db_path = str(tmp_path / "test_fase5.db")
    db = Database(db_path)
    db.initialize()
    db.close()
    yield db_path


def _extract_document_id(db_path: str) -> str:
    """Extract the first document UUID from the database."""
    db = Database(db_path)
    row = db.fetchone("SELECT id FROM documents LIMIT 1")
    db.close()
    assert row is not None, "No documents found in database"
    return row["id"]


def _extract_collection_id(output: str) -> str:
    """Extract a collection UUID from CLI output.

    Looks for a line like ``ID:          <uuid>`` in the output panel.
    """
    match = re.search(r"ID:\s*([0-9a-f-]{36})", output)
    assert match is not None, f"Could not extract collection ID from output:\n{output}"
    return match.group(1)


# ---------------------------------------------------------------------------
# Test: Collection CRUD + Reading Tracker workflow
# ---------------------------------------------------------------------------


class TestFase5CollectionsWorkflow:
    """End-to-end tests for ``rl collection`` commands with real data."""

    @pytest.fixture(autouse=True)
    def _scan_pdf(self, _isolate_db):
        """Scan the real PDF before each test."""
        result = runner.invoke(
            app,
            ["scan", REAL_PDF, "--db", _isolate_db, "--no-enrich"],
        )
        assert result.exit_code == 0, f"Pre-scan failed:\n{result.output}"
        return _isolate_db

    def test_collection_create(self, _isolate_db):
        """Create a collection named 'Favorites' and verify output."""
        result = runner.invoke(
            app,
            ["collection", "create", "Favorites", "--db", _isolate_db],
        )
        assert result.exit_code == 0, f"collection create failed:\n{result.output}"
        assert "Created collection" in result.output
        assert "Favorites" in result.output
        # ID should be present (UUID format)
        assert re.search(r"[0-9a-f-]{36}", result.output) is not None

    def test_collection_list_shows_created(self, _isolate_db):
        """After creating a collection, 'collection list' displays it."""
        # Create
        runner.invoke(
            app,
            ["collection", "create", "Favorites", "--db", _isolate_db],
        )
        # List
        result = runner.invoke(
            app,
            ["collection", "list", "--db", _isolate_db],
        )
        assert result.exit_code == 0, f"collection list failed:\n{result.output}"
        assert "Favorites" in result.output
        # Should have a Docs column showing 0 initially
        assert "0" in result.output

    def test_collection_add_document(self, _isolate_db):
        """Add a scanned document to the Favorites collection."""
        # Create collection
        create_result = runner.invoke(
            app,
            ["collection", "create", "Favorites", "--db", _isolate_db],
        )
        assert create_result.exit_code == 0
        collection_id = _extract_collection_id(create_result.output)

        # Get the document ID from DB
        doc_id = _extract_document_id(_isolate_db)

        # Add document to collection
        result = runner.invoke(
            app,
            ["collection", "add", collection_id, doc_id, "--db", _isolate_db],
        )
        assert result.exit_code == 0, f"collection add failed:\n{result.output}"
        assert "Added document" in result.output
        assert "1 doc(s) total" in result.output

    def test_collection_show_with_documents(self, _isolate_db):
        """'collection show' displays the collection with its documents."""
        # Create + add
        create_result = runner.invoke(
            app,
            ["collection", "create", "Favorites", "--db", _isolate_db],
        )
        collection_id = _extract_collection_id(create_result.output)
        doc_id = _extract_document_id(_isolate_db)
        runner.invoke(
            app,
            ["collection", "add", collection_id, doc_id, "--db", _isolate_db],
        )

        # Show
        result = runner.invoke(
            app,
            ["collection", "show", collection_id, "--db", _isolate_db],
        )
        assert result.exit_code == 0, f"collection show failed:\n{result.output}"
        assert "Favorites" in result.output
        assert "Documents:   1" in result.output
        # Document UUID should appear in the documents table
        assert doc_id[:8] in result.output

    def test_collection_remove_document(self, _isolate_db):
        """Remove a document from a collection and verify count drops."""
        # Create + add
        create_result = runner.invoke(
            app,
            ["collection", "create", "Favorites", "--db", _isolate_db],
        )
        collection_id = _extract_collection_id(create_result.output)
        doc_id = _extract_document_id(_isolate_db)
        runner.invoke(
            app,
            ["collection", "add", collection_id, doc_id, "--db", _isolate_db],
        )

        # Remove
        result = runner.invoke(
            app,
            ["collection", "remove", collection_id, doc_id, "--db", _isolate_db],
        )
        assert result.exit_code == 0, f"collection remove failed:\n{result.output}"
        assert "Removed document" in result.output
        assert "0 doc(s) remaining" in result.output

    def test_collection_delete(self, _isolate_db):
        """Delete a collection and verify it no longer appears in list."""
        # Create
        create_result = runner.invoke(
            app,
            ["collection", "create", "Favorites", "--db", _isolate_db],
        )
        collection_id = _extract_collection_id(create_result.output)

        # Delete
        result = runner.invoke(
            app,
            ["collection", "delete", collection_id, "--db", _isolate_db],
        )
        assert result.exit_code == 0, f"collection delete failed:\n{result.output}"
        assert "Deleted collection" in result.output

        # Verify gone from list
        list_result = runner.invoke(
            app,
            ["collection", "list", "--db", _isolate_db],
        )
        assert list_result.exit_code == 0
        assert "No collections found" in list_result.output

    def test_collection_duplicate_name_rejected(self, _isolate_db):
        """Creating two collections with the same name is rejected."""
        # First create
        result1 = runner.invoke(
            app,
            ["collection", "create", "Favorites", "--db", _isolate_db],
        )
        assert result1.exit_code == 0

        # Second create (same name) should fail
        result2 = runner.invoke(
            app,
            ["collection", "create", "Favorites", "--db", _isolate_db],
        )
        assert result2.exit_code == 1
        assert "already exists" in result2.output


class TestFase5ReadingTracker:
    """End-to-end tests for ``rl mark-reading``, ``rl reading-list``, ``rl reading-stats``."""

    @pytest.fixture(autouse=True)
    def _scan_pdf(self, _isolate_db):
        """Scan the real PDF before each test."""
        result = runner.invoke(
            app,
            ["scan", REAL_PDF, "--db", _isolate_db, "--no-enrich"],
        )
        assert result.exit_code == 0, f"Pre-scan failed:\n{result.output}"
        return _isolate_db

    def test_mark_reading(self, _isolate_db):
        """Mark a document as 'reading' and verify output."""
        doc_id = _extract_document_id(_isolate_db)
        result = runner.invoke(
            app,
            ["mark-reading", doc_id, "--notes", "On chapter 3", "--db", _isolate_db],
        )
        assert result.exit_code == 0, f"mark-reading failed:\n{result.output}"
        assert "reading" in result.output.lower()

    def test_reading_list_shows_reading_doc(self, _isolate_db):
        """After marking as reading, 'reading-list' shows the document."""
        doc_id = _extract_document_id(_isolate_db)

        # Mark as reading
        runner.invoke(
            app,
            ["mark-reading", doc_id, "--db", _isolate_db],
        )

        # Check reading-list
        result = runner.invoke(
            app,
            ["reading-list", "--db", _isolate_db],
        )
        assert result.exit_code == 0, f"reading-list failed:\n{result.output}"
        assert "1 document(s)" in result.output
        # The doc ID prefix should be visible (Rich may truncate with ellipsis)
        assert doc_id[:8] in result.output

    def test_reading_list_filter_by_status(self, _isolate_db):
        """'reading-list --status reading' only shows reading docs."""
        doc_id = _extract_document_id(_isolate_db)

        # Mark as reading
        runner.invoke(
            app,
            ["mark-reading", doc_id, "--db", _isolate_db],
        )

        # Filter by 'reading'
        result = runner.invoke(
            app,
            ["reading-list", "--status", "reading", "--db", _isolate_db],
        )
        assert result.exit_code == 0, f"reading-list --status reading failed:\n{result.output}"
        assert "reading" in result.output.lower()

    def test_reading_list_filter_empty(self, _isolate_db):
        """'reading-list --status read' returns empty before marking as read."""
        result = runner.invoke(
            app,
            ["reading-list", "--status", "read", "--db", _isolate_db],
        )
        assert result.exit_code == 0
        assert "No documents" in result.output

    def test_mark_read_with_rating(self, _isolate_db):
        """Mark a document as 'read' with a rating and verify."""
        doc_id = _extract_document_id(_isolate_db)

        # First mark as reading
        runner.invoke(
            app,
            ["mark-reading", doc_id, "--db", _isolate_db],
        )

        # Then mark as read with rating
        result = runner.invoke(
            app,
            ["mark-read", doc_id, "--rating", "5", "--notes", "Excellent work", "--db", _isolate_db],
        )
        assert result.exit_code == 0, f"mark-read failed:\n{result.output}"
        assert "read" in result.output.lower()
        assert "5/5" in result.output

    def test_reading_stats_after_read(self, _isolate_db):
        """After marking as read, 'reading-stats' shows updated stats."""
        doc_id = _extract_document_id(_isolate_db)

        # Mark as reading then as read
        runner.invoke(
            app,
            ["mark-reading", doc_id, "--db", _isolate_db],
        )
        runner.invoke(
            app,
            ["mark-read", doc_id, "--rating", "4", "--db", _isolate_db],
        )

        # Check stats
        result = runner.invoke(
            app,
            ["reading-stats", "--db", _isolate_db],
        )
        assert result.exit_code == 0, f"reading-stats failed:\n{result.output}"
        assert "Reading Statistics" in result.output
        # Should show 1 read
        assert "Read" in result.output
        # Completion rate should be > 0
        # The table contains the rate
        assert re.search(r"\d+%", result.output) is not None

    def test_reading_stats_empty_db(self, tmp_path):
        """'reading-stats' on a fresh DB shows all zeros."""
        db_path = str(tmp_path / "empty_stats.db")
        db = Database(db_path)
        db.initialize()
        db.close()

        result = runner.invoke(
            app,
            ["reading-stats", "--db", db_path],
        )
        assert result.exit_code == 0
        assert "Reading Statistics" in result.output


class TestFase5SearchWithStatus:
    """End-to-end tests for ``rl search --status`` filtering."""

    @pytest.fixture(autouse=True)
    def _scan_pdf(self, _isolate_db):
        """Scan the real PDF before each test."""
        result = runner.invoke(
            app,
            ["scan", REAL_PDF, "--db", _isolate_db, "--no-enrich"],
        )
        assert result.exit_code == 0, f"Pre-scan failed:\n{result.output}"
        return _isolate_db

    def test_search_with_status_reading(self, _isolate_db):
        """Search with --status reading filters to only reading docs."""
        doc_id = _extract_document_id(_isolate_db)

        # Mark as reading
        runner.invoke(
            app,
            ["mark-reading", doc_id, "--db", _isolate_db],
        )

        # Search with status filter
        result = runner.invoke(
            app,
            ["search", "comunista", "--db", _isolate_db, "--mode", "fts", "--status", "reading"],
        )
        assert result.exit_code == 0, f"search --status reading failed:\n{result.output}"
        # Should find results since the doc is marked as reading
        assert "No results found" not in result.output

    def test_search_with_status_read_empty(self, _isolate_db):
        """Search with --status read returns nothing when no docs are read."""
        doc_id = _extract_document_id(_isolate_db)

        # Mark as reading (not read)
        runner.invoke(
            app,
            ["mark-reading", doc_id, "--db", _isolate_db],
        )

        # Search with status read
        result = runner.invoke(
            app,
            ["search", "comunista", "--db", _isolate_db, "--mode", "fts", "--status", "read"],
        )
        assert result.exit_code == 0
        assert "No results found" in result.output

    def test_search_status_invalid_rejected(self, _isolate_db):
        """Invalid --status value is rejected with an error."""
        result = runner.invoke(
            app,
            ["search", "test", "--db", _isolate_db, "--status", "nonexistent"],
        )
        assert result.exit_code == 1
        assert "Invalid status" in result.output


class TestFase5FullWorkflow:
    """Full round-trip: scan → collection → reading → stats → search filter.

    This is the complete Phase 5 workflow test that exercises all features
    in sequence with a single real PDF.
    """

    def test_full_fase5_workflow(self, _isolate_db):
        """Complete Phase 5 workflow: collections + tracker + search."""
        # ── Step 1: Scan real PDF ──────────────────────────────────────
        scan_result = runner.invoke(
            app,
            ["scan", REAL_PDF, "--db", _isolate_db, "--no-enrich"],
        )
        assert scan_result.exit_code == 0, f"Scan failed:\n{scan_result.output}"
        assert "Scan complete" in scan_result.output

        doc_id = _extract_document_id(_isolate_db)

        # ── Step 2: Create collection "Favorites" ──────────────────────
        create_result = runner.invoke(
            app,
            ["collection", "create", "Favorites", "--description", "My favorite papers", "--db", _isolate_db],
        )
        assert create_result.exit_code == 0, f"Create collection failed:\n{create_result.output}"
        assert "Created collection" in create_result.output
        assert "Favorites" in create_result.output

        collection_id = _extract_collection_id(create_result.output)

        # ── Step 3: Add document to collection ─────────────────────────
        add_result = runner.invoke(
            app,
            ["collection", "add", collection_id, doc_id, "--db", _isolate_db],
        )
        assert add_result.exit_code == 0, f"Add to collection failed:\n{add_result.output}"
        assert "Added document" in add_result.output
        assert "1 doc(s) total" in add_result.output

        # ── Step 4: Verify collection show ─────────────────────────────
        show_result = runner.invoke(
            app,
            ["collection", "show", collection_id, "--db", _isolate_db],
        )
        assert show_result.exit_code == 0, f"Collection show failed:\n{show_result.output}"
        assert "Favorites" in show_result.output
        assert "Documents:   1" in show_result.output

        # ── Step 5: Mark as "reading" ──────────────────────────────────
        mark_reading_result = runner.invoke(
            app,
            ["mark-reading", doc_id, "--notes", "Starting chapter 1", "--db", _isolate_db],
        )
        assert mark_reading_result.exit_code == 0, f"mark-reading failed:\n{mark_reading_result.output}"
        assert "reading" in mark_reading_result.output.lower()

        # ── Step 6: Verify reading-list shows the document ──────────────
        rl_result = runner.invoke(
            app,
            ["reading-list", "--status", "reading", "--db", _isolate_db],
        )
        assert rl_result.exit_code == 0, f"reading-list failed:\n{rl_result.output}"
        assert "reading" in rl_result.output.lower()
        assert "1 document(s)" in rl_result.output

        # ── Step 7: Search with --status reading filter ────────────────
        search_reading_result = runner.invoke(
            app,
            ["search", "burguesía", "--db", _isolate_db, "--mode", "fts", "--status", "reading"],
        )
        assert search_reading_result.exit_code == 0, f"search --status reading failed:\n{search_reading_result.output}"
        assert "No results found" not in search_reading_result.output

        # ── Step 8: Mark as "read" with rating ─────────────────────────
        mark_read_result = runner.invoke(
            app,
            ["mark-read", doc_id, "--rating", "5", "--notes", "Brilliant analysis", "--db", _isolate_db],
        )
        assert mark_read_result.exit_code == 0, f"mark-read failed:\n{mark_read_result.output}"
        assert "read" in mark_read_result.output.lower()
        assert "5/5" in mark_read_result.output

        # ── Step 9: Verify reading-stats ───────────────────────────────
        stats_result = runner.invoke(
            app,
            ["reading-stats", "--db", _isolate_db],
        )
        assert stats_result.exit_code == 0, f"reading-stats failed:\n{stats_result.output}"
        assert "Reading Statistics" in stats_result.output
        assert "Read" in stats_result.output
        # Completion rate: 1/1 = 100%
        assert "100%" in stats_result.output

        # ── Step 10: Verify reading-list now shows doc as "read" ───────
        rl_read_result = runner.invoke(
            app,
            ["reading-list", "--status", "read", "--db", _isolate_db],
        )
        assert rl_read_result.exit_code == 0
        assert "1 document(s)" in rl_read_result.output

        # ── Step 11: Verify DB-level state ─────────────────────────────
        db = Database(_isolate_db)
        db.initialize()

        # Collection has the document
        col_row = db.fetchone(
            "SELECT document_ids FROM collections WHERE id = ?",
            (collection_id,),
        )
        assert col_row is not None, "Collection not found in DB"
        import json
        doc_ids = json.loads(col_row["document_ids"])
        assert doc_id in doc_ids, f"Doc {doc_id} not in collection {doc_ids}"

        # Reading status is "read" with rating 5
        rs_row = db.fetchone(
            "SELECT status, rating FROM reading_status WHERE document_id = ?",
            (doc_id,),
        )
        assert rs_row is not None, "Reading status not found"
        assert rs_row["status"] == "read", f"Expected 'read', got '{rs_row['status']}'"
        assert rs_row["rating"] == 5, f"Expected rating 5, got {rs_row['rating']}"

        db.close()


class TestFase5EdgeCases:
    """Edge case and error handling tests for Phase 5 features."""

    @pytest.fixture(autouse=True)
    def _scan_pdf(self, _isolate_db):
        """Scan the real PDF before each test."""
        result = runner.invoke(
            app,
            ["scan", REAL_PDF, "--db", _isolate_db, "--no-enrich"],
        )
        assert result.exit_code == 0, f"Pre-scan failed:\n{result.output}"
        return _isolate_db

    def test_mark_reading_twice_idempotent(self, _isolate_db):
        """Marking the same document as 'reading' twice is idempotent."""
        doc_id = _extract_document_id(_isolate_db)

        result1 = runner.invoke(
            app,
            ["mark-reading", doc_id, "--db", _isolate_db],
        )
        assert result1.exit_code == 0

        result2 = runner.invoke(
            app,
            ["mark-reading", doc_id, "--db", _isolate_db],
        )
        assert result2.exit_code == 0
        assert "reading" in result2.output.lower()

    def test_mark_read_without_prior_reading(self, _isolate_db):
        """Marking as 'read' without first marking as 'reading' works (fast-forward)."""
        doc_id = _extract_document_id(_isolate_db)

        result = runner.invoke(
            app,
            ["mark-read", doc_id, "--rating", "3", "--db", _isolate_db],
        )
        assert result.exit_code == 0
        assert "read" in result.output.lower()

        # Verify DB has both timestamps set
        db = Database(_isolate_db)
        row = db.fetchone(
            "SELECT status, started_at, completed_at FROM reading_status WHERE document_id = ?",
            (doc_id,),
        )
        db.close()
        assert row is not None
        assert row["status"] == "read"
        assert row["started_at"] is not None, "started_at should be auto-set on fast-forward"
        assert row["completed_at"] is not None

    def test_collection_show_nonexistent(self, _isolate_db):
        """Showing a non-existent collection UUID returns an error."""
        result = runner.invoke(
            app,
            ["collection", "show", "00000000-0000-0000-0000-000000000000", "--db", _isolate_db],
        )
        assert result.exit_code == 1
        assert "not found" in result.output.lower()

    def test_collection_add_nonexistent_doc(self, _isolate_db):
        """Adding a non-existent document to a collection still adds it (document_ids is just UUIDs)."""
        create_result = runner.invoke(
            app,
            ["collection", "create", "Test", "--db", _isolate_db],
        )
        collection_id = _extract_collection_id(create_result.output)

        # Note: CollectionManager.add_document doesn't validate doc existence
        # It just adds the UUID to the list
        result = runner.invoke(
            app,
            ["collection", "add", collection_id, "fake-doc-uuid-1234", "--db", _isolate_db],
        )
        assert result.exit_code == 0

    def test_collection_add_duplicate_document(self, _isolate_db):
        """Adding the same document twice to a collection is rejected."""
        create_result = runner.invoke(
            app,
            ["collection", "create", "Test", "--db", _isolate_db],
        )
        collection_id = _extract_collection_id(create_result.output)
        doc_id = _extract_document_id(_isolate_db)

        # First add succeeds
        result1 = runner.invoke(
            app,
            ["collection", "add", collection_id, doc_id, "--db", _isolate_db],
        )
        assert result1.exit_code == 0

        # Second add fails
        result2 = runner.invoke(
            app,
            ["collection", "add", collection_id, doc_id, "--db", _isolate_db],
        )
        assert result2.exit_code == 1
        assert "already" in result2.output.lower()

    def test_mark_read_invalid_rating(self, _isolate_db):
        """Rating outside 1-5 range is rejected."""
        doc_id = _extract_document_id(_isolate_db)

        result = runner.invoke(
            app,
            ["mark-read", doc_id, "--rating", "6", "--db", _isolate_db],
        )
        assert result.exit_code != 0

    def test_reading_list_invalid_status(self, _isolate_db):
        """Invalid status filter is rejected."""
        result = runner.invoke(
            app,
            ["reading-list", "--status", "invalid", "--db", _isolate_db],
        )
        assert result.exit_code == 1
        assert "Invalid status" in result.output
