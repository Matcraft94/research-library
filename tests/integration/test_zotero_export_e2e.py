"""End-to-end integration tests for Zotero export functionality.

Exercises the full Zotero export pipeline using a **real SQLite database**
with seeded test documents:

    seed documents → export CSV → verify format
    seed documents → export CSL-JSON → verify schema
    seed documents + collection → filter by collection → verify
    empty database → export → verify empty output

These tests do NOT require a real PDF, LLM, or external service — they
create an in-file SQLite database with synthetic documents and collections
and exercise the exporter functions and CLI command directly.

Marked with ``@pytest.mark.integration`` so they can be excluded from
fast test runs::

    pytest -m "not integration"      # skip E2E
    pytest -m integration            # run only E2E
    pytest                            # run all
"""

from __future__ import annotations

import csv
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pytest
from typer.testing import CliRunner
from unittest.mock import patch

from src.cli.main import app
from src.core.database import Database
from src.export.zotero_exporter import (
    ZOTERO_CSV_HEADERS,
    export_to_csv,
    export_to_csl_json,
    get_exportable_documents,
)

runner = CliRunner()

# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Test data constants
# ---------------------------------------------------------------------------

_TEST_DOCUMENTS = [
    {
        "id": "doc-001",
        "title": "Attention Is All You Need",
        "authors": '["Vaswani, Ashish", "Shazeer, Noam", "Parmar, Niki"]',
        "tags": '["transformer", "attention", "deep-learning"]',
        "file_path": "/papers/attention.pdf",
        "file_hash": "a" * 64,
        "file_size": 1_500_000,
        "mime_type": "application/pdf",
        "page_count": 12,
        "language": "en",
        "summary": "A novel architecture based entirely on attention mechanisms.",
        "year": 2017,
        "indexed_at": "2024-01-15T10:30:00Z",
        "updated_at": "2024-01-15T10:30:00Z",
    },
    {
        "id": "doc-002",
        "title": "El Manifiesto Comunista",
        "authors": '["Marx, Karl", "Engels, Friedrich"]',
        "tags": '["filosofía", "política", "comunismo"]',
        "file_path": "/papers/manifiesto.pdf",
        "file_hash": "b" * 64,
        "file_size": 800_000,
        "mime_type": "application/pdf",
        "page_count": 28,
        "language": "es",
        "summary": "Manifiesto del Partido Comunista, un texto fundacional.",
        "year": 1848,
        "indexed_at": "2024-02-20T14:00:00Z",
        "updated_at": "2024-02-20T14:00:00Z",
    },
    {
        "id": "doc-003",
        "title": "Deep Learning with Python",
        "authors": '["Chollet, François"]',
        "tags": '["deep-learning", "python", "keras"]',
        "file_path": "/books/deep-learning-python.pdf",
        "file_hash": "c" * 64,
        "file_size": 5_000_000,
        "mime_type": "application/pdf",
        "page_count": 350,
        "language": "en",
        "summary": "A comprehensive introduction to deep learning using Python and Keras.",
        "year": 2017,
        "indexed_at": "2024-03-10T09:15:00Z",
        "updated_at": "2024-03-10T09:15:00Z",
    },
]

_TEST_COLLECTION = {
    "id": "col-ml",
    "name": "Machine Learning",
    "description": "Papers and books about ML and DL",
    "document_ids": '["doc-001", "doc-003"]',
    "created_at": "2024-01-01T00:00:00Z",
    "updated_at": "2024-03-15T00:00:00Z",
}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _seed_database(db_path: str) -> str:
    """Create and seed a database with test documents and a collection.

    Returns the database path.
    """
    db = Database(db_path)
    db.initialize()

    with db.connection() as conn:
        for doc in _TEST_DOCUMENTS:
            conn.execute(
                """INSERT OR IGNORE INTO documents
                   (id, file_path, file_hash, file_size, mime_type,
                    title, authors, year, summary, tags, language,
                    page_count, extraction_quality, indexed_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    doc["id"],
                    doc["file_path"],
                    doc["file_hash"],
                    doc["file_size"],
                    doc["mime_type"],
                    doc["title"],
                    doc["authors"],
                    doc["year"],
                    doc["summary"],
                    doc["tags"],
                    doc["language"],
                    doc["page_count"],
                    0.95,
                    doc["indexed_at"],
                    doc["updated_at"],
                ),
            )

        # Insert collection
        conn.execute(
            """INSERT OR IGNORE INTO collections
               (id, name, description, document_ids, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                _TEST_COLLECTION["id"],
                _TEST_COLLECTION["name"],
                _TEST_COLLECTION["description"],
                _TEST_COLLECTION["document_ids"],
                _TEST_COLLECTION["created_at"],
                _TEST_COLLECTION["updated_at"],
            ),
            )

        conn.commit()

    db.close()
    return db_path


def _create_empty_db(db_path: str) -> str:
    """Create an initialized but empty database."""
    db = Database(db_path)
    db.initialize()
    db.close()
    return db_path


@pytest.fixture()
def seeded_db(tmp_path) -> str:
    """Provide a seeded database path for each test."""
    db_path = str(tmp_path / "seeded_test.db")
    return _seed_database(db_path)


@pytest.fixture()
def empty_db(tmp_path) -> str:
    """Provide an empty database path for each test."""
    db_path = str(tmp_path / "empty_test.db")
    return _create_empty_db(db_path)


# ---------------------------------------------------------------------------
# Test: CSV export end-to-end
# ---------------------------------------------------------------------------


class TestE2ECSVExport:
    """End-to-end tests for CSV export via ``export_to_csv``."""

    def test_csv_export_produces_file(self, seeded_db, tmp_path):
        """CSV export creates an output file."""
        output = tmp_path / "export.csv"
        count = export_to_csv(seeded_db, str(output))

        assert output.exists(), "CSV file was not created"
        assert count == 3, f"Expected 3 documents exported, got {count}"

    def test_csv_has_utf8_bom(self, seeded_db, tmp_path):
        """CSV file starts with UTF-8 BOM for Excel compatibility."""
        output = tmp_path / "export.csv"
        export_to_csv(seeded_db, str(output))

        raw = output.read_bytes()
        assert raw[:3] == b"\xef\xbb\xbf", "CSV file missing UTF-8 BOM"

    def test_csv_has_zotero_headers(self, seeded_db, tmp_path):
        """CSV file contains all required Zotero column headers."""
        output = tmp_path / "export.csv"
        export_to_csv(seeded_db, str(output))

        # Read with utf-8-sig to handle BOM
        with open(output, "r", encoding="utf-8-sig") as fh:
            reader = csv.reader(fh)
            headers = next(reader)

        for expected in ZOTERO_CSV_HEADERS:
            assert expected in headers, f"Missing Zotero header: {expected}"

    def test_csv_contains_all_documents(self, seeded_db, tmp_path):
        """CSV file contains one data row per document."""
        output = tmp_path / "export.csv"
        export_to_csv(seeded_db, str(output))

        with open(output, "r", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)

        assert len(rows) == 3, f"Expected 3 rows, got {len(rows)}"

    def test_csv_document_titles_present(self, seeded_db, tmp_path):
        """Each document title appears in the CSV."""
        output = tmp_path / "export.csv"
        export_to_csv(seeded_db, str(output))

        content = output.read_text(encoding="utf-8-sig")
        for doc in _TEST_DOCUMENTS:
            assert doc["title"] in content, f"Title '{doc['title']}' not found in CSV"

    def test_csv_authors_formatted_correctly(self, seeded_db, tmp_path):
        """Authors are formatted as 'Last, First; Last, First'."""
        output = tmp_path / "export.csv"
        export_to_csv(seeded_db, str(output))

        with open(output, "r", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)

        # First document: Vaswani, Ashish; Shazeer, Noam; Parmar, Niki
        first_row = rows[0]
        author_field = first_row["Author"]
        assert "Vaswani, Ashish" in author_field
        assert "Shazeer, Noam" in author_field
        assert ";" in author_field, "Authors should be separated by semicolons"

    def test_csv_tags_formatted_correctly(self, seeded_db, tmp_path):
        """Tags are formatted as 'tag1; tag2; tag3'."""
        output = tmp_path / "export.csv"
        export_to_csv(seeded_db, str(output))

        with open(output, "r", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)

        # First document: transformer; attention; deep-learning
        first_row = rows[0]
        tags_field = first_row["Tags"]
        assert "transformer" in tags_field
        assert "attention" in tags_field
        assert ";" in tags_field

    def test_csv_item_type_is_journal_article(self, seeded_db, tmp_path):
        """Item Type column is set to 'journalArticle' for all rows."""
        output = tmp_path / "export.csv"
        export_to_csv(seeded_db, str(output))

        with open(output, "r", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)

        for row in rows:
            assert row["Item Type"] == "journalArticle", (
                f"Expected 'journalArticle', got '{row['Item Type']}'"
            )

    def test_csv_unicode_content_preserved(self, seeded_db, tmp_path):
        """Unicode characters (Spanish accents) are preserved in the CSV."""
        output = tmp_path / "export.csv"
        export_to_csv(seeded_db, str(output))

        content = output.read_text(encoding="utf-8-sig")
        # Second doc has Spanish title and tags with accents
        assert "El Manifiesto Comunista" in content
        assert "filosofía" in content

    def test_csv_empty_database(self, empty_db, tmp_path):
        """Exporting from an empty database creates a valid CSV with headers only."""
        output = tmp_path / "empty_export.csv"
        count = export_to_csv(empty_db, str(output))

        assert count == 0, f"Expected 0 documents from empty DB, got {count}"
        assert output.exists(), "CSV file should be created even for empty DB"

        with open(output, "r", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
        assert len(rows) == 0, "Empty DB should produce CSV with headers but no data rows"


# ---------------------------------------------------------------------------
# Test: CSL-JSON export end-to-end
# ---------------------------------------------------------------------------


class TestE2ECSLJSONExport:
    """End-to-end tests for CSL-JSON export via ``export_to_csl_json``."""

    def test_csl_json_export_produces_file(self, seeded_db, tmp_path):
        """CSL-JSON export creates an output file."""
        output = tmp_path / "export.json"
        count = export_to_csl_json(seeded_db, str(output))

        assert output.exists(), "JSON file was not created"
        assert count == 3, f"Expected 3 documents exported, got {count}"

    def test_csl_json_is_valid_json(self, seeded_db, tmp_path):
        """CSL-JSON output is valid JSON."""
        output = tmp_path / "export.json"
        export_to_csl_json(seeded_db, str(output))

        content = output.read_text(encoding="utf-8")
        data = json.loads(content)
        assert isinstance(data, list), "CSL-JSON should be a JSON array"

    def test_csl_json_has_required_fields(self, seeded_db, tmp_path):
        """Each CSL-JSON item has required fields: type, id, title."""
        output = tmp_path / "export.json"
        export_to_csl_json(seeded_db, str(output))

        data = json.loads(output.read_text(encoding="utf-8"))
        for item in data:
            assert "type" in item, f"Missing 'type' in CSL item: {item}"
            assert "id" in item, f"Missing 'id' in CSL item: {item}"
            assert "title" in item, f"Missing 'title' in CSL item: {item}"

    def test_csl_json_items_have_authors(self, seeded_db, tmp_path):
        """CSL-JSON items have an 'author' field with creator objects."""
        output = tmp_path / "export.json"
        export_to_csl_json(seeded_db, str(output))

        data = json.loads(output.read_text(encoding="utf-8"))
        for item in data:
            assert "author" in item, f"Missing 'author' in CSL item: {item}"
            authors = item["author"]
            assert isinstance(authors, list)
            for author in authors:
                assert "creatorType" in author
                assert author["creatorType"] == "author"
                assert "family" in author

    def test_csl_json_year_in_issued(self, seeded_db, tmp_path):
        """CSL-JSON items include 'issued' with date-parts for documents with year."""
        output = tmp_path / "export.json"
        export_to_csl_json(seeded_db, str(output))

        data = json.loads(output.read_text(encoding="utf-8"))
        for item in data:
            if "issued" in item:
                assert "date-parts" in item["issued"]
                parts = item["issued"]["date-parts"]
                assert len(parts) > 0
                assert len(parts[0]) > 0
                # Year should be an integer
                assert isinstance(parts[0][0], int)

    def test_csl_json_item_type_is_article(self, seeded_db, tmp_path):
        """CSL-JSON item type is 'article' for PDF documents."""
        output = tmp_path / "export.json"
        export_to_csl_json(seeded_db, str(output))

        data = json.loads(output.read_text(encoding="utf-8"))
        for item in data:
            assert item["type"] == "article", (
                f"Expected type 'article', got '{item['type']}'"
            )

    def test_csl_json_preserves_ids(self, seeded_db, tmp_path):
        """CSL-JSON items preserve document IDs from the database."""
        output = tmp_path / "export.json"
        export_to_csl_json(seeded_db, str(output))

        data = json.loads(output.read_text(encoding="utf-8"))
        exported_ids = {item["id"] for item in data}
        expected_ids = {doc["id"] for doc in _TEST_DOCUMENTS}
        assert exported_ids == expected_ids, (
            f"ID mismatch: exported={exported_ids}, expected={expected_ids}"
        )

    def test_csl_json_unicode_preserved(self, seeded_db, tmp_path):
        """CSL-JSON preserves Unicode characters (Spanish accents)."""
        output = tmp_path / "export.json"
        export_to_csl_json(seeded_db, str(output))

        content = output.read_text(encoding="utf-8")
        data = json.loads(content)

        # Find the Spanish document
        spanish_doc = next(
            (item for item in data if "Manifiesto" in item.get("title", "")),
            None,
        )
        assert spanish_doc is not None, "Spanish document not found in CSL-JSON output"
        assert "Comunista" in spanish_doc["title"]
        # Tags should be in keyword field
        keyword = spanish_doc.get("keyword", "")
        assert "filosofía" in keyword or "política" in keyword

    def test_csl_json_empty_database(self, empty_db, tmp_path):
        """Exporting from an empty database creates a valid empty JSON array."""
        output = tmp_path / "empty_export.json"
        count = export_to_csl_json(empty_db, str(output))

        assert count == 0, f"Expected 0 documents from empty DB, got {count}"
        assert output.exists(), "JSON file should be created even for empty DB"

        data = json.loads(output.read_text(encoding="utf-8"))
        assert isinstance(data, list)
        assert len(data) == 0, "Empty DB should produce empty JSON array"


# ---------------------------------------------------------------------------
# Test: Collection filter
# ---------------------------------------------------------------------------


class TestE2ECollectionFilter:
    """End-to-end tests for collection-filtered export."""

    def test_csv_export_filtered_by_collection(self, seeded_db, tmp_path):
        """CSV export with collection filter returns only collection documents."""
        output = tmp_path / "filtered.csv"
        count = export_to_csv(
            seeded_db, str(output), collection_id=_TEST_COLLECTION["id"]
        )

        # Collection has doc-001 and doc-003 (2 documents)
        assert count == 2, f"Expected 2 filtered documents, got {count}"

        with open(output, "r", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)

        titles = {row["Title"] for row in rows}
        assert "Attention Is All You Need" in titles
        assert "Deep Learning with Python" in titles
        assert "El Manifiesto Comunista" not in titles

    def test_csl_json_export_filtered_by_collection(self, seeded_db, tmp_path):
        """CSL-JSON export with collection filter returns only collection documents."""
        output = tmp_path / "filtered.json"
        count = export_to_csl_json(
            seeded_db, str(output), collection_id=_TEST_COLLECTION["id"]
        )

        assert count == 2, f"Expected 2 filtered documents, got {count}"

        data = json.loads(output.read_text(encoding="utf-8"))
        ids = {item["id"] for item in data}
        assert "doc-001" in ids
        assert "doc-003" in ids
        assert "doc-002" not in ids

    def test_get_exportable_documents_with_collection(self, seeded_db):
        """get_exportable_documents returns correct documents for a collection."""
        db = Database(seeded_db)
        docs = get_exportable_documents(db, collection_id=_TEST_COLLECTION["id"])
        db.close()

        assert len(docs) == 2, f"Expected 2 documents, got {len(docs)}"
        doc_ids = {d["id"] for d in docs}
        assert doc_ids == {"doc-001", "doc-003"}

    def test_get_exportable_documents_without_collection(self, seeded_db):
        """get_exportable_documents returns all documents without collection filter."""
        db = Database(seeded_db)
        docs = get_exportable_documents(db)
        db.close()

        assert len(docs) == 3, f"Expected 3 documents, got {len(docs)}"

    def test_csv_export_nonexistent_collection(self, seeded_db, tmp_path):
        """CSV export with non-existent collection returns 0 documents."""
        output = tmp_path / "nonexistent.csv"
        count = export_to_csv(
            seeded_db, str(output), collection_id="col-nonexistent"
        )

        assert count == 0, f"Expected 0 documents for non-existent collection, got {count}"

    def test_csl_json_export_nonexistent_collection(self, seeded_db, tmp_path):
        """CSL-JSON export with non-existent collection returns 0 documents."""
        output = tmp_path / "nonexistent.json"
        count = export_to_csl_json(
            seeded_db, str(output), collection_id="col-nonexistent"
        )

        assert count == 0, (
            f"Expected 0 documents for non-existent collection, got {count}"
        )


# ---------------------------------------------------------------------------
# Test: CLI export zotero command
# ---------------------------------------------------------------------------


class TestE2ECLIExportZotero:
    """End-to-end tests for ``rl export zotero`` CLI command.

    Tests that the CLI correctly invokes the exporter and produces
    the expected output files. Uses the Typer test runner for
    isolated CLI invocation.
    """

    def test_cli_csv_export(self, tmp_path):
        """``rl export zotero --format csv`` produces a valid CSV file."""
        db_path = str(tmp_path / "cli_test.db")
        output_path = str(tmp_path / "cli_export.csv")
        _seed_database(db_path)

        result = runner.invoke(
            app,
            [
                "export", "zotero",
                "--format", "csv",
                "--output", output_path,
                "--db", db_path,
            ],
        )

        assert result.exit_code == 0, (
            f"CLI export failed:\n{result.output}\nException: {result.exception}"
        )

        assert Path(output_path).exists(), "Output CSV file was not created"

        # Verify content
        with open(output_path, "r", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)

        assert len(rows) == 3, f"Expected 3 rows, got {len(rows)}"

    def test_cli_csl_json_export(self, tmp_path):
        """``rl export zotero --format csl-json`` produces valid CSL-JSON."""
        db_path = str(tmp_path / "cli_test.db")
        output_path = str(tmp_path / "cli_export.json")
        _seed_database(db_path)

        result = runner.invoke(
            app,
            [
                "export", "zotero",
                "--format", "csl-json",
                "--output", output_path,
                "--db", db_path,
            ],
        )

        assert result.exit_code == 0, (
            f"CLI export failed:\n{result.output}\nException: {result.exception}"
        )

        assert Path(output_path).exists(), "Output JSON file was not created"

        data = json.loads(Path(output_path).read_text(encoding="utf-8"))
        assert isinstance(data, list)
        assert len(data) == 3

    def test_cli_shows_export_summary(self, tmp_path):
        """``rl export zotero`` shows a summary panel with document count."""
        db_path = str(tmp_path / "cli_test.db")
        output_path = str(tmp_path / "cli_export.csv")
        _seed_database(db_path)

        result = runner.invoke(
            app,
            [
                "export", "zotero",
                "--format", "csv",
                "--output", output_path,
                "--db", db_path,
            ],
        )

        assert result.exit_code == 0
        assert "Export complete" in result.output
        assert "3" in result.output

    def test_cli_invalid_format_rejected(self, tmp_path):
        """``rl export zotero --format xml`` rejects invalid formats."""
        db_path = str(tmp_path / "cli_test.db")
        output_path = str(tmp_path / "cli_export.xml")
        _seed_database(db_path)

        result = runner.invoke(
            app,
            [
                "export", "zotero",
                "--format", "xml",
                "--output", output_path,
                "--db", db_path,
            ],
        )

        assert result.exit_code == 1
        assert "Invalid format" in result.output

    def test_cli_export_empty_database(self, tmp_path):
        """``rl export zotero`` on an empty database succeeds with 0 documents."""
        db_path = str(tmp_path / "empty_cli.db")
        output_path = str(tmp_path / "empty_cli_export.csv")
        _create_empty_db(db_path)

        result = runner.invoke(
            app,
            [
                "export", "zotero",
                "--format", "csv",
                "--output", output_path,
                "--db", db_path,
            ],
        )

        assert result.exit_code == 0
        assert Path(output_path).exists()

        with open(output_path, "r", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
        assert len(rows) == 0

    def test_cli_export_with_collection_filter(self, tmp_path):
        """``rl export zotero --collection`` filters by collection name."""
        db_path = str(tmp_path / "cli_col_test.db")
        output_path = str(tmp_path / "cli_col_export.csv")
        _seed_database(db_path)

        result = runner.invoke(
            app,
            [
                "export", "zotero",
                "--format", "csv",
                "--output", output_path,
                "--collection", "Machine Learning",
                "--db", db_path,
            ],
        )

        assert result.exit_code == 0, (
            f"CLI export with collection failed:\n{result.output}"
        )

        with open(output_path, "r", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
        assert len(rows) == 2, f"Expected 2 rows for ML collection, got {len(rows)}"

    def test_cli_export_nonexistent_collection(self, tmp_path):
        """``rl export zotero --collection`` with non-existent collection fails."""
        db_path = str(tmp_path / "cli_test.db")
        output_path = str(tmp_path / "cli_export.csv")
        _seed_database(db_path)

        result = runner.invoke(
            app,
            [
                "export", "zotero",
                "--format", "csv",
                "--output", output_path,
                "--collection", "Nonexistent Collection",
                "--db", db_path,
            ],
        )

        assert result.exit_code == 1
        assert "Collection not found" in result.output

    def test_cli_csv_has_bom(self, tmp_path):
        """``rl export zotero --format csv`` output has UTF-8 BOM."""
        db_path = str(tmp_path / "cli_test.db")
        output_path = str(tmp_path / "cli_bom_export.csv")
        _seed_database(db_path)

        result = runner.invoke(
            app,
            [
                "export", "zotero",
                "--format", "csv",
                "--output", output_path,
                "--db", db_path,
            ],
        )

        assert result.exit_code == 0
        raw = Path(output_path).read_bytes()
        assert raw[:3] == b"\xef\xbb\xbf", "CLI-exported CSV missing UTF-8 BOM"

    def test_cli_output_dir_created_automatically(self, tmp_path):
        """CLI creates output directory if it doesn't exist."""
        db_path = str(tmp_path / "cli_test.db")
        output_path = str(tmp_path / "subdir" / "deep" / "cli_export.csv")
        _seed_database(db_path)

        result = runner.invoke(
            app,
            [
                "export", "zotero",
                "--format", "csv",
                "--output", output_path,
                "--db", db_path,
            ],
        )

        assert result.exit_code == 0
        assert Path(output_path).exists()


# ---------------------------------------------------------------------------
# Test: Edge cases and data integrity
# ---------------------------------------------------------------------------


class TestE2EZoteroEdgeCases:
    """Edge case tests for Zotero export."""

    def test_document_with_no_authors(self, tmp_path):
        """Export handles documents with empty authors list."""
        db_path = str(tmp_path / "no_authors.db")
        db = Database(db_path)
        db.initialize()

        with db.connection() as conn:
            conn.execute(
                """INSERT INTO documents
                   (id, file_path, file_hash, file_size, title, authors,
                    page_count, extraction_quality, indexed_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "doc-empty-author",
                    "/papers/noauthor.pdf",
                    "d" * 64,
                    1000,
                    "Paper Without Authors",
                    "[]",
                    5,
                    0.9,
                    "2024-01-01T00:00:00Z",
                    "2024-01-01T00:00:00Z",
                ),
            )
            conn.commit()
        db.close()

        # CSV
        csv_path = tmp_path / "no_authors.csv"
        count = export_to_csv(db_path, str(csv_path))
        assert count == 1

        with open(csv_path, "r", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            row = next(reader)
        assert row["Author"] == "", "Empty author list should produce empty Author field"

        # CSL-JSON
        json_path = tmp_path / "no_authors.json"
        count = export_to_csl_json(db_path, str(json_path))
        assert count == 1

        data = json.loads(json_path.read_text(encoding="utf-8"))
        assert len(data) == 1
        # Author list should be empty (filtered out by item = {k: v for k, v in item.items() if v})
        # since empty list is truthy in Python, it should still appear
        assert data[0].get("author", []) == [] or "author" not in data[0]

    def test_document_with_no_tags(self, tmp_path):
        """Export handles documents with empty tags list."""
        db_path = str(tmp_path / "no_tags.db")
        db = Database(db_path)
        db.initialize()

        with db.connection() as conn:
            conn.execute(
                """INSERT INTO documents
                   (id, file_path, file_hash, file_size, title, authors, tags,
                    page_count, extraction_quality, indexed_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "doc-no-tags",
                    "/papers/notags.pdf",
                    "e" * 64,
                    2000,
                    "Paper Without Tags",
                    '["Author, Test"]',
                    "[]",
                    10,
                    0.9,
                    "2024-01-01T00:00:00Z",
                    "2024-01-01T00:00:00Z",
                ),
            )
            conn.commit()
        db.close()

        csv_path = tmp_path / "no_tags.csv"
        export_to_csv(db_path, str(csv_path))

        with open(csv_path, "r", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            row = next(reader)
        assert row["Tags"] == "", "Empty tags list should produce empty Tags field"

    def test_document_with_null_fields(self, tmp_path):
        """Export handles documents with NULL optional fields."""
        db_path = str(tmp_path / "null_fields.db")
        db = Database(db_path)
        db.initialize()

        with db.connection() as conn:
            conn.execute(
                """INSERT INTO documents
                   (id, file_path, file_hash, file_size, title,
                    page_count, extraction_quality, indexed_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "doc-null",
                    "/papers/null.pdf",
                    "f" * 64,
                    3000,
                    "Paper With Nulls",
                    1,
                    0.8,
                    "2024-01-01T00:00:00Z",
                    "2024-01-01T00:00:00Z",
                ),
            )
            conn.commit()
        db.close()

        # Should not crash
        csv_path = tmp_path / "null.csv"
        count = export_to_csv(db_path, str(csv_path))
        assert count == 1

        json_path = tmp_path / "null.json"
        count = export_to_csl_json(db_path, str(json_path))
        assert count == 1

    def test_export_overwrites_existing_file(self, seeded_db, tmp_path):
        """Export overwrites an existing file without error."""
        output = tmp_path / "overwrite.csv"

        # Write some garbage first
        output.write_text("garbage data")

        count = export_to_csv(seeded_db, str(output))
        assert count == 3

        # Verify it's a valid CSV now
        with open(output, "r", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
        assert len(rows) == 3

    def test_multiple_exports_produce_same_result(self, seeded_db, tmp_path):
        """Repeated exports produce identical output."""
        output1 = tmp_path / "export1.csv"
        output2 = tmp_path / "export2.csv"

        export_to_csv(seeded_db, str(output1))
        export_to_csv(seeded_db, str(output2))

        assert output1.read_bytes() == output2.read_bytes(), (
            "Repeated exports should produce identical files"
        )

    def test_csl_json_no_empty_string_values(self, seeded_db, tmp_path):
        """CSL-JSON items do not contain keys with empty string values."""
        output = tmp_path / "no_empty.json"
        export_to_csl_json(seeded_db, str(output))

        data = json.loads(output.read_text(encoding="utf-8"))
        for item in data:
            for key, value in item.items():
                if isinstance(value, str):
                    assert value != "", (
                        f"CSL item '{item.get('id')}' has empty string for key '{key}'"
                    )

    def test_collection_with_empty_document_ids(self, tmp_path):
        """Export with a collection that has an empty document_ids list."""
        db_path = str(tmp_path / "empty_col.db")
        db = Database(db_path)
        db.initialize()

        with db.connection() as conn:
            conn.execute(
                """INSERT INTO documents
                   (id, file_path, file_hash, file_size, title,
                    page_count, extraction_quality, indexed_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "doc-x",
                    "/papers/x.pdf",
                    "x" * 64,
                    1000,
                    "Test Doc",
                    5,
                    0.9,
                    "2024-01-01T00:00:00Z",
                    "2024-01-01T00:00:00Z",
                ),
            )
            conn.execute(
                """INSERT INTO collections
                   (id, name, description, document_ids, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    "col-empty",
                    "Empty Collection",
                    "No documents",
                    "[]",
                    "2024-01-01T00:00:00Z",
                    "2024-01-01T00:00:00Z",
                ),
            )
            conn.commit()
        db.close()

        csv_path = tmp_path / "empty_col.csv"
        count = export_to_csv(db_path, str(csv_path), collection_id="col-empty")
        assert count == 0, "Empty collection should produce 0 exports"
