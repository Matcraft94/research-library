"""Tests for database schema migration and initialization.

Ensures that Database.initialize() creates all required tables including
concepts tables, and that schema migration handles missing columns gracefully.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from src.core.database import Database


class TestSchemaInitialization:
    """Test that Database.initialize() creates all required tables."""

    def test_initialize_creates_documents_table(self, tmp_path: Path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        with db.connection() as conn:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='documents'"
            )
            assert cursor.fetchone() is not None

    def test_initialize_creates_chunks_table(self, tmp_path: Path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        with db.connection() as conn:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='chunks'"
            )
            assert cursor.fetchone() is not None

    def test_initialize_creates_quotes_table(self, tmp_path: Path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        with db.connection() as conn:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='quotes'"
            )
            assert cursor.fetchone() is not None

    def test_initialize_creates_collections_table(self, tmp_path: Path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        with db.connection() as conn:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='collections'"
            )
            assert cursor.fetchone() is not None

    def test_initialize_creates_reading_status_table(self, tmp_path: Path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        with db.connection() as conn:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='reading_status'"
            )
            assert cursor.fetchone() is not None

    def test_initialize_creates_concepts_table(self, tmp_path: Path):
        """Concepts table should be created by initialize()."""
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        with db.connection() as conn:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='concepts'"
            )
            assert cursor.fetchone() is not None

    def test_initialize_creates_concept_document_map_table(self, tmp_path: Path):
        """Concept-document mapping table should be created by initialize()."""
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        with db.connection() as conn:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='concept_document_map'"
            )
            assert cursor.fetchone() is not None

    def test_initialize_creates_concept_edges_table(self, tmp_path: Path):
        """Concept edges table should be created by initialize()."""
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        with db.connection() as conn:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='concept_edges'"
            )
            assert cursor.fetchone() is not None

    def test_initialize_creates_fts_virtual_table(self, tmp_path: Path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        with db.connection() as conn:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='content_fts'"
            )
            assert cursor.fetchone() is not None

    def test_initialize_creates_indexes(self, tmp_path: Path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        with db.connection() as conn:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_concepts_name'"
            )
            assert cursor.fetchone() is not None

            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_cdm_document'"
            )
            assert cursor.fetchone() is not None


class TestSchemaMigration:
    """Test that _migrate_schema handles missing columns from older schemas."""

    def test_migration_adds_started_at_to_reading_status(self, tmp_path: Path):
        """If started_at is missing, migration should add it."""
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))

        # Create old schema without started_at
        conn = db.connect()
        conn.executescript("""
            CREATE TABLE reading_status (
                document_id TEXT PRIMARY KEY,
                status TEXT DEFAULT 'unread',
                updated_at TEXT NOT NULL
            );
        """)
        conn.commit()

        # Run migration
        db._migrate_schema(conn)

        # Verify column exists
        cursor = conn.execute("PRAGMA table_info(reading_status)")
        columns = [row[1] for row in cursor.fetchall()]
        assert "started_at" in columns

    def test_migration_adds_completed_at_to_reading_status(self, tmp_path: Path):
        """If completed_at is missing, migration should add it."""
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))

        conn = db.connect()
        conn.executescript("""
            CREATE TABLE reading_status (
                document_id TEXT PRIMARY KEY,
                status TEXT DEFAULT 'unread',
                updated_at TEXT NOT NULL
            );
        """)
        conn.commit()

        db._migrate_schema(conn)

        cursor = conn.execute("PRAGMA table_info(reading_status)")
        columns = [row[1] for row in cursor.fetchall()]
        assert "completed_at" in columns

    def test_migration_adds_notes_to_reading_status(self, tmp_path: Path):
        """If notes is missing, migration should add it."""
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))

        conn = db.connect()
        conn.executescript("""
            CREATE TABLE reading_status (
                document_id TEXT PRIMARY KEY,
                status TEXT DEFAULT 'unread',
                updated_at TEXT NOT NULL
            );
        """)
        conn.commit()

        db._migrate_schema(conn)

        cursor = conn.execute("PRAGMA table_info(reading_status)")
        columns = [row[1] for row in cursor.fetchall()]
        assert "notes" in columns

    def test_migration_adds_rating_to_reading_status(self, tmp_path: Path):
        """If rating is missing, migration should add it."""
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))

        conn = db.connect()
        conn.executescript("""
            CREATE TABLE reading_status (
                document_id TEXT PRIMARY KEY,
                status TEXT DEFAULT 'unread',
                updated_at TEXT NOT NULL
            );
        """)
        conn.commit()

        db._migrate_schema(conn)

        cursor = conn.execute("PRAGMA table_info(reading_status)")
        columns = [row[1] for row in cursor.fetchall()]
        assert "rating" in columns

    def test_migration_adds_progress_percent_to_reading_status(self, tmp_path: Path):
        """If progress_percent is missing, migration should add it."""
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))

        conn = db.connect()
        conn.executescript("""
            CREATE TABLE reading_status (
                document_id TEXT PRIMARY KEY,
                status TEXT DEFAULT 'unread',
                updated_at TEXT NOT NULL
            );
        """)
        conn.commit()

        db._migrate_schema(conn)

        cursor = conn.execute("PRAGMA table_info(reading_status)")
        columns = [row[1] for row in cursor.fetchall()]
        assert "progress_percent" in columns

    def test_migration_adds_last_page_to_reading_status(self, tmp_path: Path):
        """If last_page is missing, migration should add it."""
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))

        conn = db.connect()
        conn.executescript("""
            CREATE TABLE reading_status (
                document_id TEXT PRIMARY KEY,
                status TEXT DEFAULT 'unread',
                updated_at TEXT NOT NULL
            );
        """)
        conn.commit()

        db._migrate_schema(conn)

        cursor = conn.execute("PRAGMA table_info(reading_status)")
        columns = [row[1] for row in cursor.fetchall()]
        assert "last_page" in columns

    def test_migration_idempotent(self, tmp_path: Path):
        """Running migration twice should not fail."""
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        # Run migration again
        conn = db.connect()
        db._migrate_schema(conn)

        # Should not raise any errors
        assert True


class TestSearchResultModel:
    """Test that SearchResult model has correct attributes."""

    def test_search_result_has_page_attribute(self):
        from src.core.models import SearchResult

        result = SearchResult(
            chunk_id="test-1",
            document_id="doc-1",
            content="test content",
            score=0.95,
            page=42,
        )
        assert result.page == 42

    def test_search_result_has_content_attribute(self):
        from src.core.models import SearchResult

        result = SearchResult(
            chunk_id="test-1",
            document_id="doc-1",
            content="test content",
            score=0.95,
        )
        assert result.content == "test content"

    def test_search_result_no_page_start_attribute(self):
        """SearchResult should NOT have page_start (it's on Chunk)."""
        from src.core.models import SearchResult

        result = SearchResult(
            chunk_id="test-1",
            document_id="doc-1",
            content="test content",
            score=0.95,
        )
        assert not hasattr(result, 'page_start')

    def test_search_result_no_snippet_attribute(self):
        """SearchResult should NOT have snippet (it uses content)."""
        from src.core.models import SearchResult

        result = SearchResult(
            chunk_id="test-1",
            document_id="doc-1",
            content="test content",
            score=0.95,
        )
        assert not hasattr(result, 'snippet')