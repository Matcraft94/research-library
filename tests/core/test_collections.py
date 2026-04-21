"""Tests for the CollectionManager and collection CLI commands.

Tests cover:
  - CollectionManager CRUD (create, list_all, get, add_document, remove_document, delete)
  - Error cases (duplicate name, not found, already in collection, not in collection)
  - CLI commands via Typer's CliRunner
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from src.cli.main import app
from src.core.collections import (
    CollectionManager,
    CollectionNotFoundError,
    CollectionDuplicateError,
    DocumentAlreadyInCollectionError,
    DocumentNotInCollectionError,
)
from src.core.database import Database
from src.core.models import Collection

runner = CliRunner()

# Pattern to extract UUID from Rich panel output
_UUID_RE = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
)


def _extract_col_id(output: str) -> str:
    """Extract the first UUID from CLI output."""
    match = _UUID_RE.search(output)
    assert match, f"No UUID found in output:\n{output}"
    return match.group(0)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db(tmp_path):
    """Create a temporary database and return an initialised Database."""
    db_path = tmp_path / "test_collections.db"
    database = Database(str(db_path))
    database.initialize()
    yield database
    database.close()


@pytest.fixture
def mgr(db):
    """Return a CollectionManager backed by the test database."""
    return CollectionManager(db)


@pytest.fixture
def populated_mgr(mgr):
    """Return a CollectionManager with a sample collection already created."""
    mgr.create("Machine Learning", description="ML papers")
    return mgr


@pytest.fixture
def tmp_db_path(tmp_path):
    """Return the path to a temporary initialised database."""
    db_path = tmp_path / "test.db"
    db = Database(str(db_path))
    db.initialize()
    db.close()
    return str(db_path)


# ---------------------------------------------------------------------------
# CollectionManager — Create
# ---------------------------------------------------------------------------


class TestCollectionManagerCreate:
    """Tests for CollectionManager.create()."""

    def test_create_basic(self, mgr):
        """Create a collection with name only."""
        col = mgr.create("Test Collection")
        assert col.name == "Test Collection"
        assert col.description is None
        assert col.document_ids == []
        assert col.id  # UUID generated
        assert col.created_at
        assert col.updated_at

    def test_create_with_description(self, mgr):
        """Create a collection with a description."""
        col = mgr.create("Papers", description="Academic papers")
        assert col.description == "Academic papers"

    def test_create_duplicate_name_raises(self, mgr):
        """Creating a collection with a duplicate name raises CollectionDuplicateError."""
        mgr.create("Unique Name")
        with pytest.raises(CollectionDuplicateError, match="already exists"):
            mgr.create("Unique Name")

    def test_create_persists_to_db(self, mgr):
        """Created collection is retrievable from the database."""
        col = mgr.create("Persisted")
        fetched = mgr.get(col.id)
        assert fetched.name == "Persisted"

    def test_create_empty_name_raises_validation(self, mgr):
        """Empty name fails Pydantic validation."""
        with pytest.raises(Exception):
            mgr.create("")


# ---------------------------------------------------------------------------
# CollectionManager — Read
# ---------------------------------------------------------------------------


class TestCollectionManagerRead:
    """Tests for CollectionManager list/get methods."""

    def test_list_all_empty(self, mgr):
        """list_all returns empty list when no collections exist."""
        assert mgr.list_all() == []

    def test_list_all_returns_collections(self, populated_mgr):
        """list_all returns all created collections."""
        cols = populated_mgr.list_all()
        assert len(cols) == 1
        assert cols[0].name == "Machine Learning"

    def test_list_all_ordered_by_created_at_desc(self, mgr):
        """list_all returns collections newest-first."""
        mgr.create("First")
        mgr.create("Second")
        mgr.create("Third")
        cols = mgr.list_all()
        assert len(cols) == 3
        assert cols[0].name == "Third"
        assert cols[2].name == "First"

    def test_get_existing(self, populated_mgr):
        """get() returns the correct collection."""
        all_cols = populated_mgr.list_all()
        col = all_cols[0]
        fetched = populated_mgr.get(col.id)
        assert fetched.name == "Machine Learning"
        assert fetched.description == "ML papers"

    def test_get_nonexistent_raises(self, mgr):
        """get() raises CollectionNotFoundError for missing ID."""
        with pytest.raises(CollectionNotFoundError, match="not found"):
            mgr.get("nonexistent-uuid")

    def test_get_by_name_existing(self, populated_mgr):
        """get_by_name() returns the matching collection."""
        col = populated_mgr.get_by_name("Machine Learning")
        assert col is not None
        assert col.description == "ML papers"

    def test_get_by_name_nonexistent(self, mgr):
        """get_by_name() returns None for missing name."""
        assert mgr.get_by_name("Does Not Exist") is None

    def test_list_documents_empty(self, populated_mgr):
        """list_documents returns empty list for a new collection."""
        col = populated_mgr.list_all()[0]
        assert populated_mgr.list_documents(col.id) == []

    def test_list_documents_nonexistent_collection_raises(self, mgr):
        """list_documents raises if the collection doesn't exist."""
        with pytest.raises(CollectionNotFoundError):
            mgr.list_documents("bad-uuid")


# ---------------------------------------------------------------------------
# CollectionManager — Update (add/remove documents)
# ---------------------------------------------------------------------------


class TestCollectionManagerAddDocument:
    """Tests for CollectionManager.add_document()."""

    def test_add_document_success(self, populated_mgr):
        """Adding a document to a collection works."""
        col = populated_mgr.list_all()[0]
        updated = populated_mgr.add_document(col.id, "doc-001")
        assert "doc-001" in updated.document_ids
        assert len(updated.document_ids) == 1

    def test_add_multiple_documents(self, populated_mgr):
        """Adding multiple documents works."""
        col = populated_mgr.list_all()[0]
        populated_mgr.add_document(col.id, "doc-001")
        updated = populated_mgr.add_document(col.id, "doc-002")
        assert len(updated.document_ids) == 2
        assert "doc-001" in updated.document_ids
        assert "doc-002" in updated.document_ids

    def test_add_duplicate_document_raises(self, populated_mgr):
        """Adding the same document twice raises DocumentAlreadyInCollectionError."""
        col = populated_mgr.list_all()[0]
        populated_mgr.add_document(col.id, "doc-001")
        with pytest.raises(DocumentAlreadyInCollectionError):
            populated_mgr.add_document(col.id, "doc-001")

    def test_add_document_nonexistent_collection_raises(self, mgr):
        """Adding to a non-existent collection raises CollectionNotFoundError."""
        with pytest.raises(CollectionNotFoundError):
            mgr.add_document("bad-uuid", "doc-001")

    def test_add_document_updates_timestamp(self, populated_mgr):
        """Adding a document updates the updated_at timestamp."""
        col = populated_mgr.list_all()[0]
        original_updated = col.updated_at
        # Small delay to ensure timestamp differs
        import time
        time.sleep(0.01)
        updated = populated_mgr.add_document(col.id, "doc-001")
        assert updated.updated_at >= original_updated


class TestCollectionManagerRemoveDocument:
    """Tests for CollectionManager.remove_document()."""

    def test_remove_document_success(self, populated_mgr):
        """Removing a document from a collection works."""
        col = populated_mgr.list_all()[0]
        populated_mgr.add_document(col.id, "doc-001")
        populated_mgr.add_document(col.id, "doc-002")
        updated = populated_mgr.remove_document(col.id, "doc-001")
        assert "doc-001" not in updated.document_ids
        assert "doc-002" in updated.document_ids

    def test_remove_last_document(self, populated_mgr):
        """Removing the last document leaves an empty list."""
        col = populated_mgr.list_all()[0]
        populated_mgr.add_document(col.id, "doc-001")
        updated = populated_mgr.remove_document(col.id, "doc-001")
        assert updated.document_ids == []

    def test_remove_nonexistent_document_raises(self, populated_mgr):
        """Removing a document not in the collection raises DocumentNotInCollectionError."""
        col = populated_mgr.list_all()[0]
        with pytest.raises(DocumentNotInCollectionError):
            populated_mgr.remove_document(col.id, "doc-999")

    def test_remove_from_nonexistent_collection_raises(self, mgr):
        """Removing from a non-existent collection raises CollectionNotFoundError."""
        with pytest.raises(CollectionNotFoundError):
            mgr.remove_document("bad-uuid", "doc-001")


# ---------------------------------------------------------------------------
# CollectionManager — Delete
# ---------------------------------------------------------------------------


class TestCollectionManagerDelete:
    """Tests for CollectionManager.delete()."""

    def test_delete_success(self, populated_mgr):
        """Deleting a collection removes it from the database."""
        col = populated_mgr.list_all()[0]
        populated_mgr.delete(col.id)
        assert populated_mgr.list_all() == []

    def test_delete_nonexistent_raises(self, mgr):
        """Deleting a non-existent collection raises CollectionNotFoundError."""
        with pytest.raises(CollectionNotFoundError):
            mgr.delete("bad-uuid")

    def test_delete_does_not_affect_other_collections(self, mgr):
        """Deleting one collection leaves others intact."""
        mgr.create("Keep This")
        col2 = mgr.create("Delete This")
        mgr.delete(col2.id)
        remaining = mgr.list_all()
        assert len(remaining) == 1
        assert remaining[0].name == "Keep This"


# ---------------------------------------------------------------------------
# CLI — rl collection create
# ---------------------------------------------------------------------------


class TestCLICollectionCreate:
    """Tests for ``rl collection create``."""

    def test_create_basic(self, tmp_db_path):
        """Create a collection with just a name."""
        result = runner.invoke(
            app, ["collection", "create", "Test Col", "--db", tmp_db_path]
        )
        assert result.exit_code == 0
        assert "Test Col" in result.output
        assert "Created" in result.output

    def test_create_with_description(self, tmp_db_path):
        """Create a collection with name and description."""
        result = runner.invoke(
            app,
            [
                "collection", "create", "My Papers",
                "--description", "Academic papers",
                "--db", tmp_db_path,
            ],
        )
        assert result.exit_code == 0
        assert "My Papers" in result.output
        assert "Academic papers" in result.output

    def test_create_duplicate_shows_error(self, tmp_db_path):
        """Creating a duplicate name shows an error."""
        runner.invoke(
            app, ["collection", "create", "Unique", "--db", tmp_db_path]
        )
        result = runner.invoke(
            app, ["collection", "create", "Unique", "--db", tmp_db_path]
        )
        assert result.exit_code == 1
        assert "already exists" in result.output


# ---------------------------------------------------------------------------
# CLI — rl collection list
# ---------------------------------------------------------------------------


class TestCLICollectionList:
    """Tests for ``rl collection list``."""

    def test_list_empty(self, tmp_db_path):
        """Listing when no collections exist shows appropriate message."""
        result = runner.invoke(
            app, ["collection", "list", "--db", tmp_db_path]
        )
        assert result.exit_code == 0
        assert "No collections" in result.output

    def test_list_shows_collections(self, tmp_db_path):
        """Listing shows created collections."""
        runner.invoke(
            app, ["collection", "create", "ML Papers", "--db", tmp_db_path]
        )
        result = runner.invoke(
            app, ["collection", "list", "--db", tmp_db_path]
        )
        assert result.exit_code == 0
        assert "ML Papers" in result.output


# ---------------------------------------------------------------------------
# CLI — rl collection add
# ---------------------------------------------------------------------------


class TestCLICollectionAdd:
    """Tests for ``rl collection add``."""

    def test_add_success(self, tmp_db_path):
        """Adding a document to a collection works."""
        # Create collection
        create_result = runner.invoke(
            app, ["collection", "create", "My Col", "--db", tmp_db_path]
        )
        assert create_result.exit_code == 0

        col_id = _extract_col_id(create_result.output)

        # Add document
        result = runner.invoke(
            app, ["collection", "add", col_id, "doc-001", "--db", tmp_db_path]
        )
        assert result.exit_code == 0
        assert "Added" in result.output or "doc-001" in result.output

    def test_add_nonexistent_collection(self, tmp_db_path):
        """Adding to non-existent collection shows error."""
        result = runner.invoke(
            app, ["collection", "add", "bad-uuid", "doc-001", "--db", tmp_db_path]
        )
        assert result.exit_code == 1
        assert "not found" in result.output.lower()

    def test_add_duplicate_document(self, tmp_db_path):
        """Adding the same document twice shows error."""
        create_result = runner.invoke(
            app, ["collection", "create", "Test", "--db", tmp_db_path]
        )
        col_id = _extract_col_id(create_result.output)

        # First add succeeds
        runner.invoke(
            app, ["collection", "add", col_id, "doc-001", "--db", tmp_db_path]
        )
        # Second add fails
        result = runner.invoke(
            app, ["collection", "add", col_id, "doc-001", "--db", tmp_db_path]
        )
        assert result.exit_code == 1
        assert "already" in result.output.lower()


# ---------------------------------------------------------------------------
# CLI — rl collection remove
# ---------------------------------------------------------------------------


class TestCLICollectionRemove:
    """Tests for ``rl collection remove``."""

    def test_remove_success(self, tmp_db_path):
        """Removing a document from a collection works."""
        create_result = runner.invoke(
            app, ["collection", "create", "Test", "--db", tmp_db_path]
        )
        col_id = _extract_col_id(create_result.output)

        runner.invoke(
            app, ["collection", "add", col_id, "doc-001", "--db", tmp_db_path]
        )

        result = runner.invoke(
            app, ["collection", "remove", col_id, "doc-001", "--db", tmp_db_path]
        )
        assert result.exit_code == 0
        assert "Removed" in result.output or "removed" in result.output.lower()

    def test_remove_not_in_collection(self, tmp_db_path):
        """Removing a document not in the collection shows error."""
        create_result = runner.invoke(
            app, ["collection", "create", "Test", "--db", tmp_db_path]
        )
        col_id = _extract_col_id(create_result.output)

        result = runner.invoke(
            app, ["collection", "remove", col_id, "doc-999", "--db", tmp_db_path]
        )
        assert result.exit_code == 1


# ---------------------------------------------------------------------------
# CLI — rl collection show
# ---------------------------------------------------------------------------


class TestCLICollectionShow:
    """Tests for ``rl collection show``."""

    def test_show_existing(self, tmp_db_path):
        """Showing an existing collection displays details."""
        create_result = runner.invoke(
            app, ["collection", "create", "ML", "--description", "Machine Learning", "--db", tmp_db_path]
        )
        col_id = _extract_col_id(create_result.output)

        result = runner.invoke(
            app, ["collection", "show", col_id, "--db", tmp_db_path]
        )
        assert result.exit_code == 0
        assert "ML" in result.output
        assert "Machine Learning" in result.output

    def test_show_nonexistent(self, tmp_db_path):
        """Showing a non-existent collection shows error."""
        result = runner.invoke(
            app, ["collection", "show", "bad-uuid", "--db", tmp_db_path]
        )
        assert result.exit_code == 1
        assert "not found" in result.output.lower()


# ---------------------------------------------------------------------------
# CLI — rl collection delete
# ---------------------------------------------------------------------------


class TestCLICollectionDelete:
    """Tests for ``rl collection delete``."""

    def test_delete_success(self, tmp_db_path):
        """Deleting a collection works."""
        create_result = runner.invoke(
            app, ["collection", "create", "Delete Me", "--db", tmp_db_path]
        )
        col_id = _extract_col_id(create_result.output)

        result = runner.invoke(
            app, ["collection", "delete", col_id, "--db", tmp_db_path]
        )
        assert result.exit_code == 0
        assert "Deleted" in result.output or "deleted" in result.output.lower()

    def test_delete_nonexistent(self, tmp_db_path):
        """Deleting a non-existent collection shows error."""
        result = runner.invoke(
            app, ["collection", "delete", "bad-uuid", "--db", tmp_db_path]
        )
        assert result.exit_code == 1
        assert "not found" in result.output.lower()
