"""Collections manager — virtual shelves for organising documents.

Provides :class:`CollectionManager` which wraps the ``collections`` SQLite
table with a clean, typed API.  All methods accept and return Pydantic
:class:`~src.core.models.Collection` instances.

Usage::

    from src.core.database import Database
    from src.core.collections import CollectionManager

    db = Database("./data/library.db")
    db.initialize()

    mgr = CollectionManager(db)
    col = mgr.create("Machine Learning", description="Papers on ML")
    mgr.add_document(col.id, "doc-uuid-123")
    print(mgr.list_all())

    db.close()
"""

from __future__ import annotations

import json
import logging
from typing import Optional

from src.core.database import Database
from src.core.models import Collection

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CollectionError(Exception):
    """Base exception for collection operations."""


class CollectionNotFoundError(CollectionError):
    """Raised when a collection ID does not exist."""


class CollectionDuplicateError(CollectionError):
    """Raised when a collection name already exists."""


class DocumentAlreadyInCollectionError(CollectionError):
    """Raised when adding a document that is already in the collection."""


class DocumentNotInCollectionError(CollectionError):
    """Raised when removing a document that is not in the collection."""


# ---------------------------------------------------------------------------
# Row → Model helper
# ---------------------------------------------------------------------------


def _row_to_collection(row: "sqlite3.Row") -> Collection:
    """Convert a ``sqlite3.Row`` from the ``collections`` table to a
    :class:`Collection` Pydantic model.

    The ``document_ids`` column is stored as a JSON string in SQLite;
    Pydantic's ``_ensure_list`` validator handles deserialisation.
    """
    return Collection(
        id=row["id"],
        name=row["name"],
        description=row["description"],
        document_ids=json.loads(row["document_ids"]) if isinstance(row["document_ids"], str) else row["document_ids"] or [],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


# ---------------------------------------------------------------------------
# CollectionManager
# ---------------------------------------------------------------------------


class CollectionManager:
    """High-level CRUD operations for document collections (virtual shelves).

    Parameters
    ----------
    db:
        An initialised :class:`~src.core.database.Database` instance.
    """

    def __init__(self, db: Database) -> None:
        self._db = db

    # ------------------------------------------------------------------
    # Create
    # ------------------------------------------------------------------

    def create(self, name: str, *, description: Optional[str] = None) -> Collection:
        """Create a new collection.

        Parameters
        ----------
        name:
            Human-readable name.  Must be unique across all collections.
        description:
            Optional longer description.

        Returns
        -------
        Collection
            The newly created collection (with generated ``id`` and timestamps).

        Raises
        ------
        CollectionDuplicateError
            If a collection with the same ``name`` already exists.
        """
        collection = Collection(name=name, description=description)

        try:
            with self._db.connection() as conn:
                conn.execute(
                    """INSERT INTO collections (id, name, description, document_ids, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        collection.id,
                        collection.name,
                        collection.description,
                        json.dumps(collection.document_ids, ensure_ascii=False),
                        collection.created_at,
                        collection.updated_at,
                    ),
                )
                conn.commit()
        except Exception as exc:
            # SQLite UNIQUE constraint violation
            if "unique" in str(exc).lower() or "UNIQUE" in str(exc):
                raise CollectionDuplicateError(
                    f"A collection named '{name}' already exists."
                ) from exc
            raise

        logger.info("Created collection '%s' (id=%s)", name, collection.id)
        return collection

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def list_all(self) -> list[Collection]:
        """Return all collections, ordered by creation date (newest first).

        Returns
        -------
        list[Collection]
            All collections in the database.  Empty list if none exist.
        """
        rows = self._db.fetchall(
            "SELECT * FROM collections ORDER BY created_at DESC"
        )
        return [_row_to_collection(r) for r in rows]

    def get(self, collection_id: str) -> Collection:
        """Fetch a single collection by its ID.

        Parameters
        ----------
        collection_id:
            UUID of the collection.

        Returns
        -------
        Collection
            The matching collection.

        Raises
        ------
        CollectionNotFoundError
            If no collection with the given ID exists.
        """
        row = self._db.fetchone(
            "SELECT * FROM collections WHERE id = ?", (collection_id,)
        )
        if row is None:
            raise CollectionNotFoundError(
                f"Collection '{collection_id}' not found."
            )
        return _row_to_collection(row)

    def get_by_name(self, name: str) -> Optional[Collection]:
        """Look up a collection by its unique name.

        Parameters
        ----------
        name:
            The collection name to search for.

        Returns
        -------
        Collection or None
            The matching collection, or ``None`` if not found.
        """
        row = self._db.fetchone(
            "SELECT * FROM collections WHERE name = ?", (name,)
        )
        if row is None:
            return None
        return _row_to_collection(row)

    def list_documents(self, collection_id: str) -> list[str]:
        """Return the document IDs belonging to a collection.

        Parameters
        ----------
        collection_id:
            UUID of the collection.

        Returns
        -------
        list[str]
            Document UUIDs.  Empty list if the collection has no documents.

        Raises
        ------
        CollectionNotFoundError
            If the collection does not exist.
        """
        collection = self.get(collection_id)
        return collection.document_ids

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def add_document(self, collection_id: str, document_id: str) -> Collection:
        """Add a document to a collection.

        Idempotent in the sense that it validates the document isn't already
        present, raising an error rather than silently duplicating.

        Parameters
        ----------
        collection_id:
            UUID of the target collection.
        document_id:
            UUID of the document to add.

        Returns
        -------
        Collection
            The updated collection.

        Raises
        ------
        CollectionNotFoundError
            If the collection does not exist.
        DocumentAlreadyInCollectionError
            If the document is already a member of the collection.
        """
        collection = self.get(collection_id)

        if document_id in collection.document_ids:
            raise DocumentAlreadyInCollectionError(
                f"Document '{document_id}' is already in collection '{collection.name}'."
            )

        updated_ids = collection.document_ids + [document_id]
        self._update_document_ids(collection.id, updated_ids)

        logger.info(
            "Added document %s to collection '%s' (%s)",
            document_id,
            collection.name,
            collection.id,
        )
        return self.get(collection.id)

    def remove_document(self, collection_id: str, document_id: str) -> Collection:
        """Remove a document from a collection.

        Parameters
        ----------
        collection_id:
            UUID of the target collection.
        document_id:
            UUID of the document to remove.

        Returns
        -------
        Collection
            The updated collection.

        Raises
        ------
        CollectionNotFoundError
            If the collection does not exist.
        DocumentNotInCollectionError
            If the document is not a member of the collection.
        """
        collection = self.get(collection_id)

        if document_id not in collection.document_ids:
            raise DocumentNotInCollectionError(
                f"Document '{document_id}' is not in collection '{collection.name}'."
            )

        updated_ids = [did for did in collection.document_ids if did != document_id]
        self._update_document_ids(collection.id, updated_ids)

        logger.info(
            "Removed document %s from collection '%s' (%s)",
            document_id,
            collection.name,
            collection.id,
        )
        return self.get(collection.id)

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete(self, collection_id: str) -> None:
        """Permanently delete a collection.

        This removes the collection record but does **not** delete the
        documents themselves.

        Parameters
        ----------
        collection_id:
            UUID of the collection to delete.

        Raises
        ------
        CollectionNotFoundError
            If the collection does not exist.
        """
        # Validate existence first
        self.get(collection_id)

        with self._db.connection() as conn:
            conn.execute(
                "DELETE FROM collections WHERE id = ?", (collection_id,)
            )
            conn.commit()

        logger.info("Deleted collection %s", collection_id)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_document_ids(
        self, collection_id: str, document_ids: list[str]
    ) -> None:
        """Persist an updated ``document_ids`` list for a collection."""
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc).isoformat()
        with self._db.connection() as conn:
            conn.execute(
                """UPDATE collections
                   SET document_ids = ?, updated_at = ?
                   WHERE id = ?""",
                (json.dumps(document_ids, ensure_ascii=False), now, collection_id),
            )
            conn.commit()
