"""Reading status tracker for Research Library documents.

Manages per-document reading states (unread → reading → read) with
automatic timestamp management, optional notes and ratings, and
aggregated statistics.

Database schema (see ``reading_status`` table in :mod:`src.core.database`):

    document_id     TEXT PRIMARY KEY
    status          TEXT DEFAULT 'unread' CHECK('unread','reading','read')
    started_at      TEXT          -- auto-set when status → 'reading'
    completed_at    TEXT          -- auto-set when status → 'read'
    notes           TEXT          -- free-form user annotation
    rating          INTEGER       -- 1-5 star rating (only when 'read')
    updated_at      TEXT NOT NULL

Usage::

    from src.core.database import Database
    from src.core.reading_tracker import ReadingTracker

    db = Database("./data/library.db")
    db.initialize()

    tracker = ReadingTracker(db)
    tracker.update_status("doc-uuid", "reading", notes="Chapter 3")
    tracker.update_status("doc-uuid", "read", rating=5)

    stats = tracker.get_stats()
    print(stats)  # {"unread": 10, "reading": 3, "read": 7, "total": 20}
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from src.core.database import Database
from src.core.models import ReadingState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utcnow_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _validate_status(status: str) -> ReadingState:
    """Validate and convert a status string to a ReadingState enum.

    Parameters
    ----------
    status:
        One of ``"unread"``, ``"reading"``, ``"read"``.

    Returns
    -------
    ReadingState

    Raises
    ------
    ValueError
        If *status* is not a valid reading state.
    """
    try:
        return ReadingState(status)
    except ValueError:
        valid = ", ".join(s.value for s in ReadingState)
        raise ValueError(
            f"Invalid reading status '{status}'. Must be one of: {valid}"
        ) from None


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class ReadingStats:
    """Aggregated reading statistics across all documents."""

    unread: int = 0
    reading: int = 0
    read: int = 0

    @property
    def total(self) -> int:
        """Total number of tracked documents."""
        return self.unread + self.reading + self.read

    @property
    def completion_rate(self) -> float:
        """Fraction of tracked documents that have been fully read (0.0-1.0)."""
        if self.total == 0:
            return 0.0
        return self.read / self.total


@dataclass
class ReadingEntry:
    """A single document's reading status record."""

    document_id: str
    status: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    notes: Optional[str] = None
    rating: Optional[int] = None
    updated_at: Optional[str] = None


# ---------------------------------------------------------------------------
# ReadingTracker
# ---------------------------------------------------------------------------


class ReadingTracker:
    """Manage reading status for documents in the library.

    Parameters
    ----------
    db:
        Active :class:`Database` instance (must be initialized).
    """

    def __init__(self, db: Database) -> None:
        self._db = db

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update_status(
        self,
        document_id: str,
        status: str,
        *,
        notes: Optional[str] = None,
        rating: Optional[int] = None,
    ) -> ReadingEntry:
        """Set or update the reading status of a document.

        Timestamps are managed automatically:

        - **→ reading**: ``started_at`` is set to now (only if not already set).
        - **→ read**: ``completed_at`` is set to now. ``started_at`` is set if
          not already present (fast-forward from unread).
        - **→ unread**: Both ``started_at`` and ``completed_at`` are cleared.

        Parameters
        ----------
        document_id:
            UUID of the target document.
        status:
            Target status: ``"unread"``, ``"reading"``, or ``"read"``.
        notes:
            Optional free-form annotation. If ``None``, existing notes are
            preserved. Pass an empty string to clear notes.
        rating:
            Optional 1-5 rating. Typically used when marking as ``"read"``.

        Returns
        -------
        ReadingEntry
            The updated reading status record.

        Raises
        ------
        ValueError
            If *status* is invalid or *rating* is out of range.
        """
        state = _validate_status(status)

        if rating is not None and (rating < 1 or rating > 5):
            raise ValueError(f"Rating must be between 1 and 5, got {rating}")

        now = _utcnow_iso()

        # Fetch existing record (if any)
        existing = self._fetch_raw(document_id)

        if existing:
            # Determine timestamps based on transition
            started_at = existing["started_at"]
            completed_at = existing["completed_at"]
            existing_notes = existing["notes"]
            existing_rating = existing["rating"]

            if state == ReadingState.READING:
                # Set started_at only if transitioning from unread (no started_at yet)
                if not started_at:
                    started_at = now
                # Clear completed_at if going back to reading
                completed_at = None

            elif state == ReadingState.READ:
                # Set started_at if fast-forwarding from unread
                if not started_at:
                    started_at = now
                completed_at = now

            elif state == ReadingState.UNREAD:
                # Reset everything
                started_at = None
                completed_at = None

            # Merge notes: explicit param overwrites existing
            final_notes = notes if notes is not None else existing_notes
            # Merge rating: explicit param overwrites existing
            final_rating = rating if rating is not None else existing_rating

            self._update_row(
                document_id=document_id,
                status=state.value,
                started_at=started_at,
                completed_at=completed_at,
                notes=final_notes,
                rating=final_rating,
                updated_at=now,
            )
        else:
            # No existing record — create fresh
            started_at = None
            completed_at = None

            if state == ReadingState.READING:
                started_at = now
            elif state == ReadingState.READ:
                started_at = now
                completed_at = now

            self._insert_row(
                document_id=document_id,
                status=state.value,
                started_at=started_at,
                completed_at=completed_at,
                notes=notes,
                rating=rating,
                updated_at=now,
            )

        logger.info(
            "Updated reading status: doc=%s → %s", document_id[:8], state.value
        )

        return self.get_status(document_id)  # type: ignore[return-value]

    def get_status(self, document_id: str) -> Optional[ReadingEntry]:
        """Get the reading status for a specific document.

        Parameters
        ----------
        document_id:
            UUID of the target document.

        Returns
        -------
        ReadingEntry or None
            The reading status record, or ``None`` if the document has
            never been tracked.
        """
        row = self._fetch_raw(document_id)
        if row is None:
            return None
        return ReadingEntry(
            document_id=row["document_id"],
            status=row["status"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
            notes=row["notes"],
            rating=row["rating"],
            updated_at=row["updated_at"],
        )

    def list_by_status(
        self,
        status: Optional[str] = None,
    ) -> list[ReadingEntry]:
        """List documents by reading status.

        Parameters
        ----------
        status:
            Filter by reading state. If ``None``, return all tracked documents.

        Returns
        -------
        list[ReadingEntry]
            Matching documents, ordered by ``updated_at`` descending.
        """
        if status is not None:
            state = _validate_status(status)
            sql = """
                SELECT document_id, status, started_at, completed_at,
                       notes, rating, updated_at
                FROM reading_status
                WHERE status = ?
                ORDER BY updated_at DESC
            """
            rows = self._db.fetchall(sql, (state.value,))
        else:
            sql = """
                SELECT document_id, status, started_at, completed_at,
                       notes, rating, updated_at
                FROM reading_status
                ORDER BY updated_at DESC
            """
            rows = self._db.fetchall(sql)

        return [
            ReadingEntry(
                document_id=r["document_id"],
                status=r["status"],
                started_at=r["started_at"],
                completed_at=r["completed_at"],
                notes=r["notes"],
                rating=r["rating"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def get_stats(self) -> ReadingStats:
        """Compute aggregated reading statistics.

        Returns
        -------
        ReadingStats
            Counts per status plus total and completion rate.
        """
        rows = self._db.fetchall(
            "SELECT status, COUNT(*) AS cnt FROM reading_status GROUP BY status"
        )
        counts = {row["status"]: row["cnt"] for row in rows}
        return ReadingStats(
            unread=counts.get("unread", 0),
            reading=counts.get("reading", 0),
            read=counts.get("read", 0),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fetch_raw(self, document_id: str) -> Optional[dict]:
        """Fetch the raw database row for a document's reading status."""
        row = self._db.fetchone(
            """
            SELECT document_id, status, started_at, completed_at,
                   notes, rating, updated_at
            FROM reading_status
            WHERE document_id = ?
            """,
            (document_id,),
        )
        if row is None:
            return None
        return {
            "document_id": row["document_id"],
            "status": row["status"],
            "started_at": row["started_at"],
            "completed_at": row["completed_at"],
            "notes": row["notes"],
            "rating": row["rating"],
            "updated_at": row["updated_at"],
        }

    def _insert_row(
        self,
        document_id: str,
        status: str,
        started_at: Optional[str],
        completed_at: Optional[str],
        notes: Optional[str],
        rating: Optional[int],
        updated_at: str,
    ) -> None:
        """Insert a new reading_status row."""
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO reading_status
                    (document_id, status, started_at, completed_at,
                     notes, rating, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (document_id, status, started_at, completed_at, notes, rating, updated_at),
            )
            conn.commit()

    def _update_row(
        self,
        document_id: str,
        status: str,
        started_at: Optional[str],
        completed_at: Optional[str],
        notes: Optional[str],
        rating: Optional[int],
        updated_at: str,
    ) -> None:
        """Update an existing reading_status row."""
        with self._db.connection() as conn:
            conn.execute(
                """
                UPDATE reading_status
                SET status = ?, started_at = ?, completed_at = ?,
                    notes = ?, rating = ?, updated_at = ?
                WHERE document_id = ?
                """,
                (status, started_at, completed_at, notes, rating, updated_at, document_id),
            )
            conn.commit()
