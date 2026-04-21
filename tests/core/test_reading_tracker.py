"""Tests for the ReadingTracker module.

Tests cover:
  - update_status: transitions, timestamps, notes, ratings
  - get_status: retrieval of single document status
  - list_by_status: filtering and ordering
  - get_stats: aggregate statistics
  - Edge cases: invalid status, invalid rating, untracked docs
"""

from __future__ import annotations

import os
import sys
import uuid

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from core.database import Database
from core.models import ReadingState
from core.reading_tracker import ReadingEntry, ReadingStats, ReadingTracker


# ==================================================================
# Fixtures
# ==================================================================


@pytest.fixture
def db(tmp_path):
    """Create a temporary database with schema initialized."""
    db_path = tmp_path / "test.db"
    database = Database(str(db_path))
    database.initialize()
    yield database
    database.close()


@pytest.fixture
def tracker(db):
    """Create a ReadingTracker with a temp database."""
    return ReadingTracker(db)


@pytest.fixture
def doc_id(db):
    """Insert a minimal document and return its ID."""
    from core.models import Document
    import json
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc).isoformat()
    doc_id = str(uuid.uuid4())

    with db.connection() as conn:
        conn.execute(
            """INSERT INTO documents
               (id, file_path, file_hash, file_size, indexed_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (doc_id, f"/tmp/test_{doc_id}.pdf", f"hash_{doc_id}", 1024, now, now),
        )
        conn.commit()
    return doc_id


def _insert_doc(db, doc_id=None):
    """Helper: insert a document row and return its ID."""
    from datetime import datetime, timezone

    if doc_id is None:
        doc_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    with db.connection() as conn:
        conn.execute(
            """INSERT INTO documents
               (id, file_path, file_hash, file_size, indexed_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (doc_id, f"/tmp/test_{doc_id}.pdf", f"hash_{doc_id}", 1024, now, now),
        )
        conn.commit()
    return doc_id


# ==================================================================
# update_status tests
# ==================================================================


class TestUpdateStatus:
    def test_mark_reading_sets_started_at(self, tracker, db):
        doc_id = _insert_doc(db)
        entry = tracker.update_status(doc_id, "reading")
        assert entry.status == "reading"
        assert entry.started_at is not None
        assert entry.completed_at is None

    def test_mark_read_sets_both_timestamps(self, tracker, db):
        doc_id = _insert_doc(db)
        entry = tracker.update_status(doc_id, "read")
        assert entry.status == "read"
        assert entry.started_at is not None
        assert entry.completed_at is not None

    def test_reading_then_read(self, tracker, db):
        doc_id = _insert_doc(db)
        tracker.update_status(doc_id, "reading")
        entry = tracker.update_status(doc_id, "read")
        assert entry.status == "read"
        assert entry.started_at is not None
        assert entry.completed_at is not None

    def test_reading_preserves_started_at(self, tracker, db):
        doc_id = _insert_doc(db)
        first = tracker.update_status(doc_id, "reading")
        first_started = first.started_at

        import time
        time.sleep(0.01)  # Ensure time has passed

        # Re-mark as reading — started_at should NOT change
        second = tracker.update_status(doc_id, "reading")
        assert second.started_at == first_started

    def test_mark_unread_clears_timestamps(self, tracker, db):
        doc_id = _insert_doc(db)
        tracker.update_status(doc_id, "reading")
        tracker.update_status(doc_id, "read")
        entry = tracker.update_status(doc_id, "unread")
        assert entry.status == "unread"
        assert entry.started_at is None
        assert entry.completed_at is None

    def test_notes_are_stored(self, tracker, db):
        doc_id = _insert_doc(db)
        entry = tracker.update_status(doc_id, "reading", notes="Chapter 3")
        assert entry.notes == "Chapter 3"

    def test_notes_preserved_on_subsequent_update(self, tracker, db):
        doc_id = _insert_doc(db)
        tracker.update_status(doc_id, "reading", notes="Chapter 3")
        entry = tracker.update_status(doc_id, "read")
        assert entry.notes == "Chapter 3"

    def test_notes_overwritten_explicitly(self, tracker, db):
        doc_id = _insert_doc(db)
        tracker.update_status(doc_id, "reading", notes="Old note")
        entry = tracker.update_status(doc_id, "read", notes="New note")
        assert entry.notes == "New note"

    def test_rating_stored_on_read(self, tracker, db):
        doc_id = _insert_doc(db)
        entry = tracker.update_status(doc_id, "read", rating=5)
        assert entry.rating == 5

    def test_rating_preserved_on_subsequent_update(self, tracker, db):
        doc_id = _insert_doc(db)
        tracker.update_status(doc_id, "read", rating=4)
        entry = tracker.update_status(doc_id, "unread")
        # Rating preserved even when going back to unread
        assert entry.rating == 4

    def test_rating_overwritten(self, tracker, db):
        doc_id = _insert_doc(db)
        tracker.update_status(doc_id, "read", rating=3)
        entry = tracker.update_status(doc_id, "read", rating=5)
        assert entry.rating == 5

    def test_invalid_status_raises(self, tracker, doc_id):
        with pytest.raises(ValueError, match="Invalid reading status"):
            tracker.update_status(doc_id, "unknown")

    def test_rating_below_range_raises(self, tracker, db):
        doc_id = _insert_doc(db)
        with pytest.raises(ValueError, match="Rating must be between 1 and 5"):
            tracker.update_status(doc_id, "read", rating=0)

    def test_rating_above_range_raises(self, tracker, db):
        doc_id = _insert_doc(db)
        with pytest.raises(ValueError, match="Rating must be between 1 and 5"):
            tracker.update_status(doc_id, "read", rating=6)

    def test_fast_forward_unread_to_read(self, tracker, db):
        doc_id = _insert_doc(db)
        entry = tracker.update_status(doc_id, "read")
        assert entry.status == "read"
        assert entry.started_at is not None
        assert entry.completed_at is not None

    def test_back_to_reading_clears_completed_at(self, tracker, db):
        doc_id = _insert_doc(db)
        tracker.update_status(doc_id, "read")
        entry = tracker.update_status(doc_id, "reading")
        assert entry.status == "reading"
        assert entry.completed_at is None
        assert entry.started_at is not None

    def test_empty_string_clears_notes(self, tracker, db):
        doc_id = _insert_doc(db)
        tracker.update_status(doc_id, "reading", notes="Some note")
        entry = tracker.update_status(doc_id, "reading", notes="")
        assert entry.notes == ""


# ==================================================================
# get_status tests
# ==================================================================


class TestGetStatus:
    def test_returns_none_for_untracked(self, tracker):
        result = tracker.get_status("nonexistent-id")
        assert result is None

    def test_returns_entry_after_update(self, tracker, db):
        doc_id = _insert_doc(db)
        tracker.update_status(doc_id, "reading")
        entry = tracker.get_status(doc_id)
        assert entry is not None
        assert entry.document_id == doc_id
        assert entry.status == "reading"

    def test_reflects_latest_update(self, tracker, db):
        doc_id = _insert_doc(db)
        tracker.update_status(doc_id, "reading")
        tracker.update_status(doc_id, "read", rating=4)
        entry = tracker.get_status(doc_id)
        assert entry.status == "read"
        assert entry.rating == 4


# ==================================================================
# list_by_status tests
# ==================================================================


class TestListByStatus:
    def test_empty_database(self, tracker):
        result = tracker.list_by_status()
        assert result == []

    def test_filters_by_status(self, tracker, db):
        d1 = _insert_doc(db)
        d2 = _insert_doc(db)
        d3 = _insert_doc(db)
        tracker.update_status(d1, "unread")
        tracker.update_status(d2, "reading")
        tracker.update_status(d3, "read")

        reading = tracker.list_by_status("reading")
        assert len(reading) == 1
        assert reading[0].document_id == d2

    def test_all_without_filter(self, tracker, db):
        d1 = _insert_doc(db)
        d2 = _insert_doc(db)
        tracker.update_status(d1, "reading")
        tracker.update_status(d2, "read")

        all_entries = tracker.list_by_status()
        assert len(all_entries) == 2

    def test_invalid_status_filter_raises(self, tracker):
        with pytest.raises(ValueError, match="Invalid reading status"):
            tracker.list_by_status("invalid")

    def test_ordered_by_updated_at_desc(self, tracker, db):
        d1 = _insert_doc(db)
        d2 = _insert_doc(db)
        tracker.update_status(d1, "reading")
        tracker.update_status(d2, "reading")
        entries = tracker.list_by_status("reading")
        # Most recently updated should be first
        assert entries[0].document_id == d2
        assert entries[1].document_id == d1


# ==================================================================
# get_stats tests
# ==================================================================


class TestGetStats:
    def test_empty_database(self, tracker):
        stats = tracker.get_stats()
        assert stats.unread == 0
        assert stats.reading == 0
        assert stats.read == 0
        assert stats.total == 0
        assert stats.completion_rate == 0.0

    def test_counts_across_statuses(self, tracker, db):
        d1 = _insert_doc(db)
        d2 = _insert_doc(db)
        d3 = _insert_doc(db)
        d4 = _insert_doc(db)
        tracker.update_status(d1, "unread")
        tracker.update_status(d2, "reading")
        tracker.update_status(d3, "reading")
        tracker.update_status(d4, "read")

        stats = tracker.get_stats()
        assert stats.unread == 1
        assert stats.reading == 2
        assert stats.read == 1
        assert stats.total == 4

    def test_completion_rate(self, tracker, db):
        d1 = _insert_doc(db)
        d2 = _insert_doc(db)
        d3 = _insert_doc(db)
        d4 = _insert_doc(db)
        tracker.update_status(d1, "read")
        tracker.update_status(d2, "read")
        tracker.update_status(d3, "reading")
        tracker.update_status(d4, "unread")

        stats = tracker.get_stats()
        assert stats.completion_rate == 0.5  # 2/4

    def test_reflects_transitions(self, tracker, db):
        d1 = _insert_doc(db)
        d2 = _insert_doc(db)
        tracker.update_status(d1, "reading")
        tracker.update_status(d2, "read")

        stats = tracker.get_stats()
        assert stats.reading == 1
        assert stats.read == 1

        # Transition reading → read
        tracker.update_status(d1, "read")
        stats = tracker.get_stats()
        assert stats.reading == 0
        assert stats.read == 2
        assert stats.completion_rate == 1.0


# ==================================================================
# ReadingStats dataclass tests
# ==================================================================


class TestReadingStatsDataclass:
    def test_total_property(self):
        stats = ReadingStats(unread=5, reading=3, read=2)
        assert stats.total == 10

    def test_completion_rate_zero_total(self):
        stats = ReadingStats()
        assert stats.completion_rate == 0.0

    def test_completion_rate_all_read(self):
        stats = ReadingStats(read=10)
        assert stats.completion_rate == 1.0


# ==================================================================
# ReadingEntry dataclass tests
# ==================================================================


class TestReadingEntryDataclass:
    def test_defaults(self):
        entry = ReadingEntry(document_id="abc", status="unread")
        assert entry.started_at is None
        assert entry.completed_at is None
        assert entry.notes is None
        assert entry.rating is None
        assert entry.updated_at is None
