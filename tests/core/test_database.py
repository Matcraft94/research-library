"""Tests for the Database class — connection management, batch operations,
transactions, and read-pool functionality.

The tests cover:
  - Backward-compatible API (connect, connection, execute, executemany, fetchone,
    fetchall, initialize, close, context-manager protocol)
  - Performance PRAGMAs (synchronous, cache_size, temp_store)
  - batch_insert — chunked executemany with progress callback
  - batch_select_in — WHERE IN … chunked queries
  - transaction — outer BEGIN/COMMIT and nested SAVEPOINT support
  - Read connection pool — acquire_read, fallback, lazy creation
"""

from __future__ import annotations

import sqlite3
import tempfile
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.core.database import Database


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    """Return a path to a temporary database file."""
    return tmp_path / "test.db"


@pytest.fixture()
def db(db_path: Path) -> Database:
    """Return an initialised Database and tear down after the test."""
    database = Database(db_path)
    database.initialize()
    yield database
    database.close()


@pytest.fixture()
def db_with_pool(db_path: Path) -> Database:
    """Return a Database with a 4-connection read pool."""
    database = Database(db_path, pool_size=4)
    database.initialize()
    yield database
    database.close()


def _insert_test_table(db: Database) -> None:
    """Create a simple test table for batch/transaction tests."""
    conn = db.connect()
    conn.executescript(
        "CREATE TABLE IF NOT EXISTS test_items "
        "(id INTEGER PRIMARY KEY, name TEXT, value INTEGER)"
    )


# ---------------------------------------------------------------------------
# Backward-compatible API tests
# ---------------------------------------------------------------------------


class TestBackwardCompat:
    """Ensure the existing public API still works after refactoring."""

    def test_connect_returns_connection(self, db: Database) -> None:
        conn = db.connect()
        assert isinstance(conn, sqlite3.Connection)

    def test_connect_is_idempotent(self, db: Database) -> None:
        c1 = db.connect()
        c2 = db.connect()
        assert c1 is c2

    def test_connection_context_manager(self, db: Database) -> None:
        with db.connection() as conn:
            assert isinstance(conn, sqlite3.Connection)

    def test_execute_and_fetchone(self, db: Database) -> None:
        db.execute(
            "INSERT INTO documents (id, file_path, file_hash, indexed_at, updated_at) "
            "VALUES (?, ?, ?, datetime('now'), datetime('now'))",
            ("doc1", "/path/doc1.pdf", "hash1"),
        )
        row = db.fetchone("SELECT id FROM documents WHERE id = ?", ("doc1",))
        assert row is not None
        assert row["id"] == "doc1"

    def test_execute_and_fetchall(self, db: Database) -> None:
        for i in range(3):
            db.execute(
                "INSERT INTO documents (id, file_path, file_hash, indexed_at, updated_at) "
                "VALUES (?, ?, ?, datetime('now'), datetime('now'))",
                (f"doc{i}", f"/path/{i}.pdf", f"hash{i}"),
            )
        rows = db.fetchall("SELECT id FROM documents ORDER BY id")
        assert len(rows) == 3

    def test_executemany(self, db: Database) -> None:
        rows = [
            (f"doc{i}", f"/path/{i}.pdf", f"hash{i}")
            for i in range(5)
        ]
        db.executemany(
            "INSERT INTO documents (id, file_path, file_hash, indexed_at, updated_at) "
            "VALUES (?, ?, ?, datetime('now'), datetime('now'))",
            rows,
        )
        result = db.fetchall("SELECT id FROM documents ORDER BY id")
        assert len(result) == 5

    def test_context_manager_protocol(self, db_path: Path) -> None:
        with Database(db_path) as database:
            database.initialize()
            conn = database.connect()
            assert isinstance(conn, sqlite3.Connection)
        # After __exit__, connection should be cleaned up
        assert database._conn is None

    def test_repr(self, db: Database) -> None:
        r = repr(db)
        assert "Database" in r
        assert "test.db" in r

    def test_initialize_creates_tables(self, db: Database) -> None:
        tables = db.fetchall(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
        table_names = {row["name"] for row in tables}
        assert "documents" in table_names
        assert "chunks" in table_names
        assert "quotes" in table_names
        assert "collections" in table_names
        assert "reading_status" in table_names
        assert "fts_chunk_map" in table_names


# ---------------------------------------------------------------------------
# Performance PRAGMAs
# ---------------------------------------------------------------------------


class TestPragmas:
    """Verify performance-related PRAGMAs are applied."""

    def test_journal_mode_wal(self, db: Database) -> None:
        row = db.fetchone("PRAGMA journal_mode")
        assert row["journal_mode"] == "wal"

    def test_synchronous_normal(self, db: Database) -> None:
        row = db.fetchone("PRAGMA synchronous")
        assert row["synchronous"] == 1  # NORMAL = 1

    def test_cache_size_set(self, db: Database) -> None:
        row = db.fetchone("PRAGMA cache_size")
        assert row["cache_size"] == -64000

    def test_temp_store_memory(self, db: Database) -> None:
        row = db.fetchone("PRAGMA temp_store")
        assert row["temp_store"] == 2  # MEMORY = 2

    def test_foreign_keys_on(self, db: Database) -> None:
        row = db.fetchone("PRAGMA foreign_keys")
        assert row["foreign_keys"] == 1

    def test_busy_timeout(self, db: Database) -> None:
        row = db.fetchone("PRAGMA busy_timeout")
        # PRAGMA busy_timeout returns a single integer column
        assert list(row)[0] == 5000


# ---------------------------------------------------------------------------
# batch_insert
# ---------------------------------------------------------------------------


class TestBatchInsert:
    """Tests for Database.batch_insert."""

    def test_empty_rows_returns_zero(self, db: Database) -> None:
        _insert_test_table(db)
        count = db.batch_insert("INSERT INTO test_items VALUES (?, ?, ?)", [])
        assert count == 0

    def test_inserts_all_rows(self, db: Database) -> None:
        _insert_test_table(db)
        rows = [(i, f"item-{i}", i * 10) for i in range(100)]
        count = db.batch_insert("INSERT INTO test_items VALUES (?, ?, ?)", rows)
        assert count == 100

        result = db.fetchall("SELECT * FROM test_items ORDER BY id")
        assert len(result) == 100
        assert result[0]["name"] == "item-0"
        assert result[99]["value"] == 990

    def test_chunk_size_respected(self, db: Database) -> None:
        """Verify rows are committed in chunks and progress callback fires."""
        _insert_test_table(db)

        progress_calls: list[tuple[int, int]] = []

        def on_chunk(done: int, total: int) -> None:
            progress_calls.append((done, total))

        rows = [(i, f"item-{i}", i) for i in range(25)]
        db.batch_insert(
            "INSERT INTO test_items VALUES (?, ?, ?)", rows,
            chunk_size=10, on_chunk=on_chunk,
        )

        # 25 items in chunks of 10 → 3 callbacks: 10, 20, 25
        assert len(progress_calls) == 3
        assert progress_calls[0] == (10, 25)
        assert progress_calls[1] == (20, 25)
        assert progress_calls[2] == (25, 25)

    def test_rollback_on_error(self, db: Database) -> None:
        """Error in batch_insert raises without final commit."""
        _insert_test_table(db)

        rows = [(1, "first", 10), (2, "second", 20)]
        db.batch_insert("INSERT INTO test_items VALUES (?, ?, ?)", rows)

        # Now try inserting with a duplicate id — should raise
        bad_rows = [(3, "third", 30), (1, "duplicate", 99)]
        with pytest.raises(sqlite3.IntegrityError):
            db.batch_insert("INSERT INTO test_items VALUES (?, ?, ?)", bad_rows)

        # The first batch was committed. The second batch failed before
        # its commit(), but Python's executemany may have applied some rows
        # to the connection's pending state. Either way, the duplicate row
        # is not present.
        result = db.fetchall("SELECT id FROM test_items ORDER BY id")
        assert 1 in [r["id"] for r in result]
        assert 2 in [r["id"] for r in result]
        # The original "first" row should not have been replaced
        row1 = db.fetchone("SELECT name FROM test_items WHERE id = 1")
        assert row1["name"] == "first"


# ---------------------------------------------------------------------------
# batch_select_in
# ---------------------------------------------------------------------------


class TestBatchSelectIn:
    """Tests for Database.batch_select_in."""

    def test_empty_values_returns_empty(self, db: Database) -> None:
        _insert_test_table(db)
        result = db.batch_select_in(
            "SELECT * FROM test_items WHERE id IN ({})", []
        )
        assert result == []

    def test_selects_matching_rows(self, db: Database) -> None:
        _insert_test_table(db)
        rows = [(i, f"item-{i}", i * 10) for i in range(20)]
        db.batch_insert("INSERT INTO test_items VALUES (?, ?, ?)", rows)

        result = db.batch_select_in(
            "SELECT name FROM test_items WHERE id IN ({}) ORDER BY name",
            [0, 5, 10, 15],
        )
        names = [r["name"] for r in result]
        assert names == ["item-0", "item-10", "item-15", "item-5"]

    def test_chunking_with_small_chunk_size(self, db: Database) -> None:
        """Ensure chunking works by using chunk_size=3."""
        _insert_test_table(db)
        rows = [(i, f"item-{i}", i) for i in range(10)]
        db.batch_insert("INSERT INTO test_items VALUES (?, ?, ?)", rows)

        result = db.batch_select_in(
            "SELECT id FROM test_items WHERE id IN ({}) ORDER BY id",
            list(range(10)),
            chunk_size=3,
        )
        ids = [r["id"] for r in result]
        assert sorted(ids) == list(range(10))

    def test_with_string_values(self, db: Database) -> None:
        """batch_select_in works with non-integer values too."""
        _insert_test_table(db)
        rows = [(i, f"item-{i}", i) for i in range(5)]
        db.batch_insert("INSERT INTO test_items VALUES (?, ?, ?)", rows)

        result = db.batch_select_in(
            "SELECT id FROM test_items WHERE name IN ({})",
            ["item-1", "item-3"],
        )
        ids = {r["id"] for r in result}
        assert ids == {1, 3}


# ---------------------------------------------------------------------------
# Transaction management
# ---------------------------------------------------------------------------


class TestTransaction:
    """Tests for Database.transaction context manager."""

    def test_outer_transaction_commits(self, db: Database) -> None:
        _insert_test_table(db)
        with db.transaction():
            db.execute("INSERT INTO test_items VALUES (1, 'a', 10)")
            db.execute("INSERT INTO test_items VALUES (2, 'b', 20)")

        rows = db.fetchall("SELECT id FROM test_items ORDER BY id")
        assert len(rows) == 2

    def test_outer_transaction_rollback_on_exception(self, db: Database) -> None:
        _insert_test_table(db)
        with pytest.raises(ValueError):
            with db.transaction():
                db.execute("INSERT INTO test_items VALUES (1, 'a', 10)")
                raise ValueError("boom")

        rows = db.fetchall("SELECT id FROM test_items")
        assert len(rows) == 0

    def test_nested_savepoint_commits(self, db: Database) -> None:
        _insert_test_table(db)
        with db.transaction():
            db.execute("INSERT INTO test_items VALUES (1, 'outer', 10)")
            with db.transaction():
                db.execute("INSERT INTO test_items VALUES (2, 'inner', 20)")

        rows = db.fetchall("SELECT id FROM test_items ORDER BY id")
        assert len(rows) == 2

    def test_nested_savepoint_rollback_doesnt_affect_outer(self, db: Database) -> None:
        _insert_test_table(db)
        with db.transaction():
            db.execute("INSERT INTO test_items VALUES (1, 'outer', 10)")
            with pytest.raises(RuntimeError):
                with db.transaction():
                    db.execute("INSERT INTO test_items VALUES (2, 'inner', 20)")
                    raise RuntimeError("inner fail")

        # Outer row should be committed
        rows = db.fetchall("SELECT id FROM test_items ORDER BY id")
        assert len(rows) == 1
        assert rows[0]["id"] == 1

    def test_triple_nested(self, db: Database) -> None:
        """Three levels of nesting."""
        _insert_test_table(db)
        with db.transaction():
            db.execute("INSERT INTO test_items VALUES (1, 'l1', 10)")
            with db.transaction():
                db.execute("INSERT INTO test_items VALUES (2, 'l2', 20)")
                with db.transaction():
                    db.execute("INSERT INTO test_items VALUES (3, 'l3', 30)")

        rows = db.fetchall("SELECT id FROM test_items ORDER BY id")
        assert len(rows) == 3

    def test_tx_depth_resets_after_error(self, db: Database) -> None:
        """Ensure _tx_depth goes back to 0 even after exceptions."""
        assert db._tx_depth == 0
        with pytest.raises(RuntimeError):
            with db.transaction():
                assert db._tx_depth == 1
                raise RuntimeError("oops")
        assert db._tx_depth == 0


# ---------------------------------------------------------------------------
# Read connection pool
# ---------------------------------------------------------------------------


class TestReadPool:
    """Tests for connection pooling via acquire_read."""

    def test_pool_size_zero_falls_back_to_primary(self, db: Database) -> None:
        """When pool_size=0, acquire_read returns the primary connection."""
        with db.acquire_read() as conn:
            assert conn is db.connect()

    def test_pool_returns_distinct_connections(self, db_with_pool: Database) -> None:
        """Each acquire_read should return a different connection."""
        conns = []
        for _ in range(3):
            with db_with_pool.acquire_read() as conn:
                conns.append(conn)
        # At least the first two should be distinct objects
        assert conns[0] is not conns[1]

    def test_pool_connections_are_reused(self, db_path: Path) -> None:
        """Connections should be returned to the pool and reused."""
        db = Database(db_path, pool_size=1)
        db.initialize()
        try:
            conn1 = None
            with db.acquire_read() as conn:
                conn1 = conn

            with db.acquire_read() as conn:
                # With pool_size=1, the same connection should be returned
                assert conn is conn1
        finally:
            db.close()

    def test_concurrent_reads(self, db_with_pool: Database) -> None:
        """Multiple threads can read concurrently via the pool."""
        _insert_test_table(db_with_pool)
        rows = [(i, f"item-{i}", i) for i in range(50)]
        db_with_pool.batch_insert("INSERT INTO test_items VALUES (?, ?, ?)", rows)

        results: dict[int, int] = {}
        errors: list[Exception] = []

        def reader(thread_id: int) -> None:
            try:
                with db_with_pool.acquire_read() as conn:
                    cursor = conn.execute("SELECT COUNT(*) as cnt FROM test_items")
                    row = cursor.fetchone()
                    results[thread_id] = row["cnt"]
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=reader, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert not errors, f"Thread errors: {errors}"
        assert len(results) == 4
        for count in results.values():
            assert count == 50

    def test_pool_exhaustion_fallback(self, db_path: Path) -> None:
        """When pool is exhausted, fallback to primary connection."""
        db = Database(db_path, pool_size=1)
        db.initialize()

        # Hold the only pool connection
        held_conn = None
        with db.acquire_read() as conn:
            held_conn = conn

            # Try to get another — should fallback to primary
            with db.acquire_read() as conn2:
                # Primary connection is always available
                assert conn2 is db.connect()

        db.close()


# ---------------------------------------------------------------------------
# execute_cached
# ---------------------------------------------------------------------------


class TestExecuteCached:
    """Tests for Database.execute_cached."""

    def test_basic_select(self, db: Database) -> None:
        _insert_test_table(db)
        db.execute("INSERT INTO test_items VALUES (1, 'cached', 42)")

        row = db.execute_cached("SELECT name FROM test_items WHERE id = ?", (1,)).fetchone()
        assert row["name"] == "cached"

    def test_repeated_calls(self, db: Database) -> None:
        _insert_test_table(db)
        rows = [(i, f"item-{i}", i) for i in range(10)]
        db.batch_insert("INSERT INTO test_items VALUES (?, ?, ?)", rows)

        for i in range(10):
            cursor = db.execute_cached(
                "SELECT name FROM test_items WHERE id = ?", (i,)
            )
            assert cursor.fetchone()["name"] == f"item-{i}"
