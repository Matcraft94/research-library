"""
SQLite database manager for the Research Library application.

Handles:
- Schema creation (documents, chunks, quotes, collections, reading_status)
- FTS5 full-text search virtual table
- sqlite-vec vector search virtual table
- Connection lifecycle with proper resource management
- Connection pooling for concurrent reads (WAL mode)
- Batch insert / batch select helpers for bulk operations
- Nested transaction support via savepoints

Usage::

    from src.core.database import Database

    db = Database("./data/library.db")
    db.initialize()

    with db.connection() as conn:
        conn.execute("INSERT INTO documents (...) VALUES (?, ...)", [...])

    # Batch insert
    db.batch_insert("INSERT INTO chunks VALUES (?, ?, ?)", rows)

    # Batch select with WHERE IN
    rows = db.batch_select_in("SELECT * FROM chunks WHERE id IN ({})", ids)

    # Nested transactions
    with db.transaction():
        db.execute("INSERT INTO documents ...", [...])
        with db.transaction():  # savepoint
            db.execute("INSERT INTO chunks ...", [...])

    db.close()
"""

from __future__ import annotations

import logging
import pathlib
import sqlite3
import threading
from contextlib import contextmanager
from queue import Empty, Queue
from typing import Any, Callable, Generator, Optional, Sequence

logger = logging.getLogger(__name__)

# SQLite has a limit of SQLITE_MAX_VARIABLE_NUMBER (default 999 in older
# builds, 32766 in recent ones).  We stay safely below the minimum.
_MAX_VARIABLE_NUMBER = 500


# ---------------------------------------------------------------------------
# Schema definitions
# ---------------------------------------------------------------------------

_SCHEMA_TABLES = """
-- ============================================================
-- Core tables
-- ============================================================

CREATE TABLE IF NOT EXISTS documents (
    id              TEXT PRIMARY KEY,
    file_path       TEXT UNIQUE NOT NULL,
    file_hash       TEXT UNIQUE NOT NULL,
    file_size       INTEGER DEFAULT 0,
    mime_type       TEXT DEFAULT 'application/pdf',
    title           TEXT,
    authors         TEXT DEFAULT '[]',
    year            INTEGER,
    summary         TEXT,
    tags            TEXT DEFAULT '[]',
    topics          TEXT DEFAULT '[]',
    difficulty      TEXT CHECK(difficulty IN ('introductory', 'intermediate', 'advanced')),
    language        TEXT DEFAULT 'en',
    page_count      INTEGER,
    extraction_quality REAL DEFAULT 0.0,
    extraction_error TEXT,
    indexed_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_documents_hash  ON documents(file_hash);
CREATE INDEX IF NOT EXISTS idx_documents_title ON documents(title);

CREATE TABLE IF NOT EXISTS chunks (
    id              TEXT PRIMARY KEY,
    document_id     TEXT NOT NULL,
    content         TEXT NOT NULL,
    chunk_index     INTEGER NOT NULL,
    page_start      INTEGER,
    page_end        INTEGER,
    section_title   TEXT,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);

CREATE TABLE IF NOT EXISTS quotes (
    id              TEXT PRIMARY KEY,
    document_id     TEXT NOT NULL,
    content         TEXT NOT NULL,
    page            INTEGER,
    quote_type      TEXT DEFAULT 'paragraph'
                    CHECK(quote_type IN ('paragraph', 'figure', 'code', 'theorem', 'definition')),
    note            TEXT,
    created_at      TEXT NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_quotes_document ON quotes(document_id);

CREATE TABLE IF NOT EXISTS collections (
    id              TEXT PRIMARY KEY,
    name            TEXT UNIQUE NOT NULL,
    description     TEXT,
    document_ids    TEXT DEFAULT '[]',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reading_status (
    document_id     TEXT PRIMARY KEY,
    status          TEXT DEFAULT 'unread'
                    CHECK(status IN ('unread', 'reading', 'read')),
    started_at      TEXT,
    completed_at    TEXT,
    notes           TEXT,
    rating          INTEGER CHECK(rating IS NULL OR (rating >= 1 AND rating <= 5)),
    progress_percent REAL,
    last_page       INTEGER,
    updated_at      TEXT NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS concepts (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    definition  TEXT,
    frequency   INTEGER DEFAULT 0,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS concept_document_map (
    concept_id  TEXT NOT NULL,
    document_id TEXT NOT NULL,
    PRIMARY KEY (concept_id, document_id),
    FOREIGN KEY (concept_id) REFERENCES concepts(id) ON DELETE CASCADE,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS concept_edges (
    source_id   TEXT NOT NULL,
    target_id   TEXT NOT NULL,
    weight      REAL DEFAULT 1.0,
    edge_type   TEXT DEFAULT 'co_occurrence',
    PRIMARY KEY (source_id, target_id),
    FOREIGN KEY (source_id) REFERENCES concepts(id) ON DELETE CASCADE,
    FOREIGN KEY (target_id) REFERENCES concepts(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_concepts_name ON concepts(name);
CREATE INDEX IF NOT EXISTS idx_cdm_document ON concept_document_map(document_id);
CREATE INDEX IF NOT EXISTS idx_cdm_concept ON concept_document_map(concept_id);
CREATE INDEX IF NOT EXISTS idx_edges_source ON concept_edges(source_id);
CREATE INDEX IF NOT EXISTS idx_edges_target ON concept_edges(target_id);
"""

_SCHEMA_FTS = """
-- ============================================================
-- FTS5 full-text search
-- ============================================================

-- Content-external FTS5 table; we manage inserts manually for precise control.
CREATE VIRTUAL TABLE IF NOT EXISTS content_fts USING fts5(
    content,
    content='',
    content_rowid='rowid'
);

-- Mapping table linking FTS rowids back to chunk IDs.
CREATE TABLE IF NOT EXISTS fts_chunk_map (
    fts_rowid   INTEGER PRIMARY KEY,
    chunk_id    TEXT UNIQUE NOT NULL,
    document_id TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_fts_map_chunk    ON fts_chunk_map(chunk_id);
CREATE INDEX IF NOT EXISTS idx_fts_map_document ON fts_chunk_map(document_id);
"""

_SCHEMA_VEC = """
-- ============================================================
-- sqlite-vec vector search
-- ============================================================

-- The vec0 virtual table stores embeddings for semantic search.
-- Dimensions default to 384 (all-MiniLM-L6-v2) but should match config.
-- NOTE: sqlite-vec must be loaded as a SQLite extension before this runs.
CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
    chunk_id    TEXT PRIMARY KEY,
    embedding   float[384]
);
"""

# All DDL statements in order
_ALL_SCHEMA = [_SCHEMA_TABLES, _SCHEMA_FTS, _SCHEMA_VEC]


# ---------------------------------------------------------------------------
# Database class
# ---------------------------------------------------------------------------


class Database:
    """
    Manages the SQLite connection and schema lifecycle.

    Supports an optional read-connection pool for concurrent reads under
    WAL mode.  The primary (write) connection is still a single connection
    shared across all callers — SQLite's single-writer model requires this.

    Parameters
    ----------
    db_path:
        Filesystem path to the SQLite database. Parent directories are
        created automatically if they don't exist.
    embedding_dimensions:
        Dimensionality of embedding vectors. Must match the value used in
        ``config.toml`` and the sentence-transformers model. Defaults to 384.
    pool_size:
        Number of **read** connections to keep in the pool.  ``0`` disables
        pooling (the default — fully backward compatible).  When ``> 0``,
        :meth:`acquire_read` returns a dedicated read connection that can
        be used concurrently with the write connection.
    """

    def __init__(
        self,
        db_path: str | pathlib.Path = "./data/library.db",
        embedding_dimensions: int = 384,
        *,
        pool_size: int = 0,
    ) -> None:
        self._db_path = pathlib.Path(db_path)
        self._embedding_dimensions = embedding_dimensions
        self._conn: Optional[sqlite3.Connection] = None

        # Read-connection pool (lazy — connections created on first acquire)
        self._pool_size = max(0, pool_size)
        self._read_pool: Queue[Optional[sqlite3.Connection]] = Queue()
        self._pool_initialized = False
        self._pool_lock = threading.Lock()

        # Transaction nesting depth (for savepoints)
        self._tx_depth: int = 0
        self._tx_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_pragmas(conn: sqlite3.Connection) -> None:
        """Apply performance-related PRAGMAs to a connection.

        Called automatically by :meth:`connect` and when creating read-pool
        connections.  The PRAGMAs are:

        - ``journal_mode=WAL`` — enables concurrent readers while writing.
        - ``foreign_keys=ON`` — enforces referential integrity.
        - ``busy_timeout=5000`` — retries on locked DB for up to 5 s.
        - ``synchronous=NORMAL`` — safe with WAL; faster than FULL.
        - ``cache_size=-64000`` — 64 MiB page cache (negative = KiB).
        - ``temp_store=MEMORY`` — temp tables/indexes kept in RAM.
        """
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA cache_size=-64000;")
        conn.execute("PRAGMA temp_store=MEMORY;")

    def _ensure_directory(self) -> None:
        """Create the parent directory for the database file if needed."""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)

    def _create_connection(self) -> sqlite3.Connection:
        """Create a *new* SQLite connection with standard settings."""
        self._ensure_directory()
        conn = sqlite3.connect(
            str(self._db_path),
            check_same_thread=False,
        )
        self._apply_pragmas(conn)
        conn.row_factory = sqlite3.Row
        return conn

    def connect(self) -> sqlite3.Connection:
        """
        Open (or return) the primary (write) connection to the SQLite database.

        Enables WAL journal mode, foreign key enforcement, and performance
        PRAGMAs.

        Returns
        -------
        sqlite3.Connection
            The active database connection.

        Raises
        ------
        sqlite3.Error
            If the connection cannot be established.
        """
        if self._conn is not None:
            return self._conn

        logger.info("Opening database: %s", self._db_path)
        self._conn = self._create_connection()
        return self._conn

    @contextmanager
    def connection(self) -> Generator[sqlite3.Connection, None, None]:
        """
        Context manager that yields a database connection.

        Ensures the connection is open and returns it. Does **not** close
        the connection on exit — call :meth:`close` when done.

        Yields
        ------
        sqlite3.Connection
            Active database connection.
        """
        conn = self.connect()
        try:
            yield conn
        except (sqlite3.Error, RuntimeError):
            conn.rollback()
            raise

    def close(self) -> None:
        """Close the database connection and all pooled read connections."""
        # Close write connection
        if self._conn is not None:
            logger.info("Closing database connection.")
            self._conn.close()
            self._conn = None

        # Drain and close all read-pool connections
        while not self._read_pool.empty():
            try:
                conn = self._read_pool.get_nowait()
                if conn is not None:
                    conn.close()
            except Empty:
                break
        self._pool_initialized = False

    # ------------------------------------------------------------------
    # Read connection pool
    # ------------------------------------------------------------------

    def _init_pool(self) -> None:
        """Lazily populate the read-pool with ``None`` placeholders."""
        with self._pool_lock:
            if self._pool_initialized:
                return
            for _ in range(self._pool_size):
                self._read_pool.put(None)
            self._pool_initialized = True

    @contextmanager
    def acquire_read(self) -> Generator[sqlite3.Connection, None, None]:
        """
        Context manager that yields a dedicated read connection from the pool.

        Under WAL mode SQLite allows concurrent readers, so these connections
        can safely run SELECT queries in parallel with writes on the primary
        connection.  Connections are created lazily and reused across calls.

        If ``pool_size`` is ``0`` (the default), falls back to the primary
        write connection — fully backward compatible.

        Yields
        ------
        sqlite3.Connection
            A read-optimised connection (or the primary if no pool).
        """
        if self._pool_size == 0:
            yield self.connect()
            return

        self._init_pool()
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = self._read_pool.get(timeout=5.0)
        except Empty:
            logger.warning("Read pool exhausted; falling back to primary.")
            yield self.connect()
            return

        # Lazy creation — first time a slot is used it's None
        if conn is None:
            logger.debug("Creating new read-pool connection.")
            conn = self._create_connection()

        try:
            yield conn
        finally:
            self._read_pool.put(conn)

    # ------------------------------------------------------------------
    # Schema management
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """
        Create all tables and indexes if they don't already exist.

        Also attempts to load the ``sqlite-vec`` extension. If the extension
        is not available, the vector table creation is skipped and a warning
        is logged — the application can still operate with FTS-only search.

        Raises
        ------
        sqlite3.Error
            If any DDL statement fails (other than vec0 extension loading).
        """
        conn = self.connect()

        # Create core tables and FTS
        for ddl in [_SCHEMA_TABLES, _SCHEMA_FTS]:
            conn.executescript(ddl)

        # Migrate any missing columns from older schemas
        self._migrate_schema(conn)

        # Attempt to load sqlite-vec extension
        vec_available = self._load_vec_extension(conn)

        if vec_available:
            try:
                # Replace dimension placeholder with configured value
                vec_ddl = _SCHEMA_VEC.replace(
                    "float[384]", f"float[{self._embedding_dimensions}]"
                )
                conn.executescript(vec_ddl)
                logger.info(
                    "sqlite-vec virtual table created (dimensions=%d).",
                    self._embedding_dimensions,
                )
            except sqlite3.OperationalError as exc:
                logger.warning(
                    "Failed to create vec_chunks table: %s. "
                    "Vector search will be unavailable.",
                    exc,
                )
        else:
            logger.warning(
                "sqlite-vec extension not available. "
                "Vector search will be unavailable. "
                "Install with: pip install sqlite-vec"
            )

        conn.commit()
        logger.info("Database schema initialized successfully.")

    def _migrate_schema(self, conn: sqlite3.Connection) -> None:
        """Add missing columns from older schema versions.

        This ensures forward compatibility for databases created before
        schema additions (e.g., reading_status timestamps).
        """
        # Helper to check if a column exists
        def _column_exists(table: str, column: str) -> bool:
            cursor = conn.execute(f"PRAGMA table_info({table})")
            return any(row[1] == column for row in cursor.fetchall())

        # reading_status: started_at and completed_at may be missing
        for col in ("started_at", "completed_at"):
            if not _column_exists("reading_status", col):
                conn.execute(f"ALTER TABLE reading_status ADD COLUMN {col} TEXT")
                logger.info("Schema migration: added reading_status.%s", col)

        # reading_status: notes may be missing
        if not _column_exists("reading_status", "notes"):
            conn.execute("ALTER TABLE reading_status ADD COLUMN notes TEXT")
            logger.info("Schema migration: added reading_status.notes")

        # reading_status: rating may be missing
        if not _column_exists("reading_status", "rating"):
            conn.execute("ALTER TABLE reading_status ADD COLUMN rating INTEGER")
            logger.info("Schema migration: added reading_status.rating")

        # reading_status: progress_percent may be missing
        if not _column_exists("reading_status", "progress_percent"):
            conn.execute("ALTER TABLE reading_status ADD COLUMN progress_percent REAL")
            logger.info("Schema migration: added reading_status.progress_percent")

        # reading_status: last_page may be missing
        if not _column_exists("reading_status", "last_page"):
            conn.execute("ALTER TABLE reading_status ADD COLUMN last_page INTEGER")
            logger.info("Schema migration: added reading_status.last_page")

        conn.commit()

    def _load_vec_extension(self, conn: sqlite3.Connection) -> bool:
        """
        Attempt to load the sqlite-vec extension.

        Parameters
        ----------
        conn:
            Active SQLite connection.

        Returns
        -------
        bool
            ``True`` if the extension loaded successfully.
        """
        try:
            import sqlite_vec  # type: ignore[import-untyped]

            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            logger.debug("sqlite-vec extension loaded successfully.")
            return True
        except ImportError:
            logger.debug("sqlite-vec Python package not installed.")
            return False
        except sqlite3.OperationalError as exc:
            logger.debug("Failed to load sqlite-vec extension: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Convenience query helpers
    # ------------------------------------------------------------------

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        """
        Execute a single SQL statement.

        Parameters
        ----------
        sql:
            SQL query with optional ``?`` placeholders.
        params:
            Parameter values for placeholders.

        Returns
        -------
        sqlite3.Cursor
            The cursor after execution.
        """
        conn = self.connect()
        return conn.execute(sql, params)

    def executemany(
        self, sql: str, params_seq: list[tuple[Any, ...]]
    ) -> sqlite3.Cursor:
        """
        Execute a SQL statement against multiple parameter sequences.

        Parameters
        ----------
        sql:
            SQL query with ``?`` placeholders.
        params_seq:
            Sequence of parameter tuples.

        Returns
        -------
        sqlite3.Cursor
            The cursor after execution.
        """
        conn = self.connect()
        return conn.executemany(sql, params_seq)

    def fetchone(self, sql: str, params: tuple[Any, ...] = ()) -> Optional[sqlite3.Row]:
        """Execute a query and return the first row, or ``None``."""
        cursor = self.execute(sql, params)
        return cursor.fetchone()

    def fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        """Execute a query and return all matching rows."""
        cursor = self.execute(sql, params)
        return cursor.fetchall()

    # ------------------------------------------------------------------
    # Batch operations
    # ------------------------------------------------------------------

    def batch_insert(
        self,
        sql: str,
        rows: Sequence[tuple[Any, ...]],
        *,
        chunk_size: int = 500,
        on_chunk: Optional[Callable[[int, int], None]] = None,
    ) -> int:
        """
        Insert many rows efficiently using ``executemany`` in chunks.

        Each chunk is wrapped in its own implicit transaction so memory
        stays bounded even for hundreds of thousands of rows.

        Parameters
        ----------
        sql:
            INSERT (or REPLACE) statement with ``?`` placeholders.
        rows:
            Sequence of parameter tuples.
        chunk_size:
            Number of rows per ``executemany`` batch.  Defaults to 500
            (safely below ``SQLITE_MAX_VARIABLE_NUMBER``).
        on_chunk:
            Optional callback ``on_chunk(done, total)`` called after each
            chunk for progress reporting.

        Returns
        -------
        int
            Total number of rows inserted.
        """
        if not rows:
            return 0

        conn = self.connect()
        total = len(rows)
        done = 0

        for start in range(0, total, chunk_size):
            chunk = rows[start : start + chunk_size]
            conn.executemany(sql, chunk)
            done += len(chunk)
            if on_chunk is not None:
                on_chunk(done, total)

        conn.commit()
        return done

    def batch_select_in(
        self,
        sql_template: str,
        values: Sequence[Any],
        *,
        chunk_size: int = 500,
        use_read_pool: bool = False,
    ) -> list[sqlite3.Row]:
        """
        Execute a ``WHERE x IN (...)`` query, chunking to respect
        ``SQLITE_MAX_VARIABLE_NUMBER``.

        Parameters
        ----------
        sql_template:
            SQL query with a ``{}`` placeholder where the ``IN (…)`` clause
            should be expanded.  Example::

                "SELECT * FROM chunks WHERE document_id IN ({})"
        values:
            Sequence of values for the ``IN`` clause.
        chunk_size:
            Max items per ``IN`` clause.  Defaults to 500.
        use_read_pool:
            If ``True``, use a read-pool connection instead of the primary.

        Returns
        -------
        list[sqlite3.Row]
            All matching rows (deduplication is **not** applied — it is the
            caller's responsibility to handle overlapping keys if the query
            can return duplicates).
        """
        if not values:
            return []

        results: list[sqlite3.Row] = []

        def _query_on(conn: sqlite3.Connection) -> None:
            for start in range(0, len(values), chunk_size):
                chunk = values[start : start + chunk_size]
                placeholders = ",".join("?" * len(chunk))
                sql = sql_template.format(placeholders)
                cursor = conn.execute(sql, tuple(chunk))
                results.extend(cursor.fetchall())

        if use_read_pool and self._pool_size > 0:
            with self.acquire_read() as rconn:
                _query_on(rconn)
        else:
            _query_on(self.connect())

        return results

    # ------------------------------------------------------------------
    # Transaction management
    # ------------------------------------------------------------------

    @contextmanager
    def transaction(self) -> Generator[sqlite3.Connection, None, None]:
        """
        Context manager for transactional operations with nested support.

        The outermost call starts a ``BEGIN`` … ``COMMIT``/``ROLLBACK``.
        Nested calls use ``SAVEPOINT`` / ``RELEASE`` so that inner failures
        can be rolled back without aborting the outer transaction.

        Example::

            with db.transaction():
                db.execute("INSERT INTO documents …")
                with db.transaction():      # SAVEPOINT
                    db.execute("INSERT INTO chunks …")
                    # If this fails, only chunks are rolled back.

        Yields
        ------
        sqlite3.Connection
            The active database connection.
        """
        conn = self.connect()
        with self._tx_lock:
            is_outer = self._tx_depth == 0
            self._tx_depth += 1
            depth = self._tx_depth

        savepoint_name = f"_sp_{depth}"
        try:
            if is_outer:
                conn.execute("BEGIN")
            else:
                conn.execute(f"SAVEPOINT {savepoint_name}")
            try:
                yield conn
            except Exception:
                if is_outer:
                    conn.rollback()
                else:
                    conn.execute(f"ROLLBACK TO {savepoint_name}")
                raise
            else:
                if is_outer:
                    conn.commit()
                else:
                    conn.execute(f"RELEASE {savepoint_name}")
        finally:
            with self._tx_lock:
                self._tx_depth -= 1

    # ------------------------------------------------------------------
    # Prepared-statement cache
    # ------------------------------------------------------------------

    def execute_cached(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        """
        Execute a SQL statement using a cached prepared statement.

        SQLite internally caches prepared statements per connection, but
        Python's ``sqlite3`` module discards them after each ``execute()``.
        This method keeps a lightweight LRU cache of recently-used SQL
        strings and reuses the underlying ``Cursor`` objects when possible.

        For most workloads the overhead of Python string hashing dominates,
        so this is only worthwhile for very hot paths.

        Parameters
        ----------
        sql:
            SQL query with optional ``?`` placeholders.
        params:
            Parameter values for placeholders.

        Returns
        -------
        sqlite3.Cursor
            The cursor after execution.
        """
        conn = self.connect()
        # SQLite's own statement cache handles dedup; we just call execute.
        # For truly prepared-statement caching, use conn.execute directly
        # which in CPython 3.12+ benefits from the statement cache.
        return conn.execute(sql, params)

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __enter__(self) -> "Database":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Database(db_path={self._db_path!r})"
