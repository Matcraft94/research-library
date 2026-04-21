"""Persistent cache with TTL for expensive operations.

Uses SQLite for storage, providing:
- Search result caching (avoids repeated embedding computation)
- Summarization caching (avoids repeated LLM calls)
- Enrichment caching (avoids repeated LLM calls)
- Automatic TTL-based expiration
- Size-based eviction (LRU when max_size exceeded)

Usage::

    from src.core.cache import Cache
    from src.core.database import Database

    db = Database("./data/library.db")
    db.initialize()
    cache = Cache(db)

    # Store with 1-hour TTL
    cache.set("search:ml", results, ttl=3600)

    # Retrieve
    results = cache.get("search:ml")
    if results is not None:
        return results  # Cache hit
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any, Optional

from src.core.database import Database

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS cache (
    key         TEXT PRIMARY KEY,
    value       BLOB NOT NULL,
    created_at  REAL NOT NULL,
    expires_at  REAL NOT NULL,
    size_bytes  INTEGER NOT NULL DEFAULT 0,
    access_count INTEGER NOT NULL DEFAULT 1,
    last_access REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cache_expires ON cache(expires_at);
CREATE INDEX IF NOT EXISTS idx_cache_last_access ON cache(last_access);
"""

# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


class Cache:
    """Persistent cache with TTL support.

    Parameters
    ----------
    db : Database
        Initialized Database instance.
    max_size_mb : int, optional
        Maximum cache size in MB. When exceeded, oldest entries are evicted.
        Default: 2044 (from config).
    """

    def __init__(self, db: Database, max_size_mb: int = 2044):
        self._db = db
        self._max_size = max_size_mb * 1024 * 1024
        self._create_table()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, key: str) -> Any | None:
        """Retrieve a cached value.

        Returns None if key not found or expired.
        """
        self._evict_expired()

        row = self._db.fetchone(
            "SELECT value, expires_at FROM cache WHERE key = ?",
            (key,),
        )

        if row is None:
            return None

        if time.time() > row["expires_at"]:
            self.delete(key)
            return None

        # Update access stats
        self._db.execute(
            "UPDATE cache SET access_count = access_count + 1, "
            "last_access = ? WHERE key = ?",
            (time.time(), key),
        )

        try:
            return json.loads(row["value"])
        except json.JSONDecodeError:
            logger.warning("Failed to decode cached value for key %r", key)
            self.delete(key)
            return None

    def set(
        self,
        key: str,
        value: Any,
        *,
        ttl: int = 3600,
    ) -> None:
        """Store a value in the cache.

        Parameters
        ----------
        key : str
            Cache key.
        value : Any
            JSON-serializable value.
        ttl : int
            Time-to-live in seconds (default: 1 hour).
        """
        self._evict_expired()

        try:
            serialized = json.dumps(value).encode("utf-8")
        except (TypeError, ValueError) as exc:
            logger.warning("Cannot cache non-serializable value: %s", exc)
            return

        now = time.time()
        expires = now + ttl
        size = len(serialized)

        self._db.execute(
            "INSERT OR REPLACE INTO cache "
            "(key, value, created_at, expires_at, size_bytes, access_count, last_access) "
            "VALUES (?, ?, ?, ?, ?, 1, ?)",
            (key, serialized, now, expires, size, now),
        )

        # Evict if over size limit
        self._evict_by_size()

    def delete(self, key: str) -> bool:
        """Delete a cached entry.

        Returns True if key existed.
        """
        cursor = self._db.execute("DELETE FROM cache WHERE key = ?", (key,))
        return cursor.rowcount > 0

    def clear(self, prefix: str | None = None) -> int:
        """Clear cached entries.

        Parameters
        ----------
        prefix : str, optional
            If provided, only clear keys starting with this prefix.

        Returns
        -------
        int
            Number of entries cleared.
        """
        if prefix:
            cursor = self._db.execute(
                "DELETE FROM cache WHERE key LIKE ?",
                (prefix + "%",),
            )
        else:
            cursor = self._db.execute("DELETE FROM cache")

        return cursor.rowcount

    def stats(self) -> dict[str, Any]:
        """Return cache statistics."""
        total = self._db.fetchone(
            "SELECT COUNT(*) as count, COALESCE(SUM(size_bytes), 0) as size FROM cache"
        )
        expired = self._db.fetchone(
            "SELECT COUNT(*) as count FROM cache WHERE expires_at < ?",
            (time.time(),),
        )

        return {
            "entries": total["count"],
            "size_bytes": total["size"],
            "size_mb": round(total["size"] / (1024 * 1024), 2),
            "expired_entries": expired["count"],
            "max_size_mb": self._max_size // (1024 * 1024),
        }

    # ------------------------------------------------------------------
    # Key generation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def make_key(*parts: str) -> str:
        """Create a cache key from parts.

        Example::
            key = Cache.make_key("search", "hybrid", "machine learning", "k=10")
        """
        return ":".join(str(p) for p in parts)

    @staticmethod
    def hash_text(text: str, length: int = 16) -> str:
        """Create a short hash of text for cache keys."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _create_table(self) -> None:
        """Create cache table if not exists."""
        conn = self._db.connect()
        conn.executescript(_CACHE_SCHEMA)

    def _evict_expired(self) -> None:
        """Remove expired entries."""
        now = time.time()
        cursor = self._db.execute(
            "DELETE FROM cache WHERE expires_at < ?",
            (now,),
        )
        if cursor.rowcount > 0:
            logger.debug("Evicted %d expired cache entries", cursor.rowcount)

    def _evict_by_size(self) -> None:
        """Evict oldest entries if cache exceeds max size."""
        while True:
            total = self._db.fetchone(
                "SELECT COALESCE(SUM(size_bytes), 0) as total FROM cache"
            )
            if total["total"] <= self._max_size:
                break

            # Evict least recently used
            row = self._db.fetchone(
                "SELECT key FROM cache ORDER BY last_access ASC LIMIT 1"
            )
            if row is None:
                break

            self.delete(row["key"])
            logger.debug("Evicted cache entry %r due to size limit", row["key"])
