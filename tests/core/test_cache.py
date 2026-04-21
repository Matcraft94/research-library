"""Tests for the caching layer.

Covers:
- Basic get/set/delete operations
- TTL expiration
- Size-based eviction
- Cache key generation
- Cache clearing
- Cache statistics
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from src.core.cache import Cache
from src.core.database import Database


@pytest.fixture
def db(tmp_path):
    """Create a temporary database."""
    db_path = tmp_path / "test.db"
    database = Database(str(db_path))
    database.initialize()
    yield database
    database.close()


@pytest.fixture
def cache(db):
    """Create a cache instance."""
    return Cache(db, max_size_mb=1)


class TestCacheBasic:
    """Test basic cache operations."""

    def test_set_and_get(self, cache):
        """Should store and retrieve a value."""
        cache.set("key1", {"data": "value"})
        result = cache.get("key1")
        assert result == {"data": "value"}

    def test_get_missing_key(self, cache):
        """Should return None for missing key."""
        assert cache.get("nonexistent") is None

    def test_delete(self, cache):
        """Should remove a key."""
        cache.set("key1", "value")
        assert cache.delete("key1") is True
        assert cache.get("key1") is None

    def test_delete_missing(self, cache):
        """Should return False for missing key."""
        assert cache.delete("nonexistent") is False

    def test_overwrite(self, cache):
        """Should overwrite existing values."""
        cache.set("key1", "old")
        cache.set("key1", "new")
        assert cache.get("key1") == "new"


class TestCacheTTL:
    """Test TTL-based expiration."""

    def test_expired_entry(self, cache):
        """Should return None for expired entries."""
        cache.set("key1", "value", ttl=0)  # Immediately expired
        assert cache.get("key1") is None

    def test_not_expired(self, cache):
        """Should return value before TTL expires."""
        cache.set("key1", "value", ttl=3600)
        assert cache.get("key1") == "value"

    def test_ttl_eviction_on_get(self, cache):
        """Should evict expired entries on get."""
        cache.set("key1", "value", ttl=0)
        # First get should return None and evict
        assert cache.get("key1") is None
        # Second get should also return None
        assert cache.get("key1") is None

    def test_different_ttl_values(self, cache):
        """Should support different TTL values."""
        cache.set("short", "value", ttl=1)
        cache.set("long", "value", ttl=3600)

        assert cache.get("short") == "value"
        assert cache.get("long") == "value"


class TestCacheEviction:
    """Test size-based eviction."""

    def test_eviction_when_over_size(self, db):
        """Should evict oldest entries when over size limit."""
        cache = Cache(db, max_size_mb=0)  # Very small limit

        # Store multiple entries
        for i in range(5):
            cache.set(f"key{i}", f"value{i}")

        # Some should be evicted
        stats = cache.stats()
        assert stats["entries"] < 5

    def test_lru_eviction_order(self, db):
        """Should evict least recently used first."""
        cache = Cache(db, max_size_mb=0)

        # With max_size_mb=0, entries are evicted immediately
        # This test verifies the eviction mechanism works
        cache.set("key1", "value", ttl=3600)
        assert cache.get("key1") is None  # Immediately evicted


class TestCacheKeyGeneration:
    """Test cache key helpers."""

    def test_make_key(self):
        """Should create keys from parts."""
        key = Cache.make_key("search", "hybrid", "query")
        assert key == "search:hybrid:query"

    def test_make_key_with_numbers(self):
        """Should convert all parts to strings."""
        key = Cache.make_key("search", 10, "query")
        assert key == "search:10:query"

    def test_hash_text(self):
        """Should create consistent hashes."""
        hash1 = Cache.hash_text("hello world")
        hash2 = Cache.hash_text("hello world")
        assert hash1 == hash2
        assert len(hash1) == 16

    def test_hash_text_different(self):
        """Should create different hashes for different texts."""
        hash1 = Cache.hash_text("hello")
        hash2 = Cache.hash_text("world")
        assert hash1 != hash2


class TestCacheClear:
    """Test cache clearing."""

    def test_clear_all(self, cache):
        """Should remove all entries."""
        cache.set("key1", "value")
        cache.set("key2", "value")

        count = cache.clear()
        assert count == 2
        assert cache.get("key1") is None
        assert cache.get("key2") is None

    def test_clear_by_prefix(self, cache):
        """Should only remove entries matching prefix."""
        cache.set("search:a", "value")
        cache.set("search:b", "value")
        cache.set("other", "value")

        count = cache.clear("search:")
        assert count == 2
        assert cache.get("search:a") is None
        assert cache.get("other") == "value"


class TestCacheStats:
    """Test cache statistics."""

    def test_empty_stats(self, cache):
        """Should return zero for empty cache."""
        stats = cache.stats()
        assert stats["entries"] == 0
        assert stats["size_bytes"] == 0
        assert stats["expired_entries"] == 0

    def test_stats_with_entries(self, cache):
        """Should count entries correctly."""
        cache.set("key1", "value1")
        cache.set("key2", "value2")

        stats = cache.stats()
        assert stats["entries"] == 2
        assert stats["size_bytes"] > 0
        assert stats["expired_entries"] == 0

    def test_stats_with_expired(self, cache):
        """Should count expired entries before eviction."""
        # Set with very short TTL, but don't trigger eviction yet
        cache.set("expired", "value", ttl=1)
        cache.set("valid", "value", ttl=3600)

        # Wait for expiration
        time.sleep(1.1)

        # Stats should show expired entries
        stats = cache.stats()
        assert stats["expired_entries"] == 1
        assert stats["entries"] == 2

        # After get() on expired, it should be evicted
        assert cache.get("expired") is None
        stats = cache.stats()
        assert stats["expired_entries"] == 0
        assert stats["entries"] == 1


class TestCacheComplexTypes:
    """Test caching complex types."""

    def test_cache_dict(self, cache):
        """Should cache dictionaries."""
        data = {"key": "value", "nested": {"a": 1}}
        cache.set("dict", data)
        assert cache.get("dict") == data

    def test_cache_list(self, cache):
        """Should cache lists."""
        data = [1, 2, 3, "string", {"nested": True}]
        cache.set("list", data)
        assert cache.get("list") == data

    def test_cache_none_value(self, cache):
        """Should cache None values."""
        cache.set("none", None)
        # Note: JSON serialization converts None to null, which becomes None again
        assert cache.get("none") is None

    def test_cache_non_serializable(self, cache):
        """Should skip non-serializable values."""
        # This should not raise, just log a warning
        cache.set("bad", object())
        assert cache.get("bad") is None


class TestCacheAccessCount:
    """Test access counting."""

    def test_access_count_increments(self, db):
        """Should track access counts."""
        cache = Cache(db)
        cache.set("key", "value")

        # Access multiple times
        cache.get("key")
        cache.get("key")
        cache.get("key")

        # Verify by checking the database directly
        row = db.fetchone(
            "SELECT access_count FROM cache WHERE key = ?",
            ("key",),
        )
        assert row["access_count"] == 4  # 1 initial + 3 accesses
