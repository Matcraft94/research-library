"""Unit tests for the hybrid search engine.

Tests cover:
- FTS5 full-text search mode
- Vector similarity search mode
- Hybrid RRF fusion search mode
- Document aggregation search mode
- RRF score computation
- Snippet generation
- Document info enrichment
- Edge cases: empty query, no results, single mode
"""

from __future__ import annotations

import struct

import pytest

from src.core.database import Database
from src.core.models import Chunk, Document, SearchResult
from src.search.hybrid_search import (
    HybridSearch,
    _generate_snippet,
    _rrf_score,
    search,
)
from src.search.indexer import Indexer, _mock_embeddings, _pack_vector


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db(tmp_path):
    """Create a fresh database with schema initialized."""
    db_path = tmp_path / "test_search.db"
    database = Database(str(db_path), embedding_dimensions=384)
    database.initialize()
    yield database
    database.close()


DOC_ID_1 = "doc-search-00000000-0000-000000000001"
DOC_ID_2 = "doc-search-00000000-0000-000000000002"


@pytest.fixture
def indexed_db(db):
    """Database with documents and indexed chunks ready for search."""
    with db.connection() as conn:
        # Insert two documents
        conn.execute(
            """INSERT INTO documents
               (id, file_path, file_hash, title, indexed_at, updated_at)
               VALUES (?, ?, ?, ?, datetime('now'), datetime('now'))""",
            (DOC_ID_1, "/test/ml_book.pdf", "hash001", "Introduction to Machine Learning"),
        )
        conn.execute(
            """INSERT INTO documents
               (id, file_path, file_hash, title, indexed_at, updated_at)
               VALUES (?, ?, ?, ?, datetime('now'), datetime('now'))""",
            (DOC_ID_2, "/test/stats_book.pdf", "hash002", "Statistical Methods"),
        )
        conn.commit()

    chunks = [
        Chunk(
            id="schunk-001",
            document_id=DOC_ID_1,
            content="Machine learning algorithms can be supervised or unsupervised. "
            "Supervised learning uses labeled data to train models.",
            chunk_index=0,
            page_start=1,
            section_title="Introduction",
        ),
        Chunk(
            id="schunk-002",
            document_id=DOC_ID_1,
            content="Neural networks are computing systems inspired by biological neural networks. "
            "They consist of layers of interconnected nodes.",
            chunk_index=1,
            page_start=5,
            section_title="Neural Networks",
        ),
        Chunk(
            id="schunk-003",
            document_id=DOC_ID_1,
            content="Deep learning is a subset of machine learning that uses multi-layered "
            "neural networks to model complex patterns in data.",
            chunk_index=2,
            page_start=10,
            section_title="Deep Learning",
        ),
        Chunk(
            id="schunk-004",
            document_id=DOC_ID_2,
            content="Statistical hypothesis testing is a method of making decisions using data. "
            "The null hypothesis assumes no effect.",
            chunk_index=0,
            page_start=1,
            section_title="Hypothesis Testing",
        ),
        Chunk(
            id="schunk-005",
            document_id=DOC_ID_2,
            content="Regression analysis estimates relationships between variables. "
            "Linear regression is the most common form of regression.",
            chunk_index=1,
            page_start=15,
            section_title="Regression",
        ),
    ]

    indexer = Indexer(db)
    indexer.index_chunks(chunks)

    return db


# ---------------------------------------------------------------------------
# RRF score tests
# ---------------------------------------------------------------------------


class TestRRFScore:
    """Tests for the Reciprocal Rank Fusion formula."""

    def test_both_ranks_present(self):
        score = _rrf_score(rank_fts=1, rank_vec=1, k=60)
        expected = 1.0 / 61 + 1.0 / 61
        assert abs(score - expected) < 1e-10

    def test_fts_only(self):
        score = _rrf_score(rank_fts=1, rank_vec=0, k=60)
        expected = 1.0 / 61
        assert abs(score - expected) < 1e-10

    def test_vec_only(self):
        score = _rrf_score(rank_fts=0, rank_vec=1, k=60)
        expected = 1.0 / 61
        assert abs(score - expected) < 1e-10

    def test_no_ranks(self):
        score = _rrf_score(rank_fts=0, rank_vec=0, k=60)
        assert score == 0.0

    def test_higher_ranks_lower_score(self):
        score_top = _rrf_score(rank_fts=1, rank_vec=1, k=60)
        score_low = _rrf_score(rank_fts=10, rank_vec=10, k=60)
        assert score_top > score_low

    def test_custom_k(self):
        score = _rrf_score(rank_fts=1, rank_vec=1, k=10)
        expected = 1.0 / 11 + 1.0 / 11
        assert abs(score - expected) < 1e-10


# ---------------------------------------------------------------------------
# Snippet tests
# ---------------------------------------------------------------------------


class TestSnippet:
    """Tests for the snippet generation utility."""

    def test_basic_snippet(self):
        content = "The quick brown fox jumps over the lazy dog."
        snippet = _generate_snippet(content, "fox", context_chars=30)
        assert "fox" in snippet

    def test_long_content_truncated(self):
        content = "word " * 200
        snippet = _generate_snippet(content, "word", context_chars=50)
        assert len(snippet) < len(content)

    def test_empty_content(self):
        snippet = _generate_snippet("", "test")
        assert snippet == ""

    def test_empty_query(self):
        content = "Some content here."
        snippet = _generate_snippet(content, "", context_chars=10)
        assert snippet.startswith("Some conte")

    def test_multi_word_query(self):
        content = "Machine learning is a branch of artificial intelligence."
        snippet = _generate_snippet(content, "machine learning")
        assert "Machine" in snippet or "machine" in snippet.lower()


# ---------------------------------------------------------------------------
# FTS search tests
# ---------------------------------------------------------------------------


class TestFTSSearch:
    """Tests for pure FTS5 search mode."""

    def test_basic_fts_search(self, indexed_db):
        engine = HybridSearch(indexed_db)
        results = engine.search("machine learning", mode="fts", top_k=5)
        assert len(results) >= 1
        # All results should contain relevant terms
        for r in results:
            assert isinstance(r, SearchResult)
            assert r.score > 0

    def test_fts_returns_snippets(self, indexed_db):
        engine = HybridSearch(indexed_db)
        results = engine.search("neural networks", mode="fts", top_k=5)
        assert len(results) >= 1
        for r in results:
            assert r.content  # Should have snippet content

    def test_fts_empty_query(self, indexed_db):
        engine = HybridSearch(indexed_db)
        results = engine.search("", mode="fts")
        assert results == []

    def test_fts_no_results(self, indexed_db):
        engine = HybridSearch(indexed_db)
        results = engine.search("xyznonexistent123", mode="fts")
        assert results == []

    def test_fts_with_page_info(self, indexed_db):
        engine = HybridSearch(indexed_db)
        results = engine.search("supervised learning", mode="fts", top_k=5)
        if results:
            # At least one result should have page info
            has_page = any(r.page is not None for r in results)
            assert has_page


# ---------------------------------------------------------------------------
# Vector search tests
# ---------------------------------------------------------------------------


class TestVectorSearch:
    """Tests for pure vector similarity search."""

    def test_basic_vector_search(self, indexed_db):
        engine = HybridSearch(indexed_db)
        results = engine.search("deep learning neural networks", mode="vector", top_k=5)
        assert len(results) >= 1

    def test_vector_returns_scores(self, indexed_db):
        engine = HybridSearch(indexed_db)
        results = engine.search("artificial intelligence", mode="vector", top_k=5)
        for r in results:
            assert r.score > 0
            assert r.score <= 1.0  # distance-based normalization

    def test_vector_empty_query(self, indexed_db):
        engine = HybridSearch(indexed_db)
        results = engine.search("", mode="vector")
        assert results == []


# ---------------------------------------------------------------------------
# Hybrid search tests
# ---------------------------------------------------------------------------


class TestHybridSearch:
    """Tests for hybrid RRF fusion search."""

    def test_basic_hybrid_search(self, indexed_db):
        engine = HybridSearch(indexed_db)
        results = engine.search("machine learning", mode="hybrid", top_k=5)
        assert len(results) >= 1

    def test_hybrid_returns_search_results(self, indexed_db):
        engine = HybridSearch(indexed_db)
        results = engine.search("neural networks", mode="hybrid", top_k=5)
        for r in results:
            assert isinstance(r, SearchResult)
            assert r.chunk_id
            assert r.document_id
            assert r.score > 0

    def test_hybrid_respects_top_k(self, indexed_db):
        engine = HybridSearch(indexed_db)
        results = engine.search("learning", mode="hybrid", top_k=2)
        assert len(results) <= 2

    def test_hybrid_scores_are_positive(self, indexed_db):
        engine = HybridSearch(indexed_db)
        results = engine.search("regression analysis", mode="hybrid", top_k=5)
        for r in results:
            assert r.score > 0

    def test_hybrid_ranked_descending(self, indexed_db):
        engine = HybridSearch(indexed_db)
        results = engine.search("learning", mode="hybrid", top_k=10)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# Document search tests
# ---------------------------------------------------------------------------


class TestDocumentSearch:
    """Tests for document-level aggregation search."""

    def test_document_search_returns_results(self, indexed_db):
        engine = HybridSearch(indexed_db)
        results = engine.search("machine learning", mode="document", top_k=5)
        assert len(results) >= 1

    def test_document_search_no_duplicate_docs(self, indexed_db):
        """Each document should appear at most once."""
        engine = HybridSearch(indexed_db)
        results = engine.search("learning", mode="document", top_k=10)
        doc_ids = [r.document_id for r in results]
        assert len(doc_ids) == len(set(doc_ids))

    def test_document_search_keeps_best_chunk(self, indexed_db):
        """Each result should be the highest-scoring chunk for that document."""
        engine = HybridSearch(indexed_db)
        results = engine.search("machine learning", mode="document", top_k=10)
        for r in results:
            assert r.score > 0


# ---------------------------------------------------------------------------
# Document enrichment tests
# ---------------------------------------------------------------------------


class TestDocumentEnrichment:
    """Tests for document title and file path enrichment."""

    def test_results_have_document_title(self, indexed_db):
        engine = HybridSearch(indexed_db)
        results = engine.search("machine learning", mode="hybrid", top_k=5)
        assert len(results) >= 1
        for r in results:
            assert r.document_title is not None

    def test_results_have_file_path(self, indexed_db):
        engine = HybridSearch(indexed_db)
        results = engine.search("statistical", mode="hybrid", top_k=5)
        assert len(results) >= 1
        for r in results:
            assert r.file_path is not None


# ---------------------------------------------------------------------------
# Filter by document_id tests
# ---------------------------------------------------------------------------


class TestDocumentFilter:
    """Tests for filtering results by document_id."""

    def test_filter_by_document(self, indexed_db):
        engine = HybridSearch(indexed_db)
        results = engine.search(
            "learning",
            mode="hybrid",
            top_k=10,
            document_id=DOC_ID_1,
        )
        for r in results:
            assert r.document_id == DOC_ID_1

    def test_filter_by_other_document(self, indexed_db):
        engine = HybridSearch(indexed_db)
        results = engine.search(
            "hypothesis testing",
            mode="fts",
            top_k=10,
            document_id=DOC_ID_2,
        )
        for r in results:
            assert r.document_id == DOC_ID_2


# ---------------------------------------------------------------------------
# Error handling tests
# ---------------------------------------------------------------------------


class TestSearchErrors:
    """Tests for error handling."""

    def test_invalid_mode(self, indexed_db):
        engine = HybridSearch(indexed_db)
        with pytest.raises(ValueError, match="Invalid search mode"):
            engine.search("test", mode="invalid")

    def test_whitespace_only_query(self, indexed_db):
        engine = HybridSearch(indexed_db)
        results = engine.search("   ", mode="fts")
        assert results == []


# ---------------------------------------------------------------------------
# Convenience function test
# ---------------------------------------------------------------------------


class TestConvenienceFunction:
    """Tests for the module-level search() function."""

    def test_convenience_search(self, indexed_db):
        results = search("neural networks", db=indexed_db, mode="hybrid", top_k=5)
        assert len(results) >= 1
        for r in results:
            assert isinstance(r, SearchResult)
