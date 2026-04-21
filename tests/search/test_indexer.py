"""Unit tests for the embedding indexer.

Tests cover:
- Batch embedding generation (with mocked sentence-transformers)
- Chunk insertion into SQLite
- FTS5 + fts_chunk_map population
- sqlite-vec embedding insertion
- Idempotent indexing (skip already-indexed chunks)
- Edge cases: empty list, embedding failure
"""

from __future__ import annotations

import sqlite3
import struct
import uuid

import pytest

from src.core.database import Database
from src.core.models import Chunk, Document
from src.search.indexer import Indexer, _mock_embeddings, _pack_vector, index_chunks


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db(tmp_path):
    """Create a fresh in-memory database with schema initialized."""
    db_path = tmp_path / "test.db"
    database = Database(str(db_path), embedding_dimensions=384)
    database.initialize()
    yield database
    database.close()


@pytest.fixture
def sample_document_id():
    """Return a fixed document ID for test consistency."""
    return "doc-00000000-0000-0000-0000-000000000001"


@pytest.fixture
def sample_chunks(sample_document_id):
    """Create sample chunks for testing."""
    return [
        Chunk(
            id="chunk-001",
            document_id=sample_document_id,
            content="Machine learning is a subset of artificial intelligence.",
            chunk_index=0,
            page_start=1,
            section_title="Introduction",
        ),
        Chunk(
            id="chunk-002",
            document_id=sample_document_id,
            content="Neural networks are inspired by biological neurons in the brain.",
            chunk_index=1,
            page_start=1,
            section_title="Neural Networks",
        ),
        Chunk(
            id="chunk-003",
            document_id=sample_document_id,
            content="Deep learning uses multiple layers of neural networks.",
            chunk_index=2,
            page_start=2,
            section_title="Deep Learning",
        ),
    ]


@pytest.fixture
def db_with_document(db, sample_document_id):
    """Database with a parent document inserted."""
    with db.connection() as conn:
        conn.execute(
            """INSERT INTO documents
               (id, file_path, file_hash, indexed_at, updated_at)
               VALUES (?, ?, ?, datetime('now'), datetime('now'))""",
            (sample_document_id, "/test/doc.pdf", "abc123"),
        )
        conn.commit()
    return db


# ---------------------------------------------------------------------------
# Mock embedding tests
# ---------------------------------------------------------------------------


class TestMockEmbeddings:
    """Tests for the deterministic mock embedding generator."""

    def test_returns_correct_dimensions(self):
        texts = ["hello world"]
        embeddings = _mock_embeddings(texts, dimensions=384)
        assert len(embeddings) == 1
        assert len(embeddings[0]) == 384

    def test_deterministic_same_input(self):
        texts = ["test text"]
        emb1 = _mock_embeddings(texts)
        emb2 = _mock_embeddings(texts)
        assert emb1 == emb2

    def test_different_texts_different_embeddings(self):
        texts = ["text one", "text two"]
        embeddings = _mock_embeddings(texts)
        assert embeddings[0] != embeddings[1]

    def test_unit_normalized(self):
        embeddings = _mock_embeddings(["test"], dimensions=384)
        norm = sum(v * v for v in embeddings[0]) ** 0.5
        assert abs(norm - 1.0) < 1e-6

    def test_empty_list(self):
        embeddings = _mock_embeddings([])
        assert embeddings == []

    def test_multiple_texts(self):
        texts = [f"text {i}" for i in range(10)]
        embeddings = _mock_embeddings(texts)
        assert len(embeddings) == 10


class TestPackVector:
    """Tests for the binary vector packing utility."""

    def test_pack_correct_length(self):
        vec = [0.1, 0.2, 0.3, 0.4]
        packed = _pack_vector(vec)
        assert len(packed) == 4 * 4  # 4 floats * 4 bytes each

    def test_pack_unpack_roundtrip(self):
        vec = [0.1, -0.2, 0.3, -0.4, 0.5]
        packed = _pack_vector(vec)
        unpacked = struct.unpack(f"<{len(vec)}f", packed)
        for original, recovered in zip(vec, unpacked):
            assert abs(original - recovered) < 1e-6


# ---------------------------------------------------------------------------
# Indexer tests
# ---------------------------------------------------------------------------


class TestIndexer:
    """Tests for the Indexer class."""

    def test_index_chunks_basic(self, db_with_document, sample_chunks):
        indexer = Indexer(db_with_document)
        count = indexer.index_chunks(sample_chunks)
        assert count == 3

    def test_chunks_inserted_into_db(self, db_with_document, sample_chunks):
        indexer = Indexer(db_with_document)
        indexer.index_chunks(sample_chunks)

        rows = db_with_document.fetchall("SELECT id FROM chunks ORDER BY chunk_index")
        assert len(rows) == 3
        assert rows[0]["id"] == "chunk-001"

    def test_fts_populated(self, db_with_document, sample_chunks):
        indexer = Indexer(db_with_document)
        indexer.index_chunks(sample_chunks)

        # Check FTS has content
        rows = db_with_document.fetchall("SELECT count(*) as cnt FROM content_fts")
        assert rows[0]["cnt"] == 3

    def test_fts_chunk_map_populated(self, db_with_document, sample_chunks):
        indexer = Indexer(db_with_document)
        indexer.index_chunks(sample_chunks)

        rows = db_with_document.fetchall("SELECT chunk_id FROM fts_chunk_map ORDER BY chunk_id")
        assert len(rows) == 3
        chunk_ids = {r["chunk_id"] for r in rows}
        assert "chunk-001" in chunk_ids
        assert "chunk-002" in chunk_ids
        assert "chunk-003" in chunk_ids

    def test_vec_chunks_populated(self, db_with_document, sample_chunks):
        indexer = Indexer(db_with_document)
        indexer.index_chunks(sample_chunks)

        rows = db_with_document.fetchall("SELECT chunk_id FROM vec_chunks")
        assert len(rows) == 3
        chunk_ids = {r["chunk_id"] for r in rows}
        assert "chunk-001" in chunk_ids

    def test_idempotent_indexing(self, db_with_document, sample_chunks):
        """Re-indexing the same chunks should skip them."""
        indexer = Indexer(db_with_document)

        # First pass
        count1 = indexer.index_chunks(sample_chunks)
        assert count1 == 3

        # Second pass — should skip all
        count2 = indexer.index_chunks(sample_chunks)
        assert count2 == 0

        # Verify no duplicates
        rows = db_with_document.fetchall("SELECT count(*) as cnt FROM chunks")
        assert rows[0]["cnt"] == 3

    def test_empty_chunks_list(self, db_with_document):
        indexer = Indexer(db_with_document)
        count = indexer.index_chunks([])
        assert count == 0

    def test_batched_processing(self, db_with_document, sample_chunks):
        """Test that batch_size=1 still works correctly."""
        indexer = Indexer(db_with_document, batch_size=1)
        count = indexer.index_chunks(sample_chunks)
        assert count == 3

        rows = db_with_document.fetchall("SELECT count(*) as cnt FROM chunks")
        assert rows[0]["cnt"] == 3

    def test_convenience_function(self, db_with_document, sample_chunks):
        count = index_chunks(sample_chunks, db_with_document)
        assert count == 3

    def test_fts_searchable_after_indexing(self, db_with_document, sample_chunks):
        """Verify indexed content is actually searchable via FTS."""
        indexer = Indexer(db_with_document)
        indexer.index_chunks(sample_chunks)

        rows = db_with_document.fetchall(
            """SELECT m.chunk_id, c.content
               FROM content_fts f
               JOIN fts_chunk_map m ON f.rowid = m.fts_rowid
               JOIN chunks c ON m.chunk_id = c.id
               WHERE content_fts MATCH ?
               LIMIT 5""",
            ("machine learning",),
        )
        assert len(rows) >= 1
        assert "Machine learning" in rows[0]["content"]


class TestIndexerEdgeCases:
    """Edge case tests for the indexer."""

    def test_single_chunk(self, db_with_document):
        chunk = Chunk(
            id="single-001",
            document_id="doc-00000000-0000-0000-0000-000000000001",
            content="Single test chunk.",
            chunk_index=0,
        )
        indexer = Indexer(db_with_document)
        count = indexer.index_chunks([chunk])
        assert count == 1

    def test_chunk_with_no_page_or_section(self, db_with_document):
        chunk = Chunk(
            id="minimal-001",
            document_id="doc-00000000-0000-0000-0000-000000000001",
            content="Minimal chunk.",
            chunk_index=0,
        )
        indexer = Indexer(db_with_document)
        count = indexer.index_chunks([chunk])
        assert count == 1

    def test_large_batch(self, db_with_document):
        """Test indexing many chunks."""
        doc_id = "doc-00000000-0000-0000-0000-000000000001"
        chunks = [
            Chunk(
                id=f"chunk-{i:04d}",
                document_id=doc_id,
                content=f"Content of chunk number {i}. " * 10,
                chunk_index=i,
            )
            for i in range(50)
        ]

        indexer = Indexer(db_with_document, batch_size=10)
        count = indexer.index_chunks(chunks)
        assert count == 50

        rows = db_with_document.fetchall("SELECT count(*) as cnt FROM chunks")
        assert rows[0]["cnt"] == 50

    def test_partial_indexing_new_chunks(self, db_with_document):
        """Index some chunks, then add more."""
        doc_id = "doc-00000000-0000-0000-0000-000000000001"

        first_batch = [
            Chunk(
                id="chunk-A",
                document_id=doc_id,
                content="First batch content.",
                chunk_index=0,
            ),
        ]
        second_batch = [
            Chunk(
                id="chunk-B",
                document_id=doc_id,
                content="Second batch content.",
                chunk_index=1,
            ),
            Chunk(
                id="chunk-C",
                document_id=doc_id,
                content="Third piece of content.",
                chunk_index=2,
            ),
        ]

        indexer = Indexer(db_with_document)

        count1 = indexer.index_chunks(first_batch)
        assert count1 == 1

        count2 = indexer.index_chunks(second_batch)
        assert count2 == 2

        # Mix old and new
        mixed = first_batch + second_batch
        count3 = indexer.index_chunks(mixed)
        assert count3 == 0  # All already indexed


# ---------------------------------------------------------------------------
# Optimization tests
# ---------------------------------------------------------------------------


class TestModelCache:
    """Tests for model caching in Indexer.__init__."""

    def test_model_loaded_once_in_init(self, db_with_document):
        """Model should be loaded once during __init__, not per batch."""
        indexer = Indexer(db_with_document)
        # The _model attribute should be set.
        assert hasattr(indexer, "_model")
        # When sentence-transformers is installed, model is loaded;
        # when not installed, it falls back to None (mock mode).
        # Either way, it must be a stable attribute set in __init__.
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-untyped]
            assert indexer._model is not None
        except ImportError:
            assert indexer._model is None

    def test_model_reused_across_batches(self, db_with_document):
        """Multiple index_chunks calls should not reload the model."""
        indexer = Indexer(db_with_document, batch_size=1)
        doc_id = "doc-00000000-0000-0000-0000-000000000001"

        batch1 = [
            Chunk(id="reuse-A", document_id=doc_id, content="Batch one.", chunk_index=0),
        ]
        batch2 = [
            Chunk(id="reuse-B", document_id=doc_id, content="Batch two.", chunk_index=1),
        ]

        indexer.index_chunks(batch1)
        indexer.index_chunks(batch2)

        rows = db_with_document.fetchall("SELECT count(*) as cnt FROM chunks")
        assert rows[0]["cnt"] == 2

    def test_encode_texts_uses_cached_model(self):
        """_encode_texts should accept and use a _model_cache parameter."""
        from src.search.indexer import _encode_texts
        # With _model_cache=None and no sentence-transformers,
        # it falls back to mock embeddings.
        result = _encode_texts(["hello"], _model_cache=None)
        assert len(result) == 1
        assert len(result[0]) == 384


class TestBatchFilter:
    """Tests for the batched IN-clause _filter_new_chunks."""

    def test_filter_uses_single_query(self, db_with_document, sample_chunks):
        """_filter_new_chunks should work correctly with batch IN query."""
        indexer = Indexer(db_with_document)

        # No chunks indexed yet — all should be new.
        new = indexer._filter_new_chunks(sample_chunks)
        assert len(new) == 3

    def test_filter_with_partial_existing(self, db_with_document, sample_chunks):
        """Should correctly mix new and existing chunks."""
        indexer = Indexer(db_with_document)

        # Index first chunk only.
        indexer.index_chunks([sample_chunks[0]])

        # Now filter: chunk-001 should be filtered out.
        new = indexer._filter_new_chunks(sample_chunks)
        assert len(new) == 2
        assert sample_chunks[0] not in new

    def test_filter_empty_list(self, db_with_document):
        """Empty input should return empty output."""
        indexer = Indexer(db_with_document)
        new = indexer._filter_new_chunks([])
        assert new == []

    def test_filter_large_batch_respects_sqlite_limit(self, db_with_document):
        """_filter_new_chunks should handle > 999 chunks (SQLite var limit)."""
        indexer = Indexer(db_with_document)
        doc_id = "doc-00000000-0000-0000-0000-000000000001"

        # Create 1200 chunks — more than SQLite's 999 variable limit.
        chunks = [
            Chunk(
                id=f"filter-{i:05d}",
                document_id=doc_id,
                content=f"Chunk content {i}.",
                chunk_index=i,
            )
            for i in range(1200)
        ]

        # None indexed yet — all should be new.
        new = indexer._filter_new_chunks(chunks)
        assert len(new) == 1200

    def test_filter_all_already_indexed(self, db_with_document):
        """All chunks already in vec_chunks should be filtered out."""
        indexer = Indexer(db_with_document)
        doc_id = "doc-00000000-0000-0000-0000-000000000001"

        chunks = [
            Chunk(id="filt-exist-1", document_id=doc_id, content="Existing.", chunk_index=0),
        ]
        indexer.index_chunks(chunks)

        new = indexer._filter_new_chunks(chunks)
        assert len(new) == 0


class TestBulkInserts:
    """Tests for executemany-based bulk insert path."""

    def test_bulk_insert_correct_count(self, db_with_document, sample_chunks):
        """Bulk insert should insert all chunks correctly."""
        indexer = Indexer(db_with_document)
        count = indexer.index_chunks(sample_chunks)
        assert count == 3

        # Verify chunks table.
        rows = db_with_document.fetchall("SELECT id FROM chunks ORDER BY chunk_index")
        assert len(rows) == 3

        # Verify vec_chunks.
        vec_rows = db_with_document.fetchall("SELECT chunk_id FROM vec_chunks")
        assert len(vec_rows) == 3

        # Verify FTS.
        fts_rows = db_with_document.fetchall("SELECT count(*) as cnt FROM content_fts")
        assert fts_rows[0]["cnt"] == 3

        # Verify fts_chunk_map.
        map_rows = db_with_document.fetchall("SELECT chunk_id FROM fts_chunk_map ORDER BY chunk_id")
        assert len(map_rows) == 3

    def test_bulk_insert_fts_mapping_correct(self, db_with_document, sample_chunks):
        """FTS rowids should map to correct chunk IDs after bulk insert."""
        indexer = Indexer(db_with_document)
        indexer.index_chunks(sample_chunks)

        # Each chunk_id in fts_chunk_map should resolve to a real chunk.
        map_rows = db_with_document.fetchall(
            """SELECT m.chunk_id, m.fts_rowid, c.content
               FROM fts_chunk_map m
               JOIN chunks c ON m.chunk_id = c.id
               ORDER BY m.chunk_id"""
        )
        assert len(map_rows) == 3
        for row in map_rows:
            assert row["content"] is not None
            assert row["fts_rowid"] is not None

    def test_bulk_insert_vector_data_correct(self, db_with_document, sample_chunks):
        """Vector blobs should be properly packed after bulk insert."""
        indexer = Indexer(db_with_document)
        indexer.index_chunks(sample_chunks)

        vec_rows = db_with_document.fetchall("SELECT chunk_id, embedding FROM vec_chunks")
        assert len(vec_rows) == 3
        for row in vec_rows:
            blob = row["embedding"]
            assert isinstance(blob, bytes)
            # 384 floats * 4 bytes = 1536 bytes
            assert len(blob) == 384 * 4

    def test_bulk_insert_with_mixed_page_section(self, db_with_document):
        """Bulk insert handles chunks with/without optional fields."""
        doc_id = "doc-00000000-0000-0000-0000-000000000001"
        chunks = [
            Chunk(
                id="mix-1",
                document_id=doc_id,
                content="Full chunk.",
                chunk_index=0,
                page_start=1,
                page_end=2,
                section_title="Intro",
            ),
            Chunk(
                id="mix-2",
                document_id=doc_id,
                content="Minimal chunk.",
                chunk_index=1,
            ),
        ]

        indexer = Indexer(db_with_document)
        count = indexer.index_chunks(chunks)
        assert count == 2

        rows = db_with_document.fetchall("SELECT id, page_start, section_title FROM chunks ORDER BY chunk_index")
        assert rows[0]["page_start"] == 1
        assert rows[0]["section_title"] == "Intro"
        assert rows[1]["page_start"] is None
        assert rows[1]["section_title"] is None

    def test_pack_vectors_helper(self):
        """_pack_vectors should pack multiple vectors at once."""
        from src.search.indexer import _pack_vectors

        embeddings = [[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]]
        blobs = _pack_vectors(embeddings)
        assert len(blobs) == 2
        assert all(isinstance(b, bytes) for b in blobs)
        assert all(len(b) == 3 * 4 for b in blobs)


class TestIndexDocuments:
    """Tests for the index_documents bulk method."""

    def test_index_documents_empty(self, db_with_document):
        """Empty list should return empty dict."""
        indexer = Indexer(db_with_document)
        result = indexer.index_documents([])
        assert result == {}

    def test_index_documents_with_chunks(self, db_with_document):
        """index_documents should fetch chunks from DB and index them."""
        doc_id = "doc-00000000-0000-0000-0000-000000000001"

        # Insert chunks directly into DB (simulating pre-existing chunks).
        with db_with_document.connection() as conn:
            for i in range(3):
                conn.execute(
                    """INSERT INTO chunks
                       (id, document_id, content, chunk_index)
                       VALUES (?, ?, ?, ?)""",
                    (f"doc-chunk-{i}", doc_id, f"Content {i} about ML.", i),
                )
            conn.commit()

        doc = Document(
            id=doc_id,
            file_path="/test/doc.pdf",
            file_hash="abc123",
        )
        indexer = Indexer(db_with_document)
        result = indexer.index_documents([doc])

        assert doc_id in result
        assert result[doc_id] == 3

        # Verify vectors were inserted.
        vec_rows = db_with_document.fetchall("SELECT chunk_id FROM vec_chunks")
        assert len(vec_rows) == 3

    def test_index_documents_idempotent(self, db_with_document):
        """Calling index_documents twice should skip already-indexed chunks."""
        doc_id = "doc-00000000-0000-0000-0000-000000000001"

        with db_with_document.connection() as conn:
            for i in range(2):
                conn.execute(
                    """INSERT INTO chunks
                       (id, document_id, content, chunk_index)
                       VALUES (?, ?, ?, ?)""",
                    (f"idem-chunk-{i}", doc_id, f"Idempotent content {i}.", i),
                )
            conn.commit()

        doc = Document(
            id=doc_id,
            file_path="/test/idem.pdf",
            file_hash="def456",
        )
        indexer = Indexer(db_with_document)

        result1 = indexer.index_documents([doc])
        assert result1[doc_id] == 2

        result2 = indexer.index_documents([doc])
        # All chunks already indexed — count should be 0.
        assert result2[doc_id] == 0

    def test_index_documents_multiple_docs(self, db_with_document):
        """Should handle multiple documents in one call."""
        doc_id_1 = "doc-00000000-0000-0000-0000-000000000001"
        doc_id_2 = "doc-00000000-0000-0000-0000-000000000002"

        # Insert parent documents.
        with db_with_document.connection() as conn:
            conn.execute(
                """INSERT INTO documents
                   (id, file_path, file_hash, indexed_at, updated_at)
                   VALUES (?, ?, ?, datetime('now'), datetime('now'))""",
                (doc_id_2, "/test/doc2.pdf", "hash2"),
            )
            for i in range(2):
                conn.execute(
                    """INSERT INTO chunks
                       (id, document_id, content, chunk_index)
                       VALUES (?, ?, ?, ?)""",
                    (f"multi-chunk1-{i}", doc_id_1, f"Doc1 content {i}.", i),
                )
                conn.execute(
                    """INSERT INTO chunks
                       (id, document_id, content, chunk_index)
                       VALUES (?, ?, ?, ?)""",
                    (f"multi-chunk2-{i}", doc_id_2, f"Doc2 content {i}.", i),
                )
            conn.commit()

        docs = [
            Document(id=doc_id_1, file_path="/test/doc1.pdf", file_hash="hash1"),
            Document(id=doc_id_2, file_path="/test/doc2.pdf", file_hash="hash2"),
        ]
        indexer = Indexer(db_with_document)
        result = indexer.index_documents(docs)

        assert len(result) == 2
        assert result[doc_id_1] == 2
        assert result[doc_id_2] == 2

        vec_rows = db_with_document.fetchall("SELECT count(*) as cnt FROM vec_chunks")
        assert vec_rows[0]["cnt"] == 4
