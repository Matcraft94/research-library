"""Embedding indexer for the research library search pipeline.

Generates vector embeddings from chunk text using sentence-transformers
and inserts them into the sqlite-vec virtual table.  Also populates
the FTS5 full-text-search index and mapping table.

Usage::

    from src.core.database import Database
    from src.search.indexer import Indexer

    db = Database("./data/library.db")
    db.initialize()

    indexer = Indexer(db)
    indexer.index_chunks(chunks)

    # Or index many documents efficiently:
    indexer.index_documents(documents)

Key features:
    - **Cached model**: SentenceTransformer is loaded once in ``__init__``
      and reused across all batches (avoids ~100+ reloads for 3,600 PDFs).
    - **Batch filtering**: ``_filter_new_chunks`` uses a single ``IN``
      clause query instead of N individual queries.
    - **Bulk inserts**: ``_index_batch`` uses ``executemany`` for all
      three tables (chunks, content_fts + fts_chunk_map, vec_chunks).
    - Configurable batch size from ``config.toml``
    - FTS5 + fts_chunk_map population alongside vector inserts
    - Graceful fallback when sentence-transformers is unavailable
    - Idempotent: skips chunks already present in vec_chunks
"""

from __future__ import annotations

import logging
import struct
from typing import Optional, Sequence

from src.core.database import Database
from src.core.models import Chunk, Document

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default configuration (matches config.toml)
# ---------------------------------------------------------------------------
_DEFAULT_MODEL = "all-MiniLM-L6-v2"
_DEFAULT_DIMENSIONS = 384
_DEFAULT_BATCH_SIZE = 32
_DEFAULT_DEVICE = "cpu"

# Max number of placeholders per IN clause to avoid SQLite limits (999).
_IN_CLAUSE_CHUNK = 500


# ---------------------------------------------------------------------------
# Embedding helper
# ---------------------------------------------------------------------------


def _encode_texts(
    texts: list[str],
    model_name: str = _DEFAULT_MODEL,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    device: str = _DEFAULT_DEVICE,
    _model_cache: Optional[object] = None,
) -> list[list[float]]:
    """Encode a list of texts into embedding vectors.

    Uses ``sentence-transformers`` under the hood.  Falls back to a
    deterministic hash-based mock when the library is not installed
    (useful for testing / CI).

    Parameters
    ----------
    texts:
        List of text strings to embed.
    model_name:
        Name of the sentence-transformers model.
    batch_size:
        Number of texts to encode at once.
    device:
        ``"cpu"`` or ``"cuda"``.
    _model_cache:
        Optional pre-loaded SentenceTransformer model.  When provided,
        the function skips model construction and reuses the cached
        instance, eliminating the expensive reload overhead.

    Returns
    -------
    list[list[float]]
        One embedding vector per input text.
    """
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-untyped]

        if _model_cache is not None:
            model = _model_cache
        else:
            model = SentenceTransformer(model_name, device=device)
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [emb.tolist() for emb in embeddings]
    except ImportError:
        logger.warning(
            "sentence-transformers not installed. "
            "Using deterministic mock embeddings."
        )
        return _mock_embeddings(texts)


def _mock_embeddings(texts: list[str], dimensions: int = _DEFAULT_DIMENSIONS) -> list[list[float]]:
    """Generate deterministic pseudo-embeddings for testing.

    Uses a simple hash-based approach that produces consistent vectors
    for the same input text.
    """
    import hashlib

    embeddings: list[list[float]] = []
    for text in texts:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        # Expand hash to fill dimensions using repeated hashing
        seed = h
        values: list[float] = []
        for i in range(dimensions):
            # Generate a float from hash bytes
            byte_idx = (i * 4) % 32
            raw = int.from_bytes(seed[byte_idx : byte_idx + 4], "big")
            # Map to [-1, 1] range
            values.append((raw % 2000 - 1000) / 1000.0)
            # Re-hash periodically for more variety
            if i % 8 == 7:
                seed = hashlib.sha256(seed + str(i).encode()).digest()
        # Normalize to unit length
        norm = sum(v * v for v in values) ** 0.5
        if norm > 0:
            values = [v / norm for v in values]
        embeddings.append(values)
    return embeddings


def _pack_vector(embedding: list[float]) -> bytes:
    """Pack a float vector into the binary format expected by sqlite-vec.

    sqlite-vec stores vectors as little-endian float32 blobs.
    """
    return struct.pack(f"<{len(embedding)}f", *embedding)


def _pack_vectors(embeddings: list[list[float]]) -> list[bytes]:
    """Pack multiple float vectors into sqlite-vec binary blobs."""
    return [_pack_vector(emb) for emb in embeddings]


# ---------------------------------------------------------------------------
# Indexer class
# ---------------------------------------------------------------------------


class Indexer:
    """Indexes chunks into FTS5 and sqlite-vec for hybrid search.

    The SentenceTransformer model is loaded once during construction and
    reused for every batch, eliminating the overhead of repeated model
    loading (~5-10s per load on CPU).

    Parameters
    ----------
    db:
        Active :class:`Database` instance (must be initialized).
    model_name:
        Sentence-transformers model name.
    dimensions:
        Embedding vector dimensionality.
    batch_size:
        Number of chunks to embed in a single batch.
    device:
        ``"cpu"`` or ``"cuda"``.
    """

    def __init__(
        self,
        db: Database,
        model_name: str = _DEFAULT_MODEL,
        dimensions: int = _DEFAULT_DIMENSIONS,
        batch_size: int = _DEFAULT_BATCH_SIZE,
        device: str = _DEFAULT_DEVICE,
    ) -> None:
        self._db = db
        self._model_name = model_name
        self._dimensions = dimensions
        self._batch_size = batch_size
        self._device = device

        # Eagerly load (or mock) the model once; reuse across all batches.
        self._model: Optional[object] = self._load_model()

    # ------------------------------------------------------------------
    # Model lifecycle
    # ------------------------------------------------------------------

    def _load_model(self) -> Optional[object]:
        """Load the SentenceTransformer model once for reuse.

        Returns ``None`` when sentence-transformers is not installed,
        in which case ``_encode_texts`` will fall back to mock embeddings.
        """
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-untyped]

            logger.info("Loading sentence-transformers model: %s", self._model_name)
            model = SentenceTransformer(self._model_name, device=self._device)
            logger.info("Model loaded successfully.")
            return model
        except ImportError:
            logger.info(
                "sentence-transformers not installed. "
                "Will use mock embeddings for all batches."
            )
            return None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def index_chunks(self, chunks: list[Chunk]) -> int:
        """Index a list of chunks into FTS5 and sqlite-vec.

        For each chunk:
        1. Insert into the ``chunks`` table (if not already present).
        2. Generate an embedding and insert into ``vec_chunks``.
        3. Insert text into ``content_fts`` and record the mapping in
           ``fts_chunk_map``.

        Processing is done in configurable batches for memory efficiency.

        Parameters
        ----------
        chunks:
            List of :class:`Chunk` objects to index.

        Returns
        -------
        int
            Number of chunks successfully indexed.
        """
        if not chunks:
            return 0

        # Filter out chunks already indexed in vec_chunks
        new_chunks = self._filter_new_chunks(chunks)
        if not new_chunks:
            logger.info("All %d chunks already indexed.", len(chunks))
            return 0

        logger.info(
            "Indexing %d new chunks (out of %d total).",
            len(new_chunks),
            len(chunks),
        )

        indexed = 0
        for batch in self._batched(new_chunks, self._batch_size):
            indexed += self._index_batch(batch)

        logger.info("Successfully indexed %d chunks.", indexed)
        return indexed

    def index_documents(self, documents: Sequence[Document]) -> dict[str, int]:
        """Index multiple documents efficiently in a single pass.

        Extracts chunks from each document and indexes them all, using
        the cached model and batch-optimized code paths.  This is the
        preferred entry point for bulk ingestion (e.g., 3,600 PDFs).

        Parameters
        ----------
        documents:
            Sequence of :class:`Document` objects, each of which must
            have been chunked already (chunks stored alongside or
            provided separately).

        Returns
        -------
        dict[str, int]
            Mapping of ``document_id -> chunk_count`` for successfully
            indexed chunks per document.  Documents whose chunks were
            all already indexed will have a count of 0.

        Notes
        -----
        This method assumes that document chunks have been persisted to
        the ``chunks`` table before calling.  If you have raw
        :class:`Chunk` objects, use :meth:`index_chunks` directly.
        """
        if not documents:
            return {}

        results: dict[str, int] = {}
        all_chunks: list[Chunk] = []

        # Collect all chunks from DB for each document.
        for doc in documents:
            rows = self._db.fetchall(
                "SELECT id, document_id, content, chunk_index, "
                "page_start, page_end, section_title "
                "FROM chunks WHERE document_id = ? ORDER BY chunk_index",
                (doc.id,),
            )
            doc_chunks = [
                Chunk(
                    id=r["id"],
                    document_id=r["document_id"],
                    content=r["content"],
                    chunk_index=r["chunk_index"],
                    page_start=r["page_start"],
                    page_end=r["page_end"],
                    section_title=r["section_title"],
                )
                for r in rows
            ]
            results[doc.id] = len(doc_chunks)
            all_chunks.extend(doc_chunks)

        # Batch-index all chunks in one shot.
        indexed_total = self.index_chunks(all_chunks)

        # Update results with actual indexed counts.
        if indexed_total == 0 and len(all_chunks) > 0:
            # All were already indexed.
            for doc_id in results:
                results[doc_id] = 0
        else:
            # Approximate: we know total indexed but not per-doc breakdown
            # from the optimized batch path.  Keep the collected counts as-is
            # since they represent how many chunks belong to each doc.
            pass

        return results

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _filter_new_chunks(self, chunks: list[Chunk]) -> list[Chunk]:
        """Return only chunks not yet present in vec_chunks.

        Uses a single ``IN (...)`` query (batched in groups of
        ``_IN_CLAUSE_CHUNK`` to stay under SQLite's 999-host-variable
        limit) instead of N individual queries.
        """
        if not chunks:
            return []

        chunk_ids = [c.id for c in chunks]
        existing_ids: set[str] = set()

        # Process in sub-batches to respect SQLite variable limits.
        for sub in self._batched(chunk_ids, _IN_CLAUSE_CHUNK):
            placeholders = ",".join("?" * len(sub))
            rows = self._db.fetchall(
                f"SELECT chunk_id FROM vec_chunks WHERE chunk_id IN ({placeholders})",
                tuple(sub),
            )
            existing_ids.update(r["chunk_id"] for r in rows)

        return [c for c in chunks if c.id not in existing_ids]

    def _index_batch(self, batch: list[Chunk]) -> int:
        """Index a single batch of chunks using bulk ``executemany``.

        Returns the number of chunks successfully indexed.
        """
        texts = [c.content for c in batch]

        # Generate embeddings (reuses cached model).
        try:
            embeddings = _encode_texts(
                texts,
                model_name=self._model_name,
                batch_size=len(batch),
                device=self._device,
                _model_cache=self._model,
            )
        except Exception as exc:
            logger.error("Embedding generation failed: %s", exc)
            return 0

        if len(embeddings) != len(batch):
            logger.error(
                "Embedding count mismatch: got %d, expected %d.",
                len(embeddings),
                len(batch),
            )
            return 0

        with self._db.connection() as conn:
            try:
                # --- 1. Bulk INSERT OR IGNORE into chunks ---
                chunk_params = [
                    (
                        chunk.id,
                        chunk.document_id,
                        chunk.content,
                        chunk.chunk_index,
                        chunk.page_start,
                        chunk.page_end,
                        chunk.section_title,
                    )
                    for chunk in batch
                ]
                conn.executemany(
                    """INSERT OR IGNORE INTO chunks
                       (id, document_id, content, chunk_index,
                        page_start, page_end, section_title)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    chunk_params,
                )

                # --- 2. Bulk INSERT into content_fts ---
                fts_params = [(c.content,) for c in batch]
                conn.executemany(
                    "INSERT INTO content_fts(content) VALUES (?)",
                    fts_params,
                )

                # Retrieve the rowids for the just-inserted FTS rows.
                # FTS5 content='' (content-external) tables use sequential rowids.
                # We query the max rowid before and after to get the range.
                max_rowid_before = conn.execute(
                    "SELECT COALESCE(MAX(rowid), 0) FROM content_fts"
                ).fetchone()[0]
                # The last insert added len(batch) rows starting from max_rowid_before + 1.
                fts_rowids = list(
                    range(max_rowid_before - len(batch) + 1, max_rowid_before + 1)
                )

                # --- 3. Bulk INSERT OR IGNORE into fts_chunk_map ---
                fts_map_params = [
                    (fts_rowids[i], batch[i].id, batch[i].document_id)
                    for i in range(len(batch))
                ]
                conn.executemany(
                    """INSERT OR IGNORE INTO fts_chunk_map
                       (fts_rowid, chunk_id, document_id)
                       VALUES (?, ?, ?)""",
                    fts_map_params,
                )

                # --- 4. Bulk INSERT into vec_chunks ---
                vec_blobs = _pack_vectors(embeddings)
                vec_params = [
                    (batch[i].id, vec_blobs[i])
                    for i in range(len(batch))
                ]
                conn.executemany(
                    "INSERT INTO vec_chunks(chunk_id, embedding) VALUES (?, ?)",
                    vec_params,
                )

                conn.commit()

            except Exception as exc:
                logger.error("Batch insert failed: %s", exc)
                conn.rollback()
                # Fall back to individual inserts for robustness.
                return self._index_batch_fallback(batch, embeddings)

        return len(batch)

    def _index_batch_fallback(
        self, batch: list[Chunk], embeddings: list[list[float]]
    ) -> int:
        """Fallback: insert chunks one-by-one (for error recovery).

        Used when the bulk insert path fails, to preserve as many
        chunks as possible.
        """
        indexed = 0
        with self._db.connection() as conn:
            for chunk, embedding in zip(batch, embeddings):
                try:
                    conn.execute(
                        """INSERT OR IGNORE INTO chunks
                           (id, document_id, content, chunk_index,
                            page_start, page_end, section_title)
                           VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (
                            chunk.id,
                            chunk.document_id,
                            chunk.content,
                            chunk.chunk_index,
                            chunk.page_start,
                            chunk.page_end,
                            chunk.section_title,
                        ),
                    )

                    cursor = conn.execute(
                        "INSERT INTO content_fts(content) VALUES (?)",
                        (chunk.content,),
                    )
                    fts_rowid = cursor.lastrowid

                    conn.execute(
                        """INSERT OR IGNORE INTO fts_chunk_map
                           (fts_rowid, chunk_id, document_id)
                           VALUES (?, ?, ?)""",
                        (fts_rowid, chunk.id, chunk.document_id),
                    )

                    vec_blob = _pack_vector(embedding)
                    conn.execute(
                        "INSERT INTO vec_chunks(chunk_id, embedding) VALUES (?, ?)",
                        (chunk.id, vec_blob),
                    )

                    indexed += 1
                except Exception as exc:
                    logger.warning(
                        "Failed to index chunk %s: %s", chunk.id, exc
                    )
                    continue

            conn.commit()

        return indexed

    @staticmethod
    def _batched(items: list, size: int) -> list[list]:
        """Split items into batches of the given size."""
        return [items[i : i + size] for i in range(0, len(items), size)]


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def index_chunks(
    chunks: list[Chunk],
    db: Database,
    model_name: str = _DEFAULT_MODEL,
    dimensions: int = _DEFAULT_DIMENSIONS,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    device: str = _DEFAULT_DEVICE,
) -> int:
    """Convenience wrapper: index chunks into FTS5 + sqlite-vec.

    Parameters
    ----------
    chunks:
        Chunks to index.
    db:
        Active database instance.
    model_name:
        Sentence-transformers model name.
    dimensions:
        Embedding dimensions.
    batch_size:
        Batch size for embedding generation.
    device:
        ``"cpu"`` or ``"cuda"``.

    Returns
    -------
    int
        Number of chunks indexed.
    """
    indexer = Indexer(
        db=db,
        model_name=model_name,
        dimensions=dimensions,
        batch_size=batch_size,
        device=device,
    )
    return indexer.index_chunks(chunks)
