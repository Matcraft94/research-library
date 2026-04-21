"""Hybrid search engine combining FTS5, vector search, and RRF fusion.

Supports four search modes:

- **fts**: Pure BM25 full-text search via FTS5.
- **vector**: Pure semantic similarity via sqlite-vec.
- **hybrid**: Reciprocal Rank Fusion (RRF) of FTS + vector results.
- **document**: Aggregate chunk-level scores by document, return top docs.

RRF formula::

    rrf_score = 1 / (k + rank_fts) + 1 / (k + rank_vec)

Usage::

    from src.core.database import Database
    from src.search.hybrid_search import HybridSearch

    db = Database("./data/library.db")
    db.initialize()

    engine = HybridSearch(db)
    results = engine.search("machine learning", mode="hybrid", top_k=10)
    for r in results:
        print(f"[{r.score:.4f}] {r.document_title}: {r.content[:80]}...")
"""

from __future__ import annotations

import logging
import struct
from typing import Optional

from src.core.cache import Cache
from src.core.database import Database
from src.core.models import SearchResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default RRF constant
# ---------------------------------------------------------------------------

_RRF_K = 60  # Standard RRF constant from Cormack et al.

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _rrf_score(rank_fts: int, rank_vec: int, k: int = _RRF_K) -> float:
    """Compute Reciprocal Rank Fusion score.

    Parameters
    ----------
    rank_fts:
        1-based rank from FTS results (0 if not found).
    rank_vec:
        1-based rank from vector results (0 if not found).
    k:
        RRF smoothing constant (default 60).

    Returns
    -------
    float
        Combined RRF score.
    """
    score = 0.0
    if rank_fts > 0:
        score += 1.0 / (k + rank_fts)
    if rank_vec > 0:
        score += 1.0 / (k + rank_vec)
    return score


def _encode_query(
    query: str,
    model_name: str = "all-MiniLM-L6-v2",
    device: str = "cpu",
) -> list[float]:
    """Encode a query string into an embedding vector.

    Falls back to mock embeddings if sentence-transformers is not installed.
    """
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-untyped]

        model = SentenceTransformer(model_name, device=device)
        embedding = model.encode([query], show_progress_bar=False)
        return embedding[0].tolist()
    except ImportError:
        # Use the same mock approach as indexer
        from src.search.indexer import _mock_embeddings

        return _mock_embeddings([query])[0]


def _pack_vector(embedding: list[float]) -> bytes:
    """Pack a float vector into little-endian float32 bytes for sqlite-vec."""
    return struct.pack(f"<{len(embedding)}f", *embedding)


def _fts_search(
    db: Database,
    query: str,
    top_k: int = 10,
) -> list[dict]:
    """Run FTS5 full-text search and return ranked chunk results.

    Returns list of dicts with keys: chunk_id, document_id, content,
    page, section_title, score, fts_rank.
    """
    # Use BM25 ranking from FTS5
    sql = """
        SELECT
            m.chunk_id,
            m.document_id,
            c.content,
            c.page_start,
            c.section_title,
            bm25(content_fts) AS score
        FROM content_fts AS f
        JOIN fts_chunk_map AS m ON f.rowid = m.fts_rowid
        JOIN chunks AS c ON m.chunk_id = c.id
        WHERE content_fts MATCH ?
        ORDER BY score
        LIMIT ?
    """
    try:
        rows = db.fetchall(sql, (query, top_k))
    except Exception as exc:
        logger.warning("FTS search failed: %s", exc)
        return []

    results: list[dict] = []
    for rank, row in enumerate(rows, start=1):
        results.append(
            {
                "chunk_id": row["chunk_id"],
                "document_id": row["document_id"],
                "content": row["content"],
                "page": row["page_start"],
                "section_title": row["section_title"],
                "score": -row["score"] if row["score"] < 0 else row["score"],
                "fts_rank": rank,
            }
        )
    return results


def _vector_search(
    db: Database,
    query_embedding: list[float],
    top_k: int = 10,
) -> list[dict]:
    """Run vector similarity search via sqlite-vec.

    Returns list of dicts with keys: chunk_id, document_id, content,
    page, section_title, distance, vec_rank.
    """
    vec_blob = _pack_vector(query_embedding)

    # sqlite-vec requires k=N in the MATCH clause for knn queries.
    sql = f"""
        SELECT
            v.chunk_id,
            v.distance,
            c.document_id,
            c.content,
            c.page_start,
            c.section_title
        FROM vec_chunks AS v
        JOIN chunks AS c ON v.chunk_id = c.id
        WHERE v.embedding MATCH ? AND k = {top_k}
        ORDER BY v.distance
    """
    try:
        rows = db.fetchall(sql, (vec_blob,))
    except Exception as exc:
        logger.warning("Vector search failed: %s", exc)
        return []

    results: list[dict] = []
    for rank, row in enumerate(rows, start=1):
        results.append(
            {
                "chunk_id": row["chunk_id"],
                "document_id": row["document_id"],
                "content": row["content"],
                "page": row["page_start"],
                "section_title": row["section_title"],
                "distance": row["distance"],
                "vec_rank": rank,
            }
        )
    return results


def _enrich_with_document_info(
    db: Database,
    results: list[SearchResult],
) -> list[SearchResult]:
    """Enrich search results with document title and file path."""
    # Collect unique document IDs
    doc_ids = {r.document_id for r in results}
    if not doc_ids:
        return results

    # Batch fetch document metadata
    placeholders = ",".join("?" * len(doc_ids))
    sql = f"SELECT id, title, file_path FROM documents WHERE id IN ({placeholders})"
    doc_rows = db.fetchall(sql, tuple(doc_ids))

    doc_map = {row["id"]: row for row in doc_rows}

    enriched: list[SearchResult] = []
    for r in results:
        doc = doc_map.get(r.document_id)
        if doc:
            enriched.append(
                r.model_copy(
                    update={
                        "document_title": doc["title"],
                        "file_path": doc["file_path"],
                    }
                )
            )
        else:
            enriched.append(r)

    return enriched


def _generate_snippet(content: str, query: str, context_chars: int = 120) -> str:
    """Extract a snippet from content highlighting the query match.

    Returns a portion of content around the first occurrence of a query term,
    with ``...`` ellipsis if truncated.
    """
    if not content or not query:
        return content[:context_chars] + "..." if len(content) > context_chars else content

    # Find first occurrence of any query word (case-insensitive)
    query_lower = query.lower()
    query_terms = query_lower.split()

    content_lower = content.lower()
    best_pos = -1

    for term in query_terms:
        pos = content_lower.find(term)
        if pos != -1 and (best_pos == -1 or pos < best_pos):
            best_pos = pos

    if best_pos == -1:
        # No match found, return beginning
        best_pos = 0

    # Center the snippet around the match
    half = context_chars // 2
    start = max(0, best_pos - half)
    end = min(len(content), start + context_chars)

    snippet = content[start:end]
    if start > 0:
        snippet = "..." + snippet
    if end < len(content):
        snippet = snippet + "..."

    return snippet


# ---------------------------------------------------------------------------
# HybridSearch class
# ---------------------------------------------------------------------------


class HybridSearch:
    """Hybrid search engine combining FTS5 + vector + RRF fusion.

    Parameters
    ----------
    db:
        Active :class:`Database` instance (must be initialized).
    model_name:
        Sentence-transformers model name for query embedding.
    rrf_k:
        RRF smoothing constant.
    device:
        ``"cpu"`` or ``"cuda"``.
    """

    def __init__(
        self,
        db: Database,
        model_name: str = "all-MiniLM-L6-v2",
        rrf_k: int = _RRF_K,
        device: str = "cpu",
        *,
        use_cache: bool = True,
        cache_ttl: int = 300,  # 5 minutes for search results
    ) -> None:
        self._db = db
        self._model_name = model_name
        self._rrf_k = rrf_k
        self._device = device
        self._cache = Cache(db) if use_cache else None
        self._cache_ttl = cache_ttl

        # Cache embedding model to avoid reloading on every search
        self._embedding_model = None
        try:
            from sentence_transformers import SentenceTransformer
            self._embedding_model = SentenceTransformer(model_name, device=device)
            logger.info("Loaded embedding model: %s", model_name)
        except ImportError:
            logger.warning("sentence-transformers not installed. Using mock embeddings.")

    def _encode_query(self, query: str) -> list[float]:
        """Encode query using cached model."""
        if self._embedding_model is not None:
            embedding = self._embedding_model.encode([query], show_progress_bar=False)
            return embedding[0].tolist()
        # Fallback to mock embeddings
        from src.search.indexer import _mock_embeddings
        return _mock_embeddings([query])[0]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 10,
        document_id: Optional[str] = None,
        status_filter: Optional[str] = None,
    ) -> list[SearchResult]:
        """Search the library with the specified mode.

        Parameters
        ----------
        query:
            Search query string.
        mode:
            One of ``"fts"``, ``"vector"``, ``"hybrid"``, ``"document"``.
        top_k:
            Maximum number of results to return.
        document_id:
            If provided, restrict search to chunks from this document.
        status_filter:
            If provided, filter results to only include documents with the
            given reading status (``"unread"``, ``"reading"``, or ``"read"``).

        Returns
        -------
        list[SearchResult]
            Ranked search results with scores, snippets, and metadata.

        Raises
        ------
        ValueError
            If *mode* is not one of the supported values.
        """
        if not query or not query.strip():
            return []

        valid_modes = {"fts", "vector", "hybrid", "document"}
        if mode not in valid_modes:
            raise ValueError(
                f"Invalid search mode '{mode}'. "
                f"Must be one of: {', '.join(sorted(valid_modes))}"
            )

        logger.debug("Searching (mode=%s, top_k=%d): %s", mode, top_k, query[:80])

        # Check cache first
        if self._cache is not None:
            cache_key = Cache.make_key(
                "search", mode, Cache.hash_text(query), f"k={top_k}"
            )
            cached = self._cache.get(cache_key)
            if cached is not None:
                logger.debug("Cache hit for search query")
                return [SearchResult(**r) for r in cached]

        if mode == "fts":
            results = self._search_fts(query, top_k)
        elif mode == "vector":
            results = self._search_vector(query, top_k)
        elif mode == "hybrid":
            results = self._search_hybrid(query, top_k)
        elif mode == "document":
            results = self._search_document(query, top_k)
        else:
            results = []

        # Filter by document_id if specified
        if document_id:
            results = [r for r in results if r.document_id == document_id]

        # Filter by reading status if specified
        if status_filter:
            results = self._filter_by_status(results, status_filter)

        # Enrich with document metadata
        results = _enrich_with_document_info(self._db, results)

        # Store in cache
        if self._cache is not None:
            self._cache.set(
                cache_key,
                [r.model_dump() for r in results],
                ttl=self._cache_ttl,
            )

        return results

    # ------------------------------------------------------------------
    # Search mode implementations
    # ------------------------------------------------------------------

    def _search_fts(self, query: str, top_k: int) -> list[SearchResult]:
        """Pure FTS5 search with BM25 ranking."""
        fts_results = _fts_search(self._db, query, top_k=top_k)

        results: list[SearchResult] = []
        for item in fts_results:
            snippet = _generate_snippet(item["content"], query)
            results.append(
                SearchResult(
                    chunk_id=item["chunk_id"],
                    document_id=item["document_id"],
                    content=snippet,
                    score=item["score"],
                    page=item["page"],
                    section_title=item["section_title"],
                )
            )
        return results

    def _search_vector(self, query: str, top_k: int) -> list[SearchResult]:
        """Pure vector similarity search."""
        query_embedding = self._encode_query(query)
        vec_results = _vector_search(self._db, query_embedding, top_k=top_k)

        results: list[SearchResult] = []
        for item in vec_results:
            snippet = _generate_snippet(item["content"], query)
            # Convert distance to similarity score (lower distance = higher score)
            score = 1.0 / (1.0 + item["distance"])
            results.append(
                SearchResult(
                    chunk_id=item["chunk_id"],
                    document_id=item["document_id"],
                    content=snippet,
                    score=score,
                    page=item["page"],
                    section_title=item["section_title"],
                )
            )
        return results

    def _search_hybrid(self, query: str, top_k: int) -> list[SearchResult]:
        """Hybrid search using RRF fusion of FTS + vector results."""
        # Over-fetch to ensure good fusion coverage
        fetch_k = top_k * 3

        fts_results = _fts_search(self._db, query, top_k=fetch_k)
        query_embedding = self._encode_query(query)
        vec_results = _vector_search(self._db, query_embedding, top_k=fetch_k)

        # Build rank maps: chunk_id -> 1-based rank
        fts_ranks: dict[str, int] = {r["chunk_id"]: r["fts_rank"] for r in fts_results}
        vec_ranks: dict[str, int] = {r["chunk_id"]: r["vec_rank"] for r in vec_results}

        # Build content maps from both result sets
        all_chunk_ids = set(fts_ranks.keys()) | set(vec_ranks.keys())
        chunk_info: dict[str, dict] = {}

        for r in fts_results:
            chunk_info[r["chunk_id"]] = r
        for r in vec_results:
            if r["chunk_id"] not in chunk_info:
                chunk_info[r["chunk_id"]] = r

        # Compute RRF scores
        scored: list[tuple[str, float]] = []
        for chunk_id in all_chunk_ids:
            fts_rank = fts_ranks.get(chunk_id, 0)
            vec_rank = vec_ranks.get(chunk_id, 0)
            rrf = _rrf_score(fts_rank, vec_rank, k=self._rrf_k)
            scored.append((chunk_id, rrf))

        # Sort by RRF score descending
        scored.sort(key=lambda x: x[1], reverse=True)
        scored = scored[:top_k]

        # Build SearchResult objects
        results: list[SearchResult] = []
        for chunk_id, score in scored:
            info = chunk_info[chunk_id]
            snippet = _generate_snippet(info["content"], query)
            results.append(
                SearchResult(
                    chunk_id=chunk_id,
                    document_id=info["document_id"],
                    content=snippet,
                    score=score,
                    page=info.get("page"),
                    section_title=info.get("section_title"),
                )
            )

        # Apply MMR diversification if we have an embedding model
        if self._embedding_model is not None and len(results) > 1:
            results = self._apply_mmr(results, query, top_k=top_k, lambda_param=0.5)

        return results

    def _apply_mmr(
        self,
        results: list[SearchResult],
        query: str,
        top_k: int,
        lambda_param: float = 0.5,
    ) -> list[SearchResult]:
        """Apply Maximal Marginal Relevance to diversify results.

        MMR balances relevance (similarity to query) with diversity
        (dissimilarity to already selected results).

        Parameters
        ----------
        results:
            Initial ranked results.
        query:
            Original query string.
        top_k:
            Number of results to return.
        lambda_param:
            Trade-off parameter (0 = max diversity, 1 = max relevance).

        Returns
        -------
        list[SearchResult]
            Diversified results.
        """
        if not results or self._embedding_model is None:
            return results[:top_k]

        # Encode query and all results
        texts = [query] + [r.content for r in results]
        embeddings = self._embedding_model.encode(texts, show_progress_bar=False)
        query_vec = embeddings[0]
        result_vecs = embeddings[1:]

        # Normalize vectors for cosine similarity
        import numpy as np

        query_vec = query_vec / (np.linalg.norm(query_vec) + 1e-8)
        result_vecs = result_vecs / (np.linalg.norm(result_vecs, axis=1, keepdims=True) + 1e-8)

        selected: list[int] = []
        remaining = set(range(len(results)))

        while len(selected) < top_k and remaining:
            best_idx = None
            best_score = -float("inf")

            for idx in remaining:
                # Relevance: similarity to query
                rel = float(np.dot(result_vecs[idx], query_vec))

                # Diversity: max dissimilarity to selected
                if selected:
                    div = max(float(np.dot(result_vecs[idx], result_vecs[s])) for s in selected)
                else:
                    div = 0.0

                # MMR score
                mmr = lambda_param * rel - (1 - lambda_param) * div

                if mmr > best_score:
                    best_score = mmr
                    best_idx = idx

            if best_idx is not None:
                selected.append(best_idx)
                remaining.remove(best_idx)

        return [results[i] for i in selected]

    def _search_document(self, query: str, top_k: int) -> list[SearchResult]:
        """Aggregate chunk results by document, return top documents.

        Uses hybrid (RRF) search internally, then aggregates scores
        by taking the max chunk score per document.
        """
        # Get chunk-level hybrid results (over-fetch for coverage)
        chunk_results = self._search_hybrid(query, top_k=top_k * 5)

        # Aggregate by document_id: keep the best-scoring chunk per document
        doc_best: dict[str, SearchResult] = {}
        for r in chunk_results:
            if r.document_id not in doc_best or r.score > doc_best[r.document_id].score:
                doc_best[r.document_id] = r

        # Sort by score and return top_k
        results = sorted(doc_best.values(), key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def _filter_by_status(
        self,
        results: list[SearchResult],
        status_filter: str,
    ) -> list[SearchResult]:
        """Filter search results to only include documents with a given reading status.

        Parameters
        ----------
        results:
            Search results to filter.
        status_filter:
            One of ``"unread"``, ``"reading"``, ``"read"``.

        Returns
        -------
        list[SearchResult]
            Filtered results.
        """
        if not results:
            return results

        # Collect unique document IDs from results
        doc_ids = {r.document_id for r in results}
        if not doc_ids:
            return results

        # Fetch matching document IDs from reading_status table
        placeholders = ",".join("?" * len(doc_ids))
        sql = f"""
            SELECT document_id FROM reading_status
            WHERE status = ? AND document_id IN ({placeholders})
        """
        params = (status_filter, *doc_ids)
        try:
            rows = self._db.fetchall(sql, params)
            matching_ids = {row["document_id"] for row in rows}
        except Exception as exc:
            logger.warning("Failed to filter by reading status: %s", exc)
            return results

        return [r for r in results if r.document_id in matching_ids]


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def search(
    query: str,
    db: Database,
    mode: str = "hybrid",
    top_k: int = 10,
    model_name: str = "all-MiniLM-L6-v2",
    device: str = "cpu",
    status_filter: Optional[str] = None,
) -> list[SearchResult]:
    """Convenience wrapper for hybrid search.

    Parameters
    ----------
    query:
        Search query string.
    db:
        Active database instance.
    mode:
        Search mode: ``"fts"``, ``"vector"``, ``"hybrid"``, or ``"document"``.
    top_k:
        Maximum results to return.
    model_name:
        Sentence-transformers model for query embedding.
    device:
        ``"cpu"`` or ``"cuda"``.
    status_filter:
        Optional reading status filter (``"unread"``, ``"reading"``, ``"read"``).

    Returns
    -------
    list[SearchResult]
        Ranked search results.
    """
    engine = HybridSearch(db=db, model_name=model_name, device=device)
    return engine.search(query=query, mode=mode, top_k=top_k, status_filter=status_filter)
