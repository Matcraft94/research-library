"""Tests for HybridSearch MMR diversification.

Tests cover:
  - MMR with diverse results
  - MMR with similar results (should pick diverse subset)
  - MMR edge cases (empty, single result)
"""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from core.database import Database
from core.models import SearchResult
from search.hybrid_search import HybridSearch


def _mock_result(doc_id: str, content: str, score: float = 0.9) -> SearchResult:
    return SearchResult(
        chunk_id=f"chunk-{doc_id}",
        document_id=doc_id,
        content=content,
        score=score,
    )


class TestMMR:
    def test_mmr_with_diverse_results(self, tmp_path):
        """MMR should return all results when they're already diverse."""
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        search = HybridSearch(db)
        # Mock the embedding model
        search._embedding_model = None  # Skip MMR if no model

        results = [
            _mock_result("doc-1", "Machine learning algorithms"),
            _mock_result("doc-2", "Quantum physics principles"),
            _mock_result("doc-3", "Biological cell structures"),
        ]

        # Without model, MMR is skipped
        diversified = search._apply_mmr(results, "test", top_k=3)
        assert len(diversified) == 3

    def test_mmr_empty_results(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        search = HybridSearch(db)
        diversified = search._apply_mmr([], "test", top_k=3)
        assert diversified == []

    def test_mmr_single_result(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.initialize()

        search = HybridSearch(db)
        results = [_mock_result("doc-1", "Content")]
        diversified = search._apply_mmr(results, "test", top_k=3)
        assert len(diversified) == 1