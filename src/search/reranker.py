"""Cross-encoder re-ranking for improved retrieval precision.

Provides a lightweight re-ranking step that can be applied after
initial retrieval (e.g., RRF or vector search) to improve result quality.

Usage::

    from src.search.reranker import CrossEncoderReranker
    
    reranker = CrossEncoderReranker()
    reranked = reranker.rerank(query, results, top_k=5)
"""

from __future__ import annotations

import logging
from typing import Optional

from src.core.models import SearchResult

logger = logging.getLogger(__name__)

# Default cross-encoder model (lightweight, good balance)
_DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    """Re-rank search results using a cross-encoder model.
    
    Cross-encoders compute a direct query-passage relevance score,
    which is more accurate than bi-encoder (embedding) similarity.
    
    Parameters
    ----------
    model_name:
        HuggingFace model name for the cross-encoder.
    device:
        "cpu" or "cuda".
    max_length:
        Maximum token length for the cross-encoder.
    """
    
    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL,
        device: str = "cpu",
        max_length: int = 512,
    ):
        self._model_name = model_name
        self._device = device
        self._max_length = max_length
        self._model = None
        
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(model_name, device=device, max_length=max_length)
            logger.info("Loaded cross-encoder model: %s", model_name)
        except ImportError:
            logger.warning("sentence-transformers not installed. Cross-encoder re-ranking disabled.")
        except Exception as exc:
            logger.warning("Failed to load cross-encoder model: %s. Re-ranking disabled.", exc)
    
    @property
    def is_available(self) -> bool:
        """Whether the re-ranker is available and loaded."""
        return self._model is not None
    
    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int = 10,
    ) -> list[SearchResult]:
        """Re-rank search results by cross-encoder relevance.
        
        Parameters
        ----------
        query:
            The search query.
        results:
            Initial search results (e.g., from RRF or vector search).
        top_k:
            Number of top results to return after re-ranking.
        
        Returns
        -------
        list[SearchResult]
            Re-ranked results with updated scores.
        """
        if not self.is_available or not results:
            return results[:top_k] if results else []
        
        # Prepare query-document pairs
        pairs = [(query, r.content) for r in results]
        
        try:
            # Get cross-encoder scores
            scores = self._model.predict(pairs, show_progress_bar=False)
            
            # Pair results with scores and sort
            scored_results = list(zip(results, scores))
            scored_results.sort(key=lambda x: x[1], reverse=True)
            
            # Return top_k with updated scores
            reranked = []
            for result, score in scored_results[:top_k]:
                reranked.append(
                    result.model_copy(update={"score": float(score)})
                )
            
            logger.debug(
                "Re-ranked %d results -> %d (cross-encoder)",
                len(results), len(reranked)
            )
            return reranked
            
        except Exception as exc:
            logger.warning("Cross-encoder re-ranking failed: %s. Returning original results.", exc)
            return results[:top_k] if results else []


# Convenience function
def rerank_results(
    query: str,
    results: list[SearchResult],
    top_k: int = 10,
    model_name: str = _DEFAULT_MODEL,
    device: str = "cpu",
) -> list[SearchResult]:
    """Convenience wrapper for cross-encoder re-ranking.
    
    Parameters
    ----------
    query:
        Search query.
    results:
        Initial search results.
    top_k:
        Number of results to return.
    model_name:
        Cross-encoder model name.
    device:
        "cpu" or "cuda".
    
    Returns
    -------
    list[SearchResult]
        Re-ranked results.
    """
    reranker = CrossEncoderReranker(model_name=model_name, device=device)
    return reranker.rerank(query, results, top_k=top_k)
