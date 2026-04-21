"""Search module — Indexer, hybrid search, and RAG engine.

Public API::

    from src.search import Indexer, HybridSearch, SearchResult
    from src.search import index_chunks, search
"""

from src.search.hybrid_search import HybridSearch, search
from src.search.indexer import Indexer, index_chunks

__all__ = [
    "HybridSearch",
    "Indexer",
    "index_chunks",
    "search",
]
