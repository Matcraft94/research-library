"""Citations module — extraction, normalization, and graph of bibliographic citations.

This module provides tools for extracting citation references from
academic text, normalizing them to a standard format, and matching
them against documents in the research library database.
"""

from src.citations.extractor import (
    Citation,
    extract_citations,
    match_citation_to_document,
    normalize_citation,
)

__all__ = [
    "Citation",
    "extract_citations",
    "match_citation_to_document",
    "normalize_citation",
]
