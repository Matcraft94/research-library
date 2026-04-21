"""Shared pytest fixtures for the test suite.

Provides session-scoped resources to avoid expensive setup per test.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

# Ensure src/ is in path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


@pytest.fixture(scope="session")
def embedding_model():
    """Session-scoped embedding model to avoid reloading per test.
    
    Returns None if sentence-transformers is not installed.
    Tests should check for None and skip or use mock embeddings.
    """
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
        return model
    except ImportError:
        return None


@pytest.fixture
def tmp_db_path(tmp_path):
    """Provide a temporary database path."""
    return tmp_path / "test.db"
