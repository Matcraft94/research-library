"""Tests for ConceptExtractor.

Tests cover:
- LLM concept extraction from raw text
- Extraction from a document stored in DB
- Persistence (concepts and edges saved to DB)
- Retrieval of concepts for a document
- Finding related concepts via edges
- Edge cases: empty text, LLM failures, malformed responses
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any
from unittest.mock import AsyncMock

import pytest

from src.core.database import Database
from src.core.llm.base import BaseLLMProvider, LLMConfig, LLMError
from src.core.models import ConceptEdge, ConceptNode
from src.graph.concept_extractor import ConceptExtractor


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db(tmp_path):
    """Create a temporary database with concept schema."""
    database = Database(db_path=tmp_path / "test.db")
    database.initialize()
    # Create concept tables
    conn = database.connect()
    conn.executescript(_CONCEPT_SCHEMA)
    conn.commit()
    return database


@pytest.fixture
def mock_provider():
    """Create a mock LLM provider."""

    class FakeProvider(BaseLLMProvider):
        def __init__(self):
            super().__init__(LLMConfig(provider="test", model="test-model"))
            self._generate_mock = AsyncMock(return_value='{"concepts": []}')
            self._generate_json_mock = AsyncMock(return_value={"concepts": []})

        async def generate(self, prompt, *, system=None, temperature=None, max_tokens=None):
            return await self._generate_mock(prompt, system=system, temperature=temperature, max_tokens=max_tokens)

        async def generate_json(self, prompt, *, system=None, schema=None, temperature=None, max_tokens=None):
            return await self._generate_json_mock(prompt, system=system, schema=schema, temperature=temperature, max_tokens=max_tokens)

        async def embed(self, texts):
            return [[0.0] * 384 for _ in texts]

    return FakeProvider()


@pytest.fixture
def extractor(db, mock_provider):
    """Create a ConceptExtractor with mock LLM."""
    return ConceptExtractor(db=db, llm_provider=mock_provider)


@pytest.fixture
def sample_document_id(db):
    """Insert a sample document and return its ID."""
    doc_id = "doc-001"
    with db.connection() as conn:
        conn.execute(
            """INSERT INTO documents
               (id, file_path, file_hash, title, summary, indexed_at, updated_at)
               VALUES (?, ?, ?, ?, ?, datetime('now'), datetime('now'))""",
            (doc_id, "/test/paper.pdf", "hash001", "Test Paper on Neural Networks",
             "A paper about neural networks and deep learning."),
        )
        conn.commit()
    return doc_id


# Concept schema SQL (must match what ConceptExtractor creates)
_CONCEPT_SCHEMA = """
CREATE TABLE IF NOT EXISTS concepts (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    definition  TEXT,
    frequency   INTEGER DEFAULT 0,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS concept_document_map (
    concept_id  TEXT NOT NULL,
    document_id TEXT NOT NULL,
    PRIMARY KEY (concept_id, document_id),
    FOREIGN KEY (concept_id) REFERENCES concepts(id) ON DELETE CASCADE,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS concept_edges (
    source_id   TEXT NOT NULL,
    target_id   TEXT NOT NULL,
    weight      REAL DEFAULT 1.0,
    edge_type   TEXT DEFAULT 'co_occurrence',
    PRIMARY KEY (source_id, target_id),
    FOREIGN KEY (source_id) REFERENCES concepts(id) ON DELETE CASCADE,
    FOREIGN KEY (target_id) REFERENCES concepts(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_concepts_name ON concepts(name);
CREATE INDEX IF NOT EXISTS idx_cdm_document ON concept_document_map(document_id);
CREATE INDEX IF NOT EXISTS idx_cdm_concept ON concept_document_map(concept_id);
CREATE INDEX IF NOT EXISTS idx_edges_source ON concept_edges(source_id);
CREATE INDEX IF NOT EXISTS idx_edges_target ON concept_edges(target_id);
"""


# ---------------------------------------------------------------------------
# Test: extract_from_text
# ---------------------------------------------------------------------------


class TestExtractFromText:
    """Tests for extract_from_text()."""

    @pytest.mark.asyncio
    async def test_extracts_concepts_from_text(self, extractor, mock_provider):
        """LLM returns concepts, they get parsed into ConceptNode list."""
        mock_provider._generate_mock.return_value = json.dumps({
            "concepts": [
                {"name": "Neural Network", "definition": "A computational model inspired by biological neurons."},
                {"name": "Backpropagation", "definition": "An algorithm for training neural networks."},
                {"name": "Gradient Descent", "definition": "An optimization algorithm."},
            ]
        })

        result = await extractor.extract_from_text(
            "Neural networks learn via backpropagation and gradient descent."
        )

        assert len(result) == 3
        assert all(isinstance(c, ConceptNode) for c in result)
        assert result[0].name == "Neural Network"
        assert result[0].definition is not None
        assert "computational model" in result[0].definition

    @pytest.mark.asyncio
    async def test_handles_empty_text(self, extractor):
        """Empty text returns empty list without calling LLM."""
        result = await extractor.extract_from_text("")
        assert result == []

    @pytest.mark.asyncio
    async def test_handles_whitespace_only_text(self, extractor):
        """Whitespace-only text returns empty list."""
        result = await extractor.extract_from_text("   \n\t  ")
        assert result == []

    @pytest.mark.asyncio
    async def test_handles_llm_error(self, extractor, mock_provider):
        """LLM errors return empty list gracefully."""
        mock_provider._generate_mock.side_effect = LLMError("Connection refused")

        result = await extractor.extract_from_text("Some text about AI.")
        assert result == []

    @pytest.mark.asyncio
    async def test_handles_malformed_json(self, extractor, mock_provider):
        """Malformed JSON from LLM returns empty list."""
        mock_provider._generate_mock.return_value = "This is not JSON at all!"

        result = await extractor.extract_from_text("Some text about AI.")
        assert result == []

    @pytest.mark.asyncio
    async def test_handles_partial_json(self, extractor, mock_provider):
        """JSON with missing 'concepts' key returns empty list."""
        mock_provider._generate_mock.return_value = json.dumps({"keywords": ["AI"]})

        result = await extractor.extract_from_text("Some text.")
        assert result == []

    @pytest.mark.asyncio
    async def test_handles_json_with_markdown_fences(self, extractor, mock_provider):
        """LLM returns JSON wrapped in markdown fences."""
        mock_provider._generate_mock.return_value = """```json
{
    "concepts": [
        {"name": "Machine Learning", "definition": "A subset of AI."}
    ]
}
```"""
        result = await extractor.extract_from_text("ML is great.")
        assert len(result) == 1
        assert result[0].name == "Machine Learning"

    @pytest.mark.asyncio
    async def test_concepts_without_definition(self, extractor, mock_provider):
        """Concepts missing definition field get empty string."""
        mock_provider._generate_mock.return_value = json.dumps({
            "concepts": [
                {"name": "Quantum Computing"},
            ]
        })

        result = await extractor.extract_from_text("Quantum computing text.")
        assert len(result) == 1
        assert result[0].name == "Quantum Computing"
        assert result[0].definition is None

    @pytest.mark.asyncio
    async def test_filters_concepts_without_name(self, extractor, mock_provider):
        """Concept entries without 'name' field are skipped."""
        mock_provider._generate_mock.return_value = json.dumps({
            "concepts": [
                {"name": "Valid Concept", "definition": "Good."},
                {"definition": "No name field."},
                {"name": "", "definition": "Empty name."},
            ]
        })

        result = await extractor.extract_from_text("Some text.")
        assert len(result) == 1
        assert result[0].name == "Valid Concept"

    @pytest.mark.asyncio
    async def test_custom_max_concepts(self, extractor, mock_provider):
        """max_concepts parameter limits extraction."""
        mock_provider._generate_mock.return_value = json.dumps({
            "concepts": [
                {"name": "A", "definition": "a"},
                {"name": "B", "definition": "b"},
            ]
        })

        result = await extractor.extract_from_text("text", max_concepts=2)
        assert len(result) == 2


# ---------------------------------------------------------------------------
# Test: extract_from_document
# ---------------------------------------------------------------------------


class TestExtractFromDocument:
    """Tests for extract_from_document()."""

    @pytest.mark.asyncio
    async def test_extracts_from_existing_document(
        self, extractor, db, mock_provider, sample_document_id
    ):
        """Extracts concepts from a document that exists in DB."""
        # Add chunks for the document
        with db.connection() as conn:
            conn.execute(
                """INSERT INTO chunks (id, document_id, content, chunk_index)
                   VALUES (?, ?, ?, ?)""",
                ("chunk-001", sample_document_id, "Neural networks use backpropagation.", 0),
            )
            conn.commit()

        mock_provider._generate_mock.return_value = json.dumps({
            "concepts": [
                {"name": "Neural Network", "definition": "Computational model."},
            ]
        })

        result = await extractor.extract_from_document(sample_document_id)

        assert len(result) >= 1
        assert any(c.name == "Neural Network" for c in result)

    @pytest.mark.asyncio
    async def test_nonexistent_document_returns_empty(self, extractor):
        """Non-existent document ID returns empty list."""
        result = await extractor.extract_from_document("nonexistent-id")
        assert result == []

    @pytest.mark.asyncio
    async def test_document_with_no_chunks_uses_summary(
        self, extractor, db, mock_provider, sample_document_id
    ):
        """If no chunks, uses document summary for extraction."""
        mock_provider._generate_mock.return_value = json.dumps({
            "concepts": [
                {"name": "Deep Learning", "definition": "A subset of ML."},
            ]
        })

        result = await extractor.extract_from_document(sample_document_id)
        assert len(result) >= 1

    @pytest.mark.asyncio
    async def test_persists_concepts_to_db(
        self, extractor, db, mock_provider, sample_document_id
    ):
        """Extracted concepts are saved to the concepts table."""
        mock_provider._generate_mock.return_value = json.dumps({
            "concepts": [
                {"name": "Neural Network", "definition": "Computational model."},
                {"name": "Deep Learning", "definition": "Multi-layer neural networks."},
            ]
        })

        await extractor.extract_from_document(sample_document_id)

        # Verify in DB
        rows = db.fetchall("SELECT * FROM concepts ORDER BY name")
        assert len(rows) >= 2
        names = [row["name"] for row in rows]
        assert "Deep Learning" in names
        assert "Neural Network" in names

    @pytest.mark.asyncio
    async def test_creates_edges_for_co_occurring_concepts(
        self, extractor, db, mock_provider, sample_document_id
    ):
        """When multiple concepts appear in same doc, co-occurrence edges are created."""
        mock_provider._generate_mock.return_value = json.dumps({
            "concepts": [
                {"name": "Neural Network", "definition": "Computational model."},
                {"name": "Deep Learning", "definition": "Multi-layer nets."},
                {"name": "Backpropagation", "definition": "Training algorithm."},
            ]
        })

        await extractor.extract_from_document(sample_document_id)

        edges = db.fetchall("SELECT * FROM concept_edges")
        # With 3 concepts, we expect C(3,2) = 3 edges (each pair)
        assert len(edges) >= 3

    @pytest.mark.asyncio
    async def test_updates_frequency_for_existing_concept(
        self, extractor, db, mock_provider, sample_document_id
    ):
        """If a concept already exists, its frequency is incremented."""
        # Pre-insert a concept
        with db.connection() as conn:
            conn.execute(
                "INSERT INTO concepts (id, name, definition, frequency) VALUES (?, ?, ?, ?)",
                ("concept-pre", "Neural Network", "Existing def.", 2),
            )
            conn.commit()

        mock_provider._generate_mock.return_value = json.dumps({
            "concepts": [
                {"name": "Neural Network", "definition": "Updated definition."},
            ]
        })

        await extractor.extract_from_document(sample_document_id)

        row = db.fetchone("SELECT * FROM concepts WHERE name = ?", ("Neural Network",))
        assert row is not None
        assert row["frequency"] >= 3  # was 2, incremented


# ---------------------------------------------------------------------------
# Test: get_concepts_for_document
# ---------------------------------------------------------------------------


class TestGetConceptsForDocument:
    """Tests for get_concepts_for_document()."""

    def test_returns_concepts_for_document(self, extractor, db, sample_document_id):
        """Returns concepts associated with a document."""
        with db.connection() as conn:
            conn.execute(
                "INSERT INTO concepts (id, name, definition) VALUES (?, ?, ?)",
                ("c1", "Alpha", "First concept"),
            )
            conn.execute(
                "INSERT INTO concepts (id, name, definition) VALUES (?, ?, ?)",
                ("c2", "Beta", "Second concept"),
            )
            conn.execute(
                "INSERT INTO concept_document_map (concept_id, document_id) VALUES (?, ?)",
                ("c1", sample_document_id),
            )
            conn.execute(
                "INSERT INTO concept_document_map (concept_id, document_id) VALUES (?, ?)",
                ("c2", sample_document_id),
            )
            conn.commit()

        result = extractor.get_concepts_for_document(sample_document_id)

        assert len(result) == 2
        names = {c.name for c in result}
        assert names == {"Alpha", "Beta"}

    def test_returns_empty_for_no_concepts(self, extractor, sample_document_id):
        """Document with no concepts returns empty list."""
        result = extractor.get_concepts_for_document(sample_document_id)
        assert result == []

    def test_returns_empty_for_nonexistent_document(self, extractor):
        """Non-existent document returns empty list."""
        result = extractor.get_concepts_for_document("no-such-doc")
        assert result == []


# ---------------------------------------------------------------------------
# Test: find_related_concepts
# ---------------------------------------------------------------------------


class TestFindRelatedConcepts:
    """Tests for find_related_concepts()."""

    def test_finds_related_via_edges(self, extractor, db, sample_document_id):
        """Finds concepts connected via edges."""
        with db.connection() as conn:
            conn.executescript(f"""
                INSERT INTO concepts (id, name, definition) VALUES ('c1', 'Alpha', 'First');
                INSERT INTO concepts (id, name, definition) VALUES ('c2', 'Beta', 'Second');
                INSERT INTO concepts (id, name, definition) VALUES ('c3', 'Gamma', 'Third');
                INSERT INTO concept_edges (source_id, target_id, weight, edge_type)
                    VALUES ('c1', 'c2', 1.5, 'co_occurrence');
                INSERT INTO concept_edges (source_id, target_id, weight, edge_type)
                    VALUES ('c3', 'c1', 0.8, 'co_occurrence');
            """)

        result = extractor.find_related_concepts("Alpha")

        assert len(result) == 2
        names = {c.name for c in result}
        assert names == {"Beta", "Gamma"}

    def test_returns_empty_for_unknown_concept(self, extractor):
        """Unknown concept name returns empty list."""
        result = extractor.find_related_concepts("Unknown Concept")
        assert result == []

    def test_returns_empty_for_isolated_concept(self, extractor, db):
        """Concept with no edges returns empty list."""
        with db.connection() as conn:
            conn.execute(
                "INSERT INTO concepts (id, name, definition) VALUES (?, ?, ?)",
                ("c1", "Isolated", "No connections"),
            )
            conn.commit()

        result = extractor.find_related_concepts("Isolated")
        assert result == []

    def test_weight_ordering(self, extractor, db):
        """Related concepts are returned ordered by edge weight (desc)."""
        with db.connection() as conn:
            conn.executescript("""
                INSERT INTO concepts (id, name) VALUES ('c1', 'Hub');
                INSERT INTO concepts (id, name) VALUES ('c2', 'Strong');
                INSERT INTO concepts (id, name) VALUES ('c3', 'Weak');
                INSERT INTO concept_edges (source_id, target_id, weight) VALUES ('c1', 'c2', 5.0);
                INSERT INTO concept_edges (source_id, target_id, weight) VALUES ('c3', 'c1', 1.0);
            """)

        result = extractor.find_related_concepts("Hub")
        assert len(result) == 2
        assert result[0].name == "Strong"  # Higher weight first
        assert result[1].name == "Weak"


# ---------------------------------------------------------------------------
# Test: persistence and deduplication
# ---------------------------------------------------------------------------


class TestPersistenceAndDedup:
    """Tests for DB persistence and concept deduplication."""

    @pytest.mark.asyncio
    async def test_deduplicates_concepts_by_name(
        self, extractor, db, mock_provider, sample_document_id
    ):
        """Same concept extracted twice is stored only once."""
        mock_provider._generate_mock.return_value = json.dumps({
            "concepts": [
                {"name": "Neural Network", "definition": "A model."},
            ]
        })

        # Extract twice for same document
        await extractor.extract_from_document(sample_document_id)
        await extractor.extract_from_document(sample_document_id)

        rows = db.fetchall("SELECT * FROM concepts WHERE name = ?", ("Neural Network",))
        assert len(rows) == 1  # Only one row, not two

    @pytest.mark.asyncio
    async def test_links_multiple_documents_to_concept(
        self, extractor, db, mock_provider
    ):
        """Same concept from different documents links to both."""
        # Create two documents with summaries so text is available
        for i in range(2):
            with db.connection() as conn:
                conn.execute(
                    """INSERT INTO documents
                       (id, file_path, file_hash, title, summary, indexed_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, datetime('now'), datetime('now'))""",
                    (f"doc-{i}", f"/test/{i}.pdf", f"hash{i}", f"Paper {i}",
                     f"Paper about machine learning {i}."),
                )
                conn.commit()

        mock_provider._generate_mock.return_value = json.dumps({
            "concepts": [
                {"name": "Machine Learning", "definition": "Learning from data."},
            ]
        })

        await extractor.extract_from_document("doc-0")
        await extractor.extract_from_document("doc-1")

        # Check mapping
        mappings = db.fetchall(
            "SELECT * FROM concept_document_map WHERE concept_id IN "
            "(SELECT id FROM concepts WHERE name = ?)",
            ("Machine Learning",),
        )
        assert len(mappings) == 2

    @pytest.mark.asyncio
    async def test_concept_document_map_recorded(
        self, extractor, db, mock_provider, sample_document_id
    ):
        """The concept-document mapping is properly recorded."""
        mock_provider._generate_mock.return_value = json.dumps({
            "concepts": [
                {"name": "Test Concept", "definition": "A test."},
            ]
        })

        await extractor.extract_from_document(sample_document_id)

        mappings = db.fetchall(
            "SELECT * FROM concept_document_map WHERE document_id = ?",
            (sample_document_id,),
        )
        assert len(mappings) == 1


class TestDeduplication:
    """Test semantic deduplication of concepts."""

    @pytest.mark.asyncio
    async def test_deduplicates_case_variants(self, extractor, mock_provider):
        """Should deduplicate concepts that differ only in case."""
        mock_provider._generate_mock.return_value = json.dumps({
            "concepts": [
                {"name": "Neural Networks", "definition": "First."},
                {"name": "neural networks", "definition": "Second."},
                {"name": "NEURAL NETWORKS", "definition": "Third."},
            ]
        })

        concepts = await extractor.extract_from_text("Some text")
        assert len(concepts) == 1
        assert concepts[0].name == "Neural Networks"

    @pytest.mark.asyncio
    async def test_deduplicates_punctuation(self, extractor, mock_provider):
        """Should deduplicate concepts with trailing punctuation."""
        mock_provider._generate_mock.return_value = json.dumps({
            "concepts": [
                {"name": "Machine Learning", "definition": "First."},
                {"name": "Machine Learning.", "definition": "Second."},
                {"name": "Machine Learning!", "definition": "Third."},
            ]
        })

        concepts = await extractor.extract_from_text("Some text")
        assert len(concepts) == 1
        assert concepts[0].name == "Machine Learning"

    @pytest.mark.asyncio
    async def test_deduplicates_whitespace(self, extractor, mock_provider):
        """Should deduplicate concepts with different whitespace."""
        mock_provider._generate_mock.return_value = json.dumps({
            "concepts": [
                {"name": "Deep Learning", "definition": "First."},
                {"name": "Deep  Learning", "definition": "Second."},
                {"name": "Deep Learning ", "definition": "Third."},
            ]
        })

        concepts = await extractor.extract_from_text("Some text")
        assert len(concepts) == 1
        assert concepts[0].name == "Deep Learning"

    @pytest.mark.asyncio
    async def test_keeps_unique_concepts(self, extractor, mock_provider):
        """Should keep genuinely different concepts."""
        mock_provider._generate_mock.return_value = json.dumps({
            "concepts": [
                {"name": "Neural Networks", "definition": "First."},
                {"name": "Machine Learning", "definition": "Second."},
                {"name": "Deep Learning", "definition": "Third."},
            ]
        })

        concepts = await extractor.extract_from_text("Some text")
        assert len(concepts) == 3
        names = {c.name for c in concepts}
        assert names == {"Neural Networks", "Machine Learning", "Deep Learning"}

    @pytest.mark.asyncio
    async def test_persistence_deduplicates_case_insensitive(
        self, extractor, db, mock_provider, sample_document_id
    ):
        """Database persistence should merge case variants."""
        mock_provider._generate_mock.return_value = json.dumps({
            "concepts": [
                {"name": "Python", "definition": "A programming language."},
            ]
        })

        # First extraction
        await extractor.extract_from_document(sample_document_id)

        # Second extraction with different case
        mock_provider._generate_mock.return_value = json.dumps({
            "concepts": [
                {"name": "python", "definition": "A snake."},
            ]
        })

        # Create another document
        from datetime import datetime
        now = datetime.now().isoformat()
        db.execute(
            "INSERT INTO documents (id, title, file_path, file_hash, indexed_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("doc-2", "Another", "/path", "hash2", now, now),
        )
        db.execute(
            "INSERT INTO chunks (id, document_id, content, chunk_index) "
            "VALUES (?, ?, ?, ?)",
            ("chunk-2", "doc-2", "Some content about python.", 0),
        )

        await extractor.extract_from_document("doc-2")

        # Should only have one concept (merged)
        concepts = db.fetchall("SELECT * FROM concepts WHERE LOWER(name) = 'python'")
        assert len(concepts) == 1
        assert concepts[0]["frequency"] == 2  # Incremented twice
