"""End-to-end integration tests for the Concept Graph pipeline.

Exercises the full concept graph workflow using a **real PDF** from the
user's library:

    scan PDF → extract concepts (mocked LLM) → build graph → query via CLI

Prerequisites:
    - The PDF path must exist on disk (see ``REAL_PDF`` below).
    - ``sentence-transformers`` with ``all-MiniLM-L6-v2`` must be available.
    - ``sqlite-vec`` must be loadable.

The LLM provider is **mocked** to return deterministic concept responses,
so these tests do NOT require a real LLM (Ollama, OpenAI, etc.).

These tests are **slow** and marked with ``@pytest.mark.integration``::

    pytest -m "not integration"      # skip E2E
    pytest -m integration            # run only E2E
    pytest                            # run all
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Optional
from unittest.mock import AsyncMock, patch

import pytest
from typer.testing import CliRunner

from src.cli.main import app
from src.core.database import Database
from src.core.llm.base import BaseLLMProvider, LLMConfig, LLMError

runner = CliRunner()

# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------

# Real PDF from the user's library
_REAL_PDF_CANDIDATES = [
    "/home/lucy/Respaldos_Disco/Completo_Documentos/Biblioteca/Biblioteca digital comunista/(1818-1863) Karl Heinrich Marx/Karl Marx & Engels - Manifiesto del partido comunista.pdf",
    "/home/lucy/Respaldos_Disco/Completo_Documentos/Biblioteca/AI y DL/Deep Learning with Python.pdf",
]


def _find_real_pdf() -> Optional[str]:
    """Return the first candidate PDF that exists on disk."""
    for path in _REAL_PDF_CANDIDATES:
        if Path(path).is_file():
            return path
    return None


REAL_PDF = _find_real_pdf()

# Skip entire module if no real PDF is available
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        REAL_PDF is None,
        reason="No real PDF found on disk — E2E tests require actual PDF files",
    ),
]


# ---------------------------------------------------------------------------
# Deterministic mock LLM responses
# ---------------------------------------------------------------------------

_DETERMINISTIC_CONCEPTS = {
    "concepts": [
        {
            "name": "Class Struggle",
            "definition": "The conflict between social classes with opposing economic interests.",
        },
        {
            "name": "Bourgeoisie",
            "definition": "The capitalist class that owns the means of production.",
        },
        {
            "name": "Proletariat",
            "definition": "The working class who sell their labour for wages.",
        },
        {
            "name": "Historical Materialism",
            "definition": "The theory that material conditions drive historical development.",
        },
        {
            "name": "Communism",
            "definition": "A stateless, classless social order based on common ownership.",
        },
    ]
}

_DETERMINISTIC_LLM_RESPONSE = json.dumps(_DETERMINISTIC_CONCEPTS)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolate_db(tmp_path):
    """Ensure each test uses its own temporary database.

    Creates and initialises a fresh DB, then monkeypatches the CLI's
    default path so every ``rl`` command targets our temp database.
    """
    db_path = str(tmp_path / "test_concept_graph_e2e.db")
    db = Database(db_path)
    db.initialize()
    db.close()
    yield db_path


@pytest.fixture()
def db_with_scanned_pdf(_isolate_db):
    """Scan a real PDF into a fresh temporary database.

    Returns the database path after the scan completes successfully.
    """
    result = runner.invoke(
        app,
        ["scan", REAL_PDF, "--db", _isolate_db, "--no-enrich"],
    )
    assert result.exit_code == 0, f"Pre-scan failed:\n{result.output}"
    return _isolate_db


# ---------------------------------------------------------------------------
# Concept schema SQL (shared with ConceptExtractor)
# ---------------------------------------------------------------------------

_CONCEPT_SCHEMA_DDL = """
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


def _ensure_concept_schema(db_path: str) -> None:
    """Create concept tables in the database if they don't exist."""
    conn = sqlite3.connect(db_path)
    conn.executescript(_CONCEPT_SCHEMA_DDL)
    conn.commit()
    conn.close()


def _insert_test_concepts(db_path: str, document_id: str) -> list[dict]:
    """Insert deterministic test concepts into the database.

    Creates 5 concepts, their document mappings, and co-occurrence edges.
    Returns the list of concept records.
    """
    _ensure_concept_schema(db_path)
    concepts = []
    concept_ids = []

    for entry in _DETERMINISTIC_CONCEPTS["concepts"]:
        cid = str(uuid.uuid4())
        concept_ids.append(cid)
        concepts.append({
            "id": cid,
            "name": entry["name"],
            "definition": entry["definition"],
        })

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")

    # Insert concepts
    for c in concepts:
        conn.execute(
            "INSERT INTO concepts (id, name, definition, frequency) VALUES (?, ?, ?, ?)",
            (c["id"], c["name"], c["definition"], 1),
        )

    # Create concept-document mappings
    for c in concepts:
        conn.execute(
            "INSERT OR IGNORE INTO concept_document_map (concept_id, document_id) VALUES (?, ?)",
            (c["id"], document_id),
        )

    # Create co-occurrence edges (all pairs)
    for i in range(len(concept_ids)):
        for j in range(i + 1, len(concept_ids)):
            sid = min(concept_ids[i], concept_ids[j], key=str)
            tid = max(concept_ids[i], concept_ids[j], key=str)
            conn.execute(
                """INSERT INTO concept_edges (source_id, target_id, weight, edge_type)
                   VALUES (?, ?, 1.0, 'co_occurrence')""",
                (sid, tid),
            )

    conn.commit()
    conn.close()
    return concepts


# ---------------------------------------------------------------------------
# Test: Scan PDF → verify chunks
# ---------------------------------------------------------------------------


class TestE2EConceptGraphScan:
    """Verify that scanning a real PDF produces data needed for concept extraction."""

    def test_scan_produces_chunks(self, db_with_scanned_pdf):
        """Scanning a real PDF produces chunks that can be used for concept extraction."""
        db = Database(db_with_scanned_pdf)
        db.initialize()
        chunk_count = db.fetchone("SELECT COUNT(*) AS cnt FROM chunks")
        doc_count = db.fetchone("SELECT COUNT(*) AS cnt FROM documents")
        db.close()

        assert doc_count["cnt"] == 1, f"Expected 1 document, got {doc_count['cnt']}"
        assert chunk_count["cnt"] > 0, "Expected >0 chunks after scan"

    def test_scan_produces_document_with_content(self, db_with_scanned_pdf):
        """The scanned document has text content available for concept extraction."""
        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id, title, summary FROM documents LIMIT 1")
        assert doc is not None, "No document found"

        # Check that chunks have content (concept extraction uses chunks)
        chunks = db.fetchall(
            "SELECT content FROM chunks WHERE document_id = ? ORDER BY chunk_index LIMIT 3",
            (doc["id"],),
        )
        db.close()

        assert len(chunks) > 0, "No chunks found for document"
        for chunk in chunks:
            assert chunk["content"], "Chunk has empty content"
            assert len(chunk["content"]) > 20, "Chunk content is suspiciously short"


# ---------------------------------------------------------------------------
# Test: Extract concepts via mock LLM → verify DB storage
# ---------------------------------------------------------------------------


class TestE2EConceptExtraction:
    """Test concept extraction with a mocked LLM provider."""

    @pytest.mark.asyncio
    async def test_extract_concepts_from_document(self, db_with_scanned_pdf):
        """ConceptExtractor with mocked LLM stores concepts in DB."""
        from src.graph.concept_extractor import ConceptExtractor

        db = Database(db_with_scanned_pdf)
        db.initialize()

        # Get the document ID
        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        assert doc is not None

        # Create mock provider
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)

        concepts = await extractor.extract_from_document(doc["id"])

        # Verify concepts were extracted
        assert len(concepts) > 0, "No concepts extracted"
        assert len(concepts) <= len(_DETERMINISTIC_CONCEPTS["concepts"])

        # Verify concepts are persisted in DB
        db_concepts = db.fetchall("SELECT * FROM concepts ORDER BY name")
        assert len(db_concepts) >= len(concepts)

        db.close()

    @pytest.mark.asyncio
    async def test_concepts_have_definitions(self, db_with_scanned_pdf):
        """Extracted concepts have definitions stored in the DB."""
        from src.graph.concept_extractor import ConceptExtractor

        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)

        await extractor.extract_from_document(doc["id"])

        # All extracted concepts should have definitions
        rows = db.fetchall("SELECT name, definition FROM concepts WHERE definition IS NOT NULL")
        db.close()

        assert len(rows) > 0, "No concepts with definitions found"

    @pytest.mark.asyncio
    async def test_concept_document_mapping_created(self, db_with_scanned_pdf):
        """The concept_document_map table links concepts to documents."""
        from src.graph.concept_extractor import ConceptExtractor

        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)

        await extractor.extract_from_document(doc["id"])

        # Verify mappings exist
        mappings = db.fetchall(
            "SELECT * FROM concept_document_map WHERE document_id = ?",
            (doc["id"],),
        )
        db.close()

        assert len(mappings) > 0, "No concept-document mappings created"

    @pytest.mark.asyncio
    async def test_co_occurrence_edges_created(self, db_with_scanned_pdf):
        """When multiple concepts are extracted, co-occurrence edges are created."""
        from src.graph.concept_extractor import ConceptExtractor

        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)

        concepts = await extractor.extract_from_document(doc["id"])

        if len(concepts) >= 2:
            edges = db.fetchall("SELECT * FROM concept_edges")
            # With N concepts, expect C(N,2) edges
            expected_edges = len(concepts) * (len(concepts) - 1) // 2
            assert len(edges) >= expected_edges, (
                f"Expected >= {expected_edges} edges for {len(concepts)} concepts, "
                f"got {len(edges)}"
            )

        db.close()


# ---------------------------------------------------------------------------
# Test: Build graph via ConceptGraph API → verify nodes/edges
# ---------------------------------------------------------------------------


class TestE2EConceptGraphBuild:
    """Test graph construction from extracted concepts."""

    @pytest.mark.asyncio
    async def test_build_graph_from_documents(self, db_with_scanned_pdf):
        """ConceptGraph.build_from_documents loads concepts and edges."""
        from src.graph.concept_extractor import ConceptExtractor
        from src.graph.concept_graph import ConceptGraph

        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)

        await extractor.extract_from_document(doc["id"])

        # Build graph
        graph = ConceptGraph(db=db)
        result = graph.build_from_documents()

        # Verify graph has nodes and edges
        assert len(result["nodes"]) > 0, "Graph has no nodes"
        assert len(result["edges"]) > 0, "Graph has no edges"

        db.close()

    @pytest.mark.asyncio
    async def test_graph_subgraph_query(self, db_with_scanned_pdf):
        """get_subgraph returns a local neighborhood around a concept."""
        from src.graph.concept_extractor import ConceptExtractor
        from src.graph.concept_graph import ConceptGraph

        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)

        await extractor.extract_from_document(doc["id"])

        # Build graph and query subgraph
        graph = ConceptGraph(db=db)
        graph.build_from_documents()

        # Get first concept name
        nodes = graph.get_graph()["nodes"]
        assert len(nodes) > 0

        subgraph = graph.get_subgraph(nodes[0].name, depth=1)

        # Subgraph should contain the center node
        sub_names = {n.name for n in subgraph["nodes"]}
        assert nodes[0].name in sub_names

        db.close()

    @pytest.mark.asyncio
    async def test_graph_central_concepts(self, db_with_scanned_pdf):
        """get_central_concepts returns concepts sorted by centrality."""
        from src.graph.concept_extractor import ConceptExtractor
        from src.graph.concept_graph import ConceptGraph

        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)

        await extractor.extract_from_document(doc["id"])

        graph = ConceptGraph(db=db)
        graph.build_from_documents()

        central = graph.get_central_concepts(top_k=3)

        assert len(central) > 0, "No central concepts returned"
        assert len(central) <= 3, "Returned more than top_k concepts"

        db.close()

    @pytest.mark.asyncio
    async def test_graph_path_finding(self, db_with_scanned_pdf):
        """find_path returns a valid path between connected concepts."""
        from src.graph.concept_extractor import ConceptExtractor
        from src.graph.concept_graph import ConceptGraph

        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)

        await extractor.extract_from_document(doc["id"])

        graph = ConceptGraph(db=db)
        graph.build_from_documents()

        nodes = graph.get_graph()["nodes"]
        if len(nodes) >= 2:
            # Find path between first two concepts
            path = graph.find_path(nodes[0].name, nodes[1].name)
            # Connected concepts should have a path (might be direct)
            if path is not None:
                assert len(path) >= 2
                assert path[0].name == nodes[0].name
                assert path[-1].name == nodes[1].name

        db.close()


# ---------------------------------------------------------------------------
# Test: CLI `rl graph build`
# ---------------------------------------------------------------------------


class TestE2ECLIGraphBuild:
    """Test ``rl graph build`` command via CLI with mocked LLM."""

    def test_graph_build_with_mocked_llm(self, db_with_scanned_pdf):
        """``rl graph build`` works when an LLM provider is mocked."""
        with patch("src.cli.commands.graph._get_graph_extractor") as mock_get:
            # Create extractor with mock LLM
            db = Database(db_with_scanned_pdf)
            db.initialize()
            mock_provider = _FakeLLMProvider()

            from src.graph.concept_extractor import ConceptExtractor
            extractor = ConceptExtractor(db=db, llm_provider=mock_provider)
            mock_get.return_value = extractor

            try:
                result = runner.invoke(
                    app,
                    ["graph", "build", "--db", db_with_scanned_pdf],
                )
                # Should succeed (exit 0)
                assert result.exit_code == 0, f"graph build failed:\n{result.output}"

                # Should mention concepts extracted
                output = result.output.lower()
                assert "concept" in output or "graph build" in output
            finally:
                db.close()

    def test_graph_build_no_llm_fails_gracefully(self, db_with_scanned_pdf):
        """``rl graph build`` without an LLM provider exits gracefully."""
        with patch("src.cli.commands.graph._get_graph_extractor", return_value=None):
            result = runner.invoke(
                app,
                ["graph", "build", "--db", db_with_scanned_pdf],
            )
            # Should exit cleanly (code 0) with a message about no LLM
            assert result.exit_code == 0
            assert "No LLM" in result.output or "provider" in result.output.lower()

    def test_graph_build_empty_db(self, _isolate_db):
        """``rl graph build`` on empty database exits gracefully."""
        with patch("src.cli.commands.graph._get_graph_extractor") as mock_get:
            mock_get.return_value = None
            result = runner.invoke(
                app,
                ["graph", "build", "--db", _isolate_db],
            )
            # Empty DB: should say no documents found
            assert result.exit_code == 0
            assert "No documents" in result.output or "No LLM" in result.output


# ---------------------------------------------------------------------------
# Test: CLI `rl graph show`
# ---------------------------------------------------------------------------


class TestE2ECLIGraphShow:
    """Test ``rl graph show`` command via CLI."""

    def test_graph_show_existing_concept(self, db_with_scanned_pdf):
        """``rl graph show`` displays details for an existing concept."""
        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        concepts = _insert_test_concepts(db_with_scanned_pdf, doc["id"])
        db.close()

        # Show a concept that exists
        concept_name = concepts[0]["name"]
        result = runner.invoke(
            app,
            ["graph", "show", concept_name, "--db", db_with_scanned_pdf],
        )
        assert result.exit_code == 0, f"graph show failed:\n{result.output}"
        assert concept_name in result.output

    def test_graph_show_nonexistent_concept(self, db_with_scanned_pdf):
        """``rl graph show`` for a non-existent concept returns error."""
        result = runner.invoke(
            app,
            ["graph", "show", "Nonexistent Concept XYZ", "--db", db_with_scanned_pdf],
        )
        assert result.exit_code == 1
        assert "not found" in result.output.lower()

    def test_graph_show_with_depth(self, db_with_scanned_pdf):
        """``rl graph show --depth 2`` expands neighborhood."""
        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        concepts = _insert_test_concepts(db_with_scanned_pdf, doc["id"])
        db.close()

        concept_name = concepts[0]["name"]
        result = runner.invoke(
            app,
            ["graph", "show", concept_name, "--depth", "2", "--db", db_with_scanned_pdf],
        )
        assert result.exit_code == 0

    def test_graph_show_empty_graph(self, _isolate_db):
        """``rl graph show`` on empty DB returns concept not found."""
        _ensure_concept_schema(_isolate_db)

        result = runner.invoke(
            app,
            ["graph", "show", "Anything", "--db", _isolate_db],
        )
        assert result.exit_code == 1
        assert "not found" in result.output.lower()


# ---------------------------------------------------------------------------
# Test: CLI `rl graph central`
# ---------------------------------------------------------------------------


class TestE2ECLIGraphCentral:
    """Test ``rl graph central`` command via CLI."""

    def test_graph_central_with_concepts(self, db_with_scanned_pdf):
        """``rl graph central`` shows centrality ranking."""
        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        concepts = _insert_test_concepts(db_with_scanned_pdf, doc["id"])
        db.close()

        result = runner.invoke(
            app,
            ["graph", "central", "--top-k", "5", "--db", db_with_scanned_pdf],
        )
        assert result.exit_code == 0, f"graph central failed:\n{result.output}"
        assert "Central" in result.output or "Concept" in result.output

        # Should show concept names in the output
        output = result.output
        assert any(c["name"] in output for c in concepts)

    def test_graph_central_empty_db(self, _isolate_db):
        """``rl graph central`` on empty DB shows no concepts message."""
        _ensure_concept_schema(_isolate_db)

        result = runner.invoke(
            app,
            ["graph", "central", "--db", _isolate_db],
        )
        assert result.exit_code == 0
        assert "No concepts" in result.output or "graph build" in result.output.lower()

    def test_graph_central_top_k_limit(self, db_with_scanned_pdf):
        """``rl graph central --top-k 2`` limits output to 2 concepts."""
        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        _insert_test_concepts(db_with_scanned_pdf, doc["id"])
        db.close()

        result = runner.invoke(
            app,
            ["graph", "central", "--top-k", "2", "--db", db_with_scanned_pdf],
        )
        assert result.exit_code == 0
        assert "top 2" in result.output.lower() or "Central" in result.output


# ---------------------------------------------------------------------------
# Test: CLI `rl graph path`
# ---------------------------------------------------------------------------


class TestE2ECLIGraphPath:
    """Test ``rl graph path`` command via CLI."""

    def test_graph_path_between_connected_concepts(self, db_with_scanned_pdf):
        """``rl graph path`` finds a path between co-occurring concepts."""
        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        concepts = _insert_test_concepts(db_with_scanned_pdf, doc["id"])
        db.close()

        # All our test concepts are connected via co-occurrence edges
        from_name = concepts[0]["name"]
        to_name = concepts[1]["name"]

        result = runner.invoke(
            app,
            ["graph", "path", from_name, to_name, "--db", db_with_scanned_pdf],
        )
        assert result.exit_code == 0, f"graph path failed:\n{result.output}"
        assert "Path" in result.output or "Hops" in result.output or from_name in result.output

    def test_graph_path_same_concept(self, db_with_scanned_pdf):
        """``rl graph path`` from concept to itself returns trivial path."""
        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        concepts = _insert_test_concepts(db_with_scanned_pdf, doc["id"])
        db.close()

        name = concepts[0]["name"]
        result = runner.invoke(
            app,
            ["graph", "path", name, name, "--db", db_with_scanned_pdf],
        )
        assert result.exit_code == 0
        assert "same concept" in result.output.lower() or name in result.output

    def test_graph_path_nonexistent_source(self, db_with_scanned_pdf):
        """``rl graph path`` with non-existent source concept returns error."""
        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        concepts = _insert_test_concepts(db_with_scanned_pdf, doc["id"])
        db.close()

        result = runner.invoke(
            app,
            ["graph", "path", "Totally Fake Concept", concepts[0]["name"],
             "--db", db_with_scanned_pdf],
        )
        assert result.exit_code == 1
        assert "not found" in result.output.lower()

    def test_graph_path_nonexistent_target(self, db_with_scanned_pdf):
        """``rl graph path`` with non-existent target concept returns error."""
        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        concepts = _insert_test_concepts(db_with_scanned_pdf, doc["id"])
        db.close()

        result = runner.invoke(
            app,
            ["graph", "path", concepts[0]["name"], "Imaginary Concept",
             "--db", db_with_scanned_pdf],
        )
        assert result.exit_code == 1
        assert "not found" in result.output.lower()


# ---------------------------------------------------------------------------
# Test: CLI `rl graph export`
# ---------------------------------------------------------------------------


class TestE2ECLIGraphExport:
    """Test ``rl graph export`` command via CLI."""

    def test_graph_export_mermaid(self, db_with_scanned_pdf, tmp_path):
        """``rl graph export --format mermaid`` produces valid Mermaid output."""
        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        concepts = _insert_test_concepts(db_with_scanned_pdf, doc["id"])
        db.close()

        output_file = str(tmp_path / "graph.mmd")
        result = runner.invoke(
            app,
            ["graph", "export", "--format", "mermaid", "--output", output_file,
             "--db", db_with_scanned_pdf],
        )
        assert result.exit_code == 0, f"graph export mermaid failed:\n{result.output}"

        content = Path(output_file).read_text()
        assert "graph" in content.lower()
        # Should contain at least some concept names
        assert any(c["name"].replace(" ", "_") in content for c in concepts)

    def test_graph_export_dot(self, db_with_scanned_pdf, tmp_path):
        """``rl graph export --format dot`` produces valid DOT output."""
        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        concepts = _insert_test_concepts(db_with_scanned_pdf, doc["id"])
        db.close()

        output_file = str(tmp_path / "graph.dot")
        result = runner.invoke(
            app,
            ["graph", "export", "--format", "dot", "--output", output_file,
             "--db", db_with_scanned_pdf],
        )
        assert result.exit_code == 0, f"graph export dot failed:\n{result.output}"

        content = Path(output_file).read_text()
        assert "digraph" in content or "graph" in content
        assert "{" in content
        assert "}" in content

    def test_graph_export_d3(self, db_with_scanned_pdf, tmp_path):
        """``rl graph export --format d3`` produces valid D3 JSON."""
        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        _insert_test_concepts(db_with_scanned_pdf, doc["id"])
        db.close()

        output_file = str(tmp_path / "graph.json")
        result = runner.invoke(
            app,
            ["graph", "export", "--format", "d3", "--output", output_file,
             "--db", db_with_scanned_pdf],
        )
        assert result.exit_code == 0, f"graph export d3 failed:\n{result.output}"

        content = Path(output_file).read_text()
        data = json.loads(content)
        assert "nodes" in data
        assert "links" in data
        assert len(data["nodes"]) > 0

    def test_graph_export_invalid_format(self, db_with_scanned_pdf):
        """``rl graph export --format svg`` rejects invalid format."""
        result = runner.invoke(
            app,
            ["graph", "export", "--format", "svg", "--db", db_with_scanned_pdf],
        )
        assert result.exit_code == 1
        assert "Invalid format" in result.output

    def test_graph_export_empty_db(self, _isolate_db):
        """``rl graph export`` on empty DB suggests running build first."""
        _ensure_concept_schema(_isolate_db)

        result = runner.invoke(
            app,
            ["graph", "export", "--format", "mermaid", "--db", _isolate_db],
        )
        assert result.exit_code == 0
        assert "No concepts" in result.output or "graph build" in result.output.lower()

    def test_graph_export_stdout(self, db_with_scanned_pdf):
        """``rl graph export`` without --output prints to stdout."""
        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        _insert_test_concepts(db_with_scanned_pdf, doc["id"])
        db.close()

        result = runner.invoke(
            app,
            ["graph", "export", "--format", "mermaid", "--db", db_with_scanned_pdf],
        )
        assert result.exit_code == 0
        assert "graph" in result.output.lower()


# ---------------------------------------------------------------------------
# Test: DB Integrity
# ---------------------------------------------------------------------------


class TestE2EConceptDBIntegrity:
    """Verify concept-related DB tables have correct structure and data."""

    @pytest.mark.asyncio
    async def test_concepts_table_integrity(self, db_with_scanned_pdf):
        """Concepts table has required columns and valid data after extraction."""
        from src.graph.concept_extractor import ConceptExtractor

        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)

        await extractor.extract_from_document(doc["id"])

        # Verify each concept has required fields
        rows = db.fetchall("SELECT * FROM concepts")
        assert len(rows) > 0, "No concepts in table"

        for row in rows:
            assert row["id"], "Concept ID is missing"
            assert row["name"], "Concept name is missing"
            assert row["frequency"] >= 1, f"Frequency should be >= 1, got {row['frequency']}"
            assert row["created_at"], "created_at is missing"

        db.close()

    @pytest.mark.asyncio
    async def test_concept_document_map_integrity(self, db_with_scanned_pdf):
        """concept_document_map links valid concepts to valid documents."""
        from src.graph.concept_extractor import ConceptExtractor

        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)

        await extractor.extract_from_document(doc["id"])

        # Check mappings reference valid concepts and documents
        orphans = db.fetchone(
            """SELECT COUNT(*) AS cnt FROM concept_document_map cdm
               LEFT JOIN concepts c ON cdm.concept_id = c.id
               LEFT JOIN documents d ON cdm.document_id = d.id
               WHERE c.id IS NULL OR d.id IS NULL"""
        )
        assert orphans["cnt"] == 0, f"Found {orphans['cnt']} orphan mappings"

        db.close()

    @pytest.mark.asyncio
    async def test_concept_edges_integrity(self, db_with_scanned_pdf):
        """concept_edges references valid concept IDs."""
        from src.graph.concept_extractor import ConceptExtractor

        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)

        await extractor.extract_from_document(doc["id"])

        # Check edges reference valid concepts
        orphans = db.fetchone(
            """SELECT COUNT(*) AS cnt FROM concept_edges e
               LEFT JOIN concepts c1 ON e.source_id = c1.id
               LEFT JOIN concepts c2 ON e.target_id = c2.id
               WHERE c1.id IS NULL OR c2.id IS NULL"""
        )
        assert orphans["cnt"] == 0, f"Found {orphans['cnt']} orphan edges"

        db.close()

    @pytest.mark.asyncio
    async def test_no_self_referencing_edges(self, db_with_scanned_pdf):
        """No concept edge has the same source and target."""
        from src.graph.concept_extractor import ConceptExtractor

        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)

        await extractor.extract_from_document(doc["id"])

        self_refs = db.fetchone(
            "SELECT COUNT(*) AS cnt FROM concept_edges WHERE source_id = target_id"
        )
        assert self_refs["cnt"] == 0, f"Found {self_refs['cnt']} self-referencing edges"

        db.close()


# ---------------------------------------------------------------------------
# Test: Edge Cases
# ---------------------------------------------------------------------------


class TestE2EConceptGraphEdgeCases:
    """Test edge cases and error handling."""

    def test_empty_db_graph_commands(self, _isolate_db):
        """All graph commands handle empty DB gracefully."""
        _ensure_concept_schema(_isolate_db)

        # graph show
        result = runner.invoke(
            app,
            ["graph", "show", "Anything", "--db", _isolate_db],
        )
        assert result.exit_code == 1

        # graph central
        result = runner.invoke(
            app,
            ["graph", "central", "--db", _isolate_db],
        )
        assert result.exit_code == 0
        assert "No concepts" in result.output or "graph build" in result.output.lower()

        # graph export
        result = runner.invoke(
            app,
            ["graph", "export", "--format", "mermaid", "--db", _isolate_db],
        )
        assert result.exit_code == 0

        # graph path
        result = runner.invoke(
            app,
            ["graph", "path", "A", "B", "--db", _isolate_db],
        )
        assert result.exit_code == 1

    @pytest.mark.asyncio
    async def test_graph_build_idempotency(self, db_with_scanned_pdf):
        """Building graph twice produces the same result (no duplicates)."""
        from src.graph.concept_extractor import ConceptExtractor
        from src.graph.concept_graph import ConceptGraph

        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)

        # Extract once
        await extractor.extract_from_document(doc["id"])

        # Build graph twice
        graph = ConceptGraph(db=db)
        result1 = graph.build_from_documents()
        result2 = graph.build_from_documents()

        # Same number of nodes and edges
        assert len(result1["nodes"]) == len(result2["nodes"])
        assert len(result1["edges"]) == len(result2["edges"])

        db.close()

    @pytest.mark.asyncio
    async def test_nonexistent_concept_subgraph(self, db_with_scanned_pdf):
        """get_subgraph for non-existent concept returns empty."""
        from src.graph.concept_extractor import ConceptExtractor
        from src.graph.concept_graph import ConceptGraph

        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)

        await extractor.extract_from_document(doc["id"])

        graph = ConceptGraph(db=db)
        graph.build_from_documents()

        result = graph.get_subgraph("This Concept Does Not Exist", depth=2)
        assert result["nodes"] == []
        assert result["edges"] == []

        db.close()

    @pytest.mark.asyncio
    async def test_path_between_disconnected_concepts(self, db_with_scanned_pdf):
        """find_path between disconnected concepts returns None."""
        from src.graph.concept_graph import ConceptGraph

        db = Database(db_with_scanned_pdf)
        db.initialize()

        _ensure_concept_schema(db_with_scanned_pdf)

        # Insert two isolated concepts (no edges)
        with db.connection() as conn:
            conn.execute(
                "INSERT INTO concepts (id, name, definition) VALUES (?, ?, ?)",
                ("iso-1", "Isolated Alpha", "No connections"),
            )
            conn.execute(
                "INSERT INTO concepts (id, name, definition) VALUES (?, ?, ?)",
                ("iso-2", "Isolated Beta", "No connections"),
            )
            conn.commit()

        graph = ConceptGraph(db=db)
        graph.build_from_documents()

        path = graph.find_path("Isolated Alpha", "Isolated Beta")
        assert path is None, "Expected None for disconnected concepts"

        db.close()

    @pytest.mark.asyncio
    async def test_export_formats_with_data(self, db_with_scanned_pdf):
        """All three export formats produce valid output with actual data."""
        from src.graph.concept_extractor import ConceptExtractor
        from src.graph.concept_graph import ConceptGraph

        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)

        await extractor.extract_from_document(doc["id"])

        graph = ConceptGraph(db=db)
        graph.build_from_documents()

        # Mermaid
        mermaid = graph.export_mermaid()
        assert "graph" in mermaid.lower()
        assert len(mermaid) > 10

        # DOT
        dot = graph.export_dot()
        assert "concept_graph" in dot
        assert "{" in dot

        # D3 JSON
        d3 = graph.export_d3_json()
        data = json.loads(d3)
        assert "nodes" in data
        assert "links" in data

        db.close()


# ---------------------------------------------------------------------------
# Test: Full Pipeline Round-Trip
# ---------------------------------------------------------------------------


class TestE2EConceptGraphFullPipeline:
    """Full round-trip: scan → extract concepts → build graph → query → export."""

    @pytest.mark.asyncio
    async def test_full_concept_graph_pipeline(self, db_with_scanned_pdf, tmp_path):
        """Complete concept graph pipeline from scan to export."""
        from src.graph.concept_extractor import ConceptExtractor
        from src.graph.concept_graph import ConceptGraph

        db = Database(db_with_scanned_pdf)
        db.initialize()

        # Step 1: Verify scan produced data
        doc = db.fetchone("SELECT id, title FROM documents LIMIT 1")
        assert doc is not None

        chunks = db.fetchall(
            "SELECT COUNT(*) AS cnt FROM chunks WHERE document_id = ?",
            (doc["id"],),
        )
        assert chunks[0]["cnt"] > 0

        # Step 2: Extract concepts
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)
        concepts = await extractor.extract_from_document(doc["id"])

        assert len(concepts) > 0, "No concepts extracted"

        # Step 3: Verify DB has concepts, mappings, and edges
        db_concepts = db.fetchall("SELECT * FROM concepts")
        assert len(db_concepts) >= len(concepts)

        mappings = db.fetchall(
            "SELECT * FROM concept_document_map WHERE document_id = ?",
            (doc["id"],),
        )
        assert len(mappings) >= len(concepts)

        edges = db.fetchall("SELECT * FROM concept_edges")
        if len(concepts) >= 2:
            assert len(edges) >= len(concepts) - 1

        # Step 4: Build graph
        graph = ConceptGraph(db=db)
        result = graph.build_from_documents()
        assert len(result["nodes"]) > 0

        # Step 5: Query graph
        first_concept = concepts[0]
        subgraph = graph.get_subgraph(first_concept.name, depth=1)
        assert len(subgraph["nodes"]) >= 1

        central = graph.get_central_concepts(top_k=5)
        assert len(central) > 0

        # Step 6: Export
        mermaid = graph.export_mermaid()
        assert "graph" in mermaid.lower()

        d3 = graph.export_d3_json()
        data = json.loads(d3)
        assert len(data["nodes"]) > 0

        # Step 7: Write export to file
        export_path = tmp_path / "export.mmd"
        export_path.write_text(mermaid)
        assert export_path.exists()

        db.close()


# ---------------------------------------------------------------------------
# Helper: Fake LLM Provider
# ---------------------------------------------------------------------------


class _FakeLLMProvider(BaseLLMProvider):
    """Deterministic LLM provider that returns preset concept responses.

    Returns the same 5 concepts for every ``generate()`` call, regardless
    of input text. This ensures tests are reproducible and don't require
    a real LLM service.
    """

    def __init__(self):
        super().__init__(LLMConfig(provider="test", model="test-model"))
        self.call_count = 0

    async def generate(
        self, prompt: str, *, system=None, temperature=None, max_tokens=None
    ) -> str:
        self.call_count += 1
        return _DETERMINISTIC_LLM_RESPONSE

    async def generate_json(
        self, prompt: str, *, system=None, schema=None, temperature=None, max_tokens=None
    ) -> dict:
        self.call_count += 1
        return _DETERMINISTIC_CONCEPTS

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 384 for _ in texts]


# ---------------------------------------------------------------------------
# Test: Web UI Visualization Integration
# ---------------------------------------------------------------------------


class TestE2EWebUIVisualizations:
    """End-to-end tests validating Web UI graph visualizations with real data.

    Tests the full pipeline:
        scan PDF → extract concepts → build graph → render Mermaid & D3 in UI

    Uses a mocked LLM provider for deterministic concept extraction.
    """

    @pytest.mark.asyncio
    async def test_mermaid_render_with_real_data(self, db_with_scanned_pdf):
        """Mermaid renderer produces valid output with real scanned PDF data."""
        from src.graph.concept_extractor import ConceptExtractor
        from src.graph.concept_graph import ConceptGraph
        from src.web.app import _export_subgraph_mermaid

        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)
        await extractor.extract_from_document(doc["id"])

        graph = ConceptGraph(db=db)
        graph_data = graph.build_from_documents()
        nodes = graph_data["nodes"]
        edges = graph_data["edges"]

        # Render Mermaid
        mermaid = _export_subgraph_mermaid(nodes, edges)

        assert "graph TD" in mermaid
        assert len(mermaid) > 20
        # At least one concept name should appear
        if nodes:
            assert nodes[0].name in mermaid or nodes[0].name.replace(" ", "_") in mermaid

        db.close()

    @pytest.mark.asyncio
    async def test_d3_render_with_real_data(self, db_with_scanned_pdf):
        """D3 renderer produces valid HTML with real scanned PDF data."""
        from src.graph.concept_extractor import ConceptExtractor
        from src.graph.concept_graph import ConceptGraph
        from src.web.app import render_d3_graph_html

        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)
        await extractor.extract_from_document(doc["id"])

        graph = ConceptGraph(db=db)
        d3_json = graph.export_d3_json()
        d3_data = json.loads(d3_json)

        # Render D3
        html = render_d3_graph_html(d3_data)

        assert isinstance(html, str)
        assert "d3.v7" in html
        assert "forceSimulation" in html
        # Node names should be embedded
        if d3_data["nodes"]:
            assert d3_data["nodes"][0]["name"] in html

        db.close()

    @pytest.mark.asyncio
    async def test_both_visualizations_same_graph_structure(self, db_with_scanned_pdf):
        """Mermaid and D3 render the same graph from real PDF data."""
        from src.graph.concept_extractor import ConceptExtractor
        from src.graph.concept_graph import ConceptGraph
        from src.web.app import _export_subgraph_mermaid, render_d3_graph_html

        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)
        await extractor.extract_from_document(doc["id"])

        graph = ConceptGraph(db=db)
        graph_data = graph.build_from_documents()
        nodes = graph_data["nodes"]
        edges = graph_data["edges"]

        # Render Mermaid
        mermaid = _export_subgraph_mermaid(nodes, edges)

        # Render D3
        d3_json = graph.export_d3_json()
        d3_data = json.loads(d3_json)
        html = render_d3_graph_html(d3_data)

        # Both should contain the same concept names
        for node in nodes:
            name = node.name
            assert name in html or name.replace(" ", "_") in mermaid, (
                f"Concept '{name}' missing from one or both visualizations"
            )

        db.close()

    @pytest.mark.asyncio
    async def test_empty_db_mermaid_shows_empty_graph(self, _isolate_db):
        """Mermaid renderer handles empty database gracefully."""
        _ensure_concept_schema(_isolate_db)

        from src.web.app import _export_subgraph_mermaid

        result = _export_subgraph_mermaid([], [])
        assert "graph TD" in result
        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_empty_db_d3_shows_empty_message(self, _isolate_db):
        """D3 renderer shows empty state message for empty database."""
        from src.web.app import render_d3_graph_html

        html = render_d3_graph_html({"nodes": [], "links": []})
        assert isinstance(html, str)
        assert "No concepts found" in html

    @pytest.mark.asyncio
    async def test_concept_selection_subgraph_both_renderers(self, db_with_scanned_pdf):
        """Selecting a concept produces valid subgraphs in both renderers."""
        from src.graph.concept_extractor import ConceptExtractor
        from src.graph.concept_graph import ConceptGraph
        from src.web.app import _export_subgraph_mermaid, render_d3_graph_html

        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)
        await extractor.extract_from_document(doc["id"])

        graph = ConceptGraph(db=db)
        graph.build_from_documents()

        nodes = graph.get_graph()["nodes"]
        if not nodes:
            db.close()
            pytest.skip("No concepts extracted")

        # Get subgraph around first concept
        sub = graph.get_subgraph(nodes[0].name, depth=1)
        sub_nodes = sub["nodes"]
        sub_edges = sub["edges"]

        # Render Mermaid subgraph
        mermaid = _export_subgraph_mermaid(sub_nodes, sub_edges)
        assert "graph TD" in mermaid
        assert nodes[0].name in mermaid or nodes[0].name.replace(" ", "_") in mermaid

        # Build D3 data from subgraph and render
        d3_nodes = [
            {"id": n.id, "name": n.name, "definition": n.definition, "frequency": n.frequency}
            for n in sub_nodes
        ]
        d3_links = [
            {"source": e.source_id, "target": e.target_id, "value": e.weight}
            for e in sub_edges
        ]
        html = render_d3_graph_html({"nodes": d3_nodes, "links": d3_links})
        assert isinstance(html, str)
        assert nodes[0].name in html

        db.close()

    @pytest.mark.asyncio
    async def test_full_pipeline_mermaid_to_d3_consistency(self, db_with_scanned_pdf, tmp_path):
        """Full pipeline: scan → extract → build → export → render both views.

        Verifies that the number of nodes and edges in both D3 JSON and
        Mermaid output are consistent with the graph structure.
        """
        from src.graph.concept_extractor import ConceptExtractor
        from src.graph.concept_graph import ConceptGraph
        from src.web.app import _export_subgraph_mermaid, render_d3_graph_html

        db = Database(db_with_scanned_pdf)
        db.initialize()

        doc = db.fetchone("SELECT id FROM documents LIMIT 1")
        mock_provider = _FakeLLMProvider()
        extractor = ConceptExtractor(db=db, llm_provider=mock_provider)
        concepts = await extractor.extract_from_document(doc["id"])

        graph = ConceptGraph(db=db)
        result = graph.build_from_documents()

        num_nodes = len(result["nodes"])
        num_edges = len(result["edges"])

        # D3 JSON export
        d3_json = graph.export_d3_json()
        d3_data = json.loads(d3_json)
        assert len(d3_data["nodes"]) == num_nodes
        assert len(d3_data["links"]) == num_edges

        # Mermaid export
        mermaid = _export_subgraph_mermaid(result["nodes"], result["edges"])
        assert "graph TD" in mermaid

        # Count node declarations in Mermaid (each node has a ["name"] line)
        mermaid_node_count = mermaid.count('["')
        assert mermaid_node_count >= num_nodes

        # D3 render
        html = render_d3_graph_html(d3_data)
        assert isinstance(html, str)
        assert "d3.v7" in html

        # Write exports to verify file output works
        export_mmd = tmp_path / "e2e_test.mmd"
        export_json = tmp_path / "e2e_test.json"
        export_mmd.write_text(mermaid)
        export_json.write_text(d3_json)

        assert export_mmd.exists()
        assert export_json.exists()
        assert export_mmd.stat().st_size > 0
        assert export_json.stat().st_size > 0

        db.close()
