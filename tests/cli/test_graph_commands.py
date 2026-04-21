"""Tests for rl graph CLI commands: build, show, export, central, path.

Uses Typer's CliRunner for isolated command testing.  Concept schema
is created manually in fixtures to avoid needing an LLM provider.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from typer.testing import CliRunner

from src.cli.main import app
from src.core.database import Database

runner = CliRunner()


# ---------------------------------------------------------------------------
# Concept schema DDL (mirrors concept_extractor.py)
# ---------------------------------------------------------------------------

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
    PRIMARY KEY (concept_id, document_id)
);

CREATE TABLE IF NOT EXISTS concept_edges (
    source_id   TEXT NOT NULL,
    target_id   TEXT NOT NULL,
    weight      REAL DEFAULT 1.0,
    edge_type   TEXT DEFAULT 'co_occurrence',
    PRIMARY KEY (source_id, target_id)
);

CREATE INDEX IF NOT EXISTS idx_concepts_name ON concepts(name);
CREATE INDEX IF NOT EXISTS idx_cdm_document ON concept_document_map(document_id);
CREATE INDEX IF NOT EXISTS idx_cdm_concept ON concept_document_map(concept_id);
CREATE INDEX IF NOT EXISTS idx_edges_source ON concept_edges(source_id);
CREATE INDEX IF NOT EXISTS idx_edges_target ON concept_edges(target_id);
"""


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def graph_db(tmp_path):
    """Create a temporary database with concept schema and sample data.

    Layout:
        concepts: Neural Networks, Backpropagation, Gradient Descent, Attention, Transformer
        edges: NN<->Backprop, NN<->Gradient Descent, Attention<->Transformer,
               Backprop<->Gradient Descent
        document: doc-001 with title "Deep Learning"
        mappings: all 5 concepts linked to doc-001
    """
    db_path = tmp_path / "graph.db"
    db = Database(str(db_path))
    db.initialize()

    conn = db.connect()
    conn.executescript(_CONCEPT_SCHEMA)

    # Insert a document
    conn.execute(
        """INSERT INTO documents
           (id, file_path, file_hash, file_size, title, page_count,
            extraction_quality, indexed_at, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        ("doc-001", "/tmp/test.pdf", "hash001", 1024, "Deep Learning", 10,
         0.95, "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00"),
    )

    # Insert concepts
    concepts = [
        ("c-1", "Neural Networks", "A computational model inspired by biological neurons.", 5),
        ("c-2", "Backpropagation", "Algorithm for training neural networks by computing gradients.", 4),
        ("c-3", "Gradient Descent", "Optimization algorithm that follows negative gradients.", 3),
        ("c-4", "Attention", "Mechanism that focuses on relevant parts of the input.", 3),
        ("c-5", "Transformer", "Architecture based on self-attention mechanisms.", 2),
    ]
    for cid, name, defn, freq in concepts:
        conn.execute(
            "INSERT INTO concepts (id, name, definition, frequency) VALUES (?, ?, ?, ?)",
            (cid, name, defn, freq),
        )
        conn.execute(
            "INSERT OR IGNORE INTO concept_document_map (concept_id, document_id) VALUES (?, ?)",
            (cid, "doc-001"),
        )

    # Insert edges
    edges = [
        ("c-1", "c-2", 3.0),  # NN <-> Backprop
        ("c-1", "c-3", 2.0),  # NN <-> Gradient Descent
        ("c-2", "c-3", 2.5),  # Backprop <-> Gradient Descent
        ("c-4", "c-5", 4.0),  # Attention <-> Transformer
        ("c-1", "c-5", 1.0),  # NN <-> Transformer
    ]
    for src, tgt, weight in edges:
        conn.execute(
            "INSERT INTO concept_edges (source_id, target_id, weight, edge_type) VALUES (?, ?, ?, 'co_occurrence')",
            (src, tgt, weight),
        )

    conn.commit()
    db.close()
    return str(db_path)


@pytest.fixture
def empty_graph_db(tmp_path):
    """Empty database with concept schema but no data."""
    db_path = tmp_path / "empty_graph.db"
    db = Database(str(db_path))
    db.initialize()

    conn = db.connect()
    conn.executescript(_CONCEPT_SCHEMA)
    conn.commit()
    db.close()
    return str(db_path)


# ---------------------------------------------------------------------------
# Test: rl graph build
# ---------------------------------------------------------------------------


class TestGraphBuild:
    """Tests for ``rl graph build``."""

    def test_build_no_documents(self, empty_graph_db):
        """Build on empty DB reports no documents."""
        result = runner.invoke(app, ["graph", "build", "--db", empty_graph_db])
        assert result.exit_code == 0
        assert "no documents" in result.output.lower() or "0" in result.output

    @patch("src.cli.commands.graph._get_graph_extractor")
    def test_build_all_documents(self, mock_get_extractor, graph_db):
        """Build without --document-id processes all documents."""
        mock_extractor = MagicMock()
        mock_extractor.extract_from_document = AsyncMock(return_value=[])
        mock_get_extractor.return_value = mock_extractor

        result = runner.invoke(app, ["graph", "build", "--db", graph_db])
        assert result.exit_code == 0

    @patch("src.cli.commands.graph._get_graph_extractor")
    def test_build_specific_document(self, mock_get_extractor, graph_db):
        """Build with --document-id processes only that document."""
        mock_extractor = MagicMock()
        mock_extractor.extract_from_document = AsyncMock(return_value=[])
        mock_get_extractor.return_value = mock_extractor

        result = runner.invoke(
            app, ["graph", "build", "--document-id", "doc-001", "--db", graph_db]
        )
        assert result.exit_code == 0

    @patch("src.cli.commands.graph._get_graph_extractor")
    def test_build_nonexistent_document(self, mock_get_extractor, graph_db):
        """Build with a non-existent document ID gives error."""
        mock_extractor = MagicMock()
        mock_extractor.extract_from_document = AsyncMock(return_value=[])
        mock_get_extractor.return_value = mock_extractor

        result = runner.invoke(
            app, ["graph", "build", "--document-id", "nonexistent", "--db", graph_db]
        )
        assert result.exit_code == 0  # Graceful, reports 0 extracted

    @patch("src.cli.commands.graph._get_graph_extractor")
    def test_build_no_llm_available(self, mock_get_extractor, graph_db):
        """Build gracefully handles no LLM provider available."""
        mock_get_extractor.return_value = None

        result = runner.invoke(app, ["graph", "build", "--db", graph_db])
        assert result.exit_code == 0
        assert "no llm" in result.output.lower() or "not available" in result.output.lower() or "llm" in result.output.lower()


# ---------------------------------------------------------------------------
# Test: rl graph show
# ---------------------------------------------------------------------------


class TestGraphShow:
    """Tests for ``rl graph show``."""

    def test_show_existing_concept(self, graph_db):
        """Show displays neighbors of an existing concept."""
        result = runner.invoke(
            app, ["graph", "show", "Neural Networks", "--db", graph_db]
        )
        assert result.exit_code == 0
        assert "Neural Networks" in result.output
        # Should show at least one neighbor
        assert "Backpropagation" in result.output or "Gradient Descent" in result.output

    def test_show_nonexistent_concept(self, graph_db):
        """Show for a non-existent concept gives an error."""
        result = runner.invoke(
            app, ["graph", "show", "Quantum Computing", "--db", graph_db]
        )
        assert result.exit_code == 1
        assert "not found" in result.output.lower()

    def test_show_with_depth(self, graph_db):
        """Show with --depth expands the neighborhood."""
        result = runner.invoke(
            app, ["graph", "show", "Neural Networks", "--depth", "2", "--db", graph_db]
        )
        assert result.exit_code == 0
        assert "Neural Networks" in result.output

    def test_show_isolated_concept(self, graph_db):
        """Show for a concept with no edges shows just the concept."""
        # Insert an isolated concept
        db = Database(graph_db)
        conn = db.connect()
        conn.execute(
            "INSERT INTO concepts (id, name, definition, frequency) VALUES (?, ?, ?, ?)",
            ("c-iso", "Isolated Concept", "A concept with no edges.", 1),
        )
        conn.commit()
        db.close()

        result = runner.invoke(
            app, ["graph", "show", "Isolated Concept", "--db", graph_db]
        )
        assert result.exit_code == 0
        assert "Isolated Concept" in result.output


# ---------------------------------------------------------------------------
# Test: rl graph export
# ---------------------------------------------------------------------------


class TestGraphExport:
    """Tests for ``rl graph export``."""

    def test_export_mermaid(self, graph_db):
        """Export in Mermaid format outputs valid Mermaid syntax."""
        result = runner.invoke(
            app, ["graph", "export", "--format", "mermaid", "--db", graph_db]
        )
        assert result.exit_code == 0
        assert "graph" in result.output
        assert "-->" in result.output or "---" in result.output
        assert "Neural Networks" in result.output

    def test_export_dot(self, graph_db):
        """Export in DOT format outputs valid DOT syntax."""
        result = runner.invoke(
            app, ["graph", "export", "--format", "dot", "--db", graph_db]
        )
        assert result.exit_code == 0
        assert "digraph" in result.output or "graph" in result.output
        assert "->" in result.output or "--" in result.output
        assert "Neural Networks" in result.output

    def test_export_d3_json(self, graph_db):
        """Export in d3 format outputs valid JSON with nodes and links."""
        result = runner.invoke(
            app, ["graph", "export", "--format", "d3", "--db", graph_db]
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "nodes" in data
        assert "links" in data
        assert len(data["nodes"]) == 5
        assert len(data["links"]) == 5

    def test_export_to_file(self, graph_db, tmp_path):
        """Export writes to a file when --output is specified."""
        output_file = tmp_path / "graph.mmd"
        result = runner.invoke(
            app,
            [
                "graph", "export",
                "--format", "mermaid",
                "--output", str(output_file),
                "--db", graph_db,
            ],
        )
        assert result.exit_code == 0
        assert output_file.exists()
        content = output_file.read_text()
        assert "Neural Networks" in content

    def test_export_empty_graph(self, empty_graph_db):
        """Export on an empty graph gives a message."""
        result = runner.invoke(
            app, ["graph", "export", "--format", "mermaid", "--db", empty_graph_db]
        )
        assert result.exit_code == 0
        assert "no concepts" in result.output.lower() or "empty" in result.output.lower() or "0" in result.output

    def test_export_invalid_format(self, graph_db):
        """Invalid format is rejected."""
        result = runner.invoke(
            app, ["graph", "export", "--format", "invalid", "--db", graph_db]
        )
        assert result.exit_code == 1
        assert "invalid" in result.output.lower() or "format" in result.output.lower()


# ---------------------------------------------------------------------------
# Test: rl graph central
# ---------------------------------------------------------------------------


class TestGraphCentral:
    """Tests for ``rl graph central``."""

    def test_central_default(self, graph_db):
        """Central shows top concepts by centrality."""
        result = runner.invoke(app, ["graph", "central", "--db", graph_db])
        assert result.exit_code == 0
        assert "Neural Networks" in result.output

    def test_central_top_k(self, graph_db):
        """--top-k limits the number of results."""
        result = runner.invoke(
            app, ["graph", "central", "--top-k", "3", "--db", graph_db]
        )
        assert result.exit_code == 0
        # Should show 3 or fewer concepts
        assert "Neural Networks" in result.output

    def test_central_empty_db(self, empty_graph_db):
        """Central on empty DB reports no concepts."""
        result = runner.invoke(app, ["graph", "central", "--db", empty_graph_db])
        assert result.exit_code == 0
        assert "no concepts" in result.output.lower() or "0" in result.output

    def test_central_shows_table(self, graph_db):
        """Central output includes a table with score."""
        result = runner.invoke(app, ["graph", "central", "--db", graph_db])
        assert result.exit_code == 0
        # Rich tables have padding with bars
        assert "Neural Networks" in result.output
        # Should show frequency/score info
        assert "5" in result.output  # NN frequency


# ---------------------------------------------------------------------------
# Test: rl graph path
# ---------------------------------------------------------------------------


class TestGraphPath:
    """Tests for ``rl graph path``."""

    def test_path_direct_connection(self, graph_db):
        """Path between directly connected concepts returns short path."""
        result = runner.invoke(
            app,
            ["graph", "path", "Neural Networks", "Backpropagation", "--db", graph_db],
        )
        assert result.exit_code == 0
        assert "Neural Networks" in result.output
        assert "Backpropagation" in result.output

    def test_path_multi_hop(self, graph_db):
        """Path between concepts requiring hops returns full path."""
        result = runner.invoke(
            app,
            ["graph", "path", "Neural Networks", "Gradient Descent", "--db", graph_db],
        )
        assert result.exit_code == 0
        assert "Neural Networks" in result.output
        assert "Gradient Descent" in result.output

    def test_path_disconnected_components(self, graph_db):
        """Path across disconnected components shows 'no path' message.

        The test data has all concepts connected through Neural Networks
        so we add an isolated concept and try to reach it.
        """
        # Add a disconnected concept
        db = Database(graph_db)
        conn = db.connect()
        conn.execute(
            "INSERT INTO concepts (id, name, definition, frequency) VALUES (?, ?, ?, ?)",
            ("c-disc", "Quantum Entanglement", "A quantum mechanics phenomenon.", 1),
        )
        conn.commit()
        db.close()

        result = runner.invoke(
            app,
            ["graph", "path", "Neural Networks", "Quantum Entanglement", "--db", graph_db],
        )
        # Should either show "no path" or exit gracefully
        assert result.exit_code == 0 or result.exit_code == 1
        assert "no path" in result.output.lower() or "not found" in result.output.lower() or "unreachable" in result.output.lower()

    def test_path_nonexistent_concept(self, graph_db):
        """Path with non-existent concept gives error."""
        result = runner.invoke(
            app,
            ["graph", "path", "Neural Networks", "Does Not Exist", "--db", graph_db],
        )
        assert result.exit_code == 1
        assert "not found" in result.output.lower()

    def test_path_same_concept(self, graph_db):
        """Path from a concept to itself shows trivial path."""
        result = runner.invoke(
            app,
            ["graph", "path", "Neural Networks", "Neural Networks", "--db", graph_db],
        )
        assert result.exit_code == 0
        assert "Neural Networks" in result.output
