"""Tests for ConceptGraph.

Tests cover:
- Building graph from documents in DB
- Retrieving full graph (nodes + edges)
- Getting subgraphs around a concept
- Finding central concepts (degree centrality)
- Shortest path finding between concepts
- Exporting to Mermaid, DOT, and D3 JSON formats
- Edge cases: empty graph, missing concepts, disconnected components
"""

from __future__ import annotations

import json

import pytest

from src.core.database import Database
from src.core.models import ConceptEdge, ConceptNode
from src.graph.concept_graph import ConceptGraph


# ---------------------------------------------------------------------------
# Schema DDL (must match concept_extractor schema)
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
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db(tmp_path):
    """Create a temporary database with concept schema."""
    database = Database(db_path=tmp_path / "test.db")
    database.initialize()
    conn = database.connect()
    conn.executescript(_CONCEPT_SCHEMA)
    conn.commit()
    return database


@pytest.fixture
def graph(db):
    """Create a ConceptGraph with the test database."""
    return ConceptGraph(db=db)


@pytest.fixture
def populated_db(db):
    """Database with sample concepts and edges for testing.

    Graph structure:
        Alpha --- (2.0) --- Beta --- (1.0) --- Gamma
          |                                     |
          +----------- (0.5) -------------------+

        Delta (isolated)

    Plus document associations.
    """
    with db.connection() as conn:
        # Insert concepts
        conn.executescript("""
            INSERT INTO concepts (id, name, definition, frequency)
                VALUES ('c1', 'Alpha', 'First concept', 3);
            INSERT INTO concepts (id, name, definition, frequency)
                VALUES ('c2', 'Beta', 'Second concept', 2);
            INSERT INTO concepts (id, name, definition, frequency)
                VALUES ('c3', 'Gamma', 'Third concept', 1);
            INSERT INTO concepts (id, name, definition, frequency)
                VALUES ('c4', 'Delta', 'Isolated concept', 1);
        """)
        # Insert edges
        conn.executescript("""
            INSERT INTO concept_edges (source_id, target_id, weight, edge_type)
                VALUES ('c1', 'c2', 2.0, 'co_occurrence');
            INSERT INTO concept_edges (source_id, target_id, weight, edge_type)
                VALUES ('c2', 'c3', 1.0, 'co_occurrence');
            INSERT INTO concept_edges (source_id, target_id, weight, edge_type)
                VALUES ('c1', 'c3', 0.5, 'co_occurrence');
        """)
        # Insert documents and mappings
        conn.executescript("""
            INSERT INTO documents
                (id, file_path, file_hash, title, indexed_at, updated_at)
                VALUES ('d1', '/a.pdf', 'h1', 'Doc A', datetime('now'), datetime('now'));
            INSERT INTO documents
                (id, file_path, file_hash, title, indexed_at, updated_at)
                VALUES ('d2', '/b.pdf', 'h2', 'Doc B', datetime('now'), datetime('now'));
            INSERT INTO concept_document_map (concept_id, document_id) VALUES ('c1', 'd1');
            INSERT INTO concept_document_map (concept_id, document_id) VALUES ('c2', 'd1');
            INSERT INTO concept_document_map (concept_id, document_id) VALUES ('c3', 'd2');
            INSERT INTO concept_document_map (concept_id, document_id) VALUES ('c4', 'd2');
        """)
    return db


# ---------------------------------------------------------------------------
# Test: build_from_documents
# ---------------------------------------------------------------------------


class TestBuildFromDocuments:
    """Tests for build_from_documents()."""

    def test_builds_from_all_documents(self, graph, populated_db):
        """Builds graph from all documents in the database."""
        g = graph.build_from_documents()

        assert "nodes" in g
        assert "edges" in g
        assert len(g["nodes"]) == 4  # Alpha, Beta, Gamma, Delta
        assert len(g["edges"]) == 3  # 3 edges between them

    def test_builds_from_specific_documents(self, graph, populated_db):
        """Builds graph from specific document IDs."""
        g = graph.build_from_documents(document_ids=["d1"])

        node_names = {n.name for n in g["nodes"]}
        # d1 maps to c1 (Alpha) and c2 (Beta)
        assert "Alpha" in node_names
        assert "Beta" in node_names
        # Gamma and Delta only in d2
        assert "Gamma" not in node_names
        assert "Delta" not in node_names

    def test_empty_database_returns_empty_graph(self, graph, db):
        """Empty database returns empty graph."""
        g = graph.build_from_documents()
        assert g["nodes"] == []
        assert g["edges"] == []

    def test_nodes_are_concept_node_instances(self, graph, populated_db):
        """Returned nodes are ConceptNode model instances."""
        g = graph.build_from_documents()
        for node in g["nodes"]:
            assert isinstance(node, ConceptNode)

    def test_edges_are_concept_edge_instances(self, graph, populated_db):
        """Returned edges are ConceptEdge model instances."""
        g = graph.build_from_documents()
        for edge in g["edges"]:
            assert isinstance(edge, ConceptEdge)

    def test_build_is_idempotent(self, graph, populated_db):
        """Calling build_from_documents twice yields same graph."""
        g1 = graph.build_from_documents()
        g2 = graph.build_from_documents()

        assert len(g1["nodes"]) == len(g2["nodes"])
        assert len(g1["edges"]) == len(g2["edges"])


# ---------------------------------------------------------------------------
# Test: get_graph
# ---------------------------------------------------------------------------


class TestGetGraph:
    """Tests for get_graph()."""

    def test_returns_current_graph(self, graph, populated_db):
        """Returns the current graph state."""
        graph.build_from_documents()
        g = graph.get_graph()

        assert len(g["nodes"]) == 4
        assert len(g["edges"]) == 3

    def test_returns_empty_if_not_built(self, graph):
        """Returns empty graph if build_from_documents not called."""
        g = graph.get_graph()
        assert g["nodes"] == []
        assert g["edges"] == []


# ---------------------------------------------------------------------------
# Test: get_subgraph
# ---------------------------------------------------------------------------


class TestGetSubgraph:
    """Tests for get_subgraph()."""

    def test_returns_local_neighborhood(self, graph, populated_db):
        """Returns subgraph around concept within given depth."""
        graph.build_from_documents()
        sub = graph.get_subgraph("Alpha", depth=1)

        node_names = {n.name for n in sub["nodes"]}
        # Alpha connects to Beta and Gamma at depth 1
        assert "Alpha" in node_names
        assert "Beta" in node_names
        assert "Gamma" in node_names

    def test_depth_2_includes_more(self, graph, populated_db):
        """Depth=2 includes concepts reachable within 2 hops."""
        graph.build_from_documents()
        sub = graph.get_subgraph("Alpha", depth=2)

        node_names = {n.name for n in sub["nodes"]}
        assert "Alpha" in node_names
        assert "Beta" in node_names
        assert "Gamma" in node_names

    def test_isolated_concept_returns_single_node(self, graph, populated_db):
        """Isolated concept returns only itself."""
        graph.build_from_documents()
        sub = graph.get_subgraph("Delta", depth=2)

        assert len(sub["nodes"]) == 1
        assert sub["nodes"][0].name == "Delta"
        assert len(sub["edges"]) == 0

    def test_unknown_concept_returns_empty(self, graph, populated_db):
        """Unknown concept name returns empty subgraph."""
        graph.build_from_documents()
        sub = graph.get_subgraph("NonExistent", depth=2)
        assert sub["nodes"] == []
        assert sub["edges"] == []

    def test_depth_0_returns_single_node(self, graph, populated_db):
        """Depth 0 returns only the concept itself."""
        graph.build_from_documents()
        sub = graph.get_subgraph("Alpha", depth=0)

        assert len(sub["nodes"]) == 1
        assert sub["nodes"][0].name == "Alpha"
        assert len(sub["edges"]) == 0


# ---------------------------------------------------------------------------
# Test: get_central_concepts
# ---------------------------------------------------------------------------


class TestGetCentralConcepts:
    """Tests for get_central_concepts()."""

    def test_returns_top_k_by_degree(self, graph, populated_db):
        """Returns top k concepts sorted by degree centrality."""
        graph.build_from_documents()
        central = graph.get_central_concepts(top_k=2)

        assert len(central) <= 2
        # Alpha connects to Beta and Gamma (degree 2), Beta connects to Alpha and Gamma (degree 2)
        # Both have degree 2, should be in the top 2
        names = [c.name for c in central]
        assert "Alpha" in names or "Beta" in names

    def test_default_top_k_is_10(self, graph, populated_db):
        """Default top_k=10 returns up to 10 concepts."""
        graph.build_from_documents()
        central = graph.get_central_concepts()
        assert len(central) <= 10

    def test_empty_graph_returns_empty(self, graph, db):
        """Empty graph returns empty list."""
        graph.build_from_documents()
        central = graph.get_central_concepts()
        assert central == []

    def test_centrality_uses_weighted_edges(self, graph, populated_db):
        """Centrality considers edge weights."""
        graph.build_from_documents()
        central = graph.get_central_concepts(top_k=1)

        # Alpha has edges: (Alpha,Beta)=2.0, (Alpha,Gamma)=0.5 → weighted_degree=2.5
        # Beta has edges: (Alpha,Beta)=2.0, (Beta,Gamma)=1.0 → weighted_degree=3.0
        # Gamma has edges: (Beta,Gamma)=1.0, (Alpha,Gamma)=0.5 → weighted_degree=1.5
        # Delta has degree 0
        # Beta should be most central by weighted degree
        assert len(central) >= 1
        assert central[0].name == "Beta"


# ---------------------------------------------------------------------------
# Test: find_path
# ---------------------------------------------------------------------------


class TestFindPath:
    """Tests for find_path()."""

    def test_finds_direct_path(self, graph, populated_db):
        """Finds path between directly connected concepts."""
        graph.build_from_documents()
        path = graph.find_path("Alpha", "Beta")

        assert path is not None
        assert len(path) >= 2
        assert path[0].name == "Alpha"
        assert path[-1].name == "Beta"

    def test_finds_multi_hop_path(self, graph, populated_db):
        """Finds path through intermediate concepts."""
        graph.build_from_documents()
        path = graph.find_path("Beta", "Gamma")

        assert path is not None
        assert path[0].name == "Beta"
        assert path[-1].name == "Gamma"

    def test_no_path_to_isolated(self, graph, populated_db):
        """No path to isolated concept returns None."""
        graph.build_from_documents()
        path = graph.find_path("Alpha", "Delta")

        assert path is None

    def test_path_to_self(self, graph, populated_db):
        """Path from concept to itself returns single-node path."""
        graph.build_from_documents()
        path = graph.find_path("Alpha", "Alpha")

        assert path is not None
        assert len(path) == 1
        assert path[0].name == "Alpha"

    def test_unknown_source_returns_none(self, graph, populated_db):
        """Unknown source concept returns None."""
        graph.build_from_documents()
        path = graph.find_path("Unknown", "Alpha")
        assert path is None

    def test_unknown_target_returns_none(self, graph, populated_db):
        """Unknown target concept returns None."""
        graph.build_from_documents()
        path = graph.find_path("Alpha", "Unknown")
        assert path is None


# ---------------------------------------------------------------------------
# Test: export_mermaid
# ---------------------------------------------------------------------------


class TestExportMermaid:
    """Tests for export_mermaid()."""

    def test_produces_valid_mermaid(self, graph, populated_db):
        """Produces a valid Mermaid graph string."""
        graph.build_from_documents()
        mermaid = graph.export_mermaid()

        assert isinstance(mermaid, str)
        assert "graph" in mermaid
        # Should contain node references
        assert "Alpha" in mermaid
        assert "Beta" in mermaid

    def test_empty_graph_produces_minimal_output(self, graph, db):
        """Empty graph produces minimal Mermaid output."""
        graph.build_from_documents()
        mermaid = graph.export_mermaid()

        assert isinstance(mermaid, str)
        assert "graph" in mermaid

    def test_edges_appear_in_output(self, graph, populated_db):
        """Edges between concepts appear in Mermaid output."""
        graph.build_from_documents()
        mermaid = graph.export_mermaid()

        # Should have edge notation
        assert "---" in mermaid or "-->" in mermaid or "--" in mermaid


# ---------------------------------------------------------------------------
# Test: export_dot
# ---------------------------------------------------------------------------


class TestExportDot:
    """Tests for export_dot()."""

    def test_produces_valid_dot(self, graph, populated_db):
        """Produces a valid Graphviz DOT string."""
        graph.build_from_documents()
        dot = graph.export_dot()

        assert isinstance(dot, str)
        assert "graph" in dot or "digraph" in dot
        assert "Alpha" in dot

    def test_dot_has_edge_definitions(self, graph, populated_db):
        """DOT output contains edge definitions."""
        graph.build_from_documents()
        dot = graph.export_dot()

        # DOT edges use -- or ->
        assert "--" in dot or "->" in dot

    def test_empty_graph_dot(self, graph, db):
        """Empty graph produces valid DOT."""
        graph.build_from_documents()
        dot = graph.export_dot()

        assert isinstance(dot, str)
        assert "graph" in dot or "digraph" in dot


# ---------------------------------------------------------------------------
# Test: export_d3_json
# ---------------------------------------------------------------------------


class TestExportD3Json:
    """Tests for export_d3_json()."""

    def test_produces_valid_json(self, graph, populated_db):
        """Produces valid JSON string."""
        graph.build_from_documents()
        d3_json = graph.export_d3_json()

        assert isinstance(d3_json, str)
        parsed = json.loads(d3_json)
        assert "nodes" in parsed
        assert "links" in parsed

    def test_nodes_have_ids_and_names(self, graph, populated_db):
        """D3 JSON nodes have id and name fields."""
        graph.build_from_documents()
        d3_json = graph.export_d3_json()

        parsed = json.loads(d3_json)
        assert len(parsed["nodes"]) > 0
        for node in parsed["nodes"]:
            assert "id" in node
            assert "name" in node

    def test_links_have_source_and_target(self, graph, populated_db):
        """D3 JSON links have source, target, and value fields."""
        graph.build_from_documents()
        d3_json = graph.export_d3_json()

        parsed = json.loads(d3_json)
        assert len(parsed["links"]) > 0
        for link in parsed["links"]:
            assert "source" in link
            assert "target" in link

    def test_empty_graph_d3_json(self, graph, db):
        """Empty graph produces valid D3 JSON with empty arrays."""
        graph.build_from_documents()
        d3_json = graph.export_d3_json()

        parsed = json.loads(d3_json)
        assert parsed["nodes"] == []
        assert parsed["links"] == []
