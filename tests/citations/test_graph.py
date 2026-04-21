"""Tests for src.citations.graph — CitationGraph class.

Covers graph construction, node/edge operations, analysis methods
(PageRank, centrality, degrees, shortest path, recommendations),
and export (JSON, GEXF).
"""

from __future__ import annotations

import json
import os
import tempfile

import networkx as nx
import pytest

from src.citations.graph import CitationGraph


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_graph() -> CitationGraph:
    """Return a CitationGraph with a small academic citation network.

    Topology::

        doc2 → doc1   (BERT cites Attention)
        doc3 → doc1   (GPT-2 cites Attention)
        doc3 → doc2   (GPT-2 cites BERT)
        doc4 → doc1   (T5 cites Attention)
        doc4 → doc2   (T5 cites BERT)
        doc4 → doc3   (T5 cites GPT-2)
    """
    g = CitationGraph()
    g.add_document("doc1", "Attention Is All You Need", ["Vaswani et al."], 2017)
    g.add_document("doc2", "BERT", ["Devlin et al."], 2019)
    g.add_document("doc3", "GPT-2", ["Radford et al."], 2019)
    g.add_document("doc4", "T5", ["Raffel et al."], 2020)

    g.add_citation("doc2", "doc1")
    g.add_citation("doc3", "doc1")
    g.add_citation("doc3", "doc2")
    g.add_citation("doc4", "doc1")
    g.add_citation("doc4", "doc2")
    g.add_citation("doc4", "doc3")
    return g


@pytest.fixture
def empty_graph() -> CitationGraph:
    """Return an empty CitationGraph."""
    return CitationGraph()


# ---------------------------------------------------------------------------
# Construction tests
# ---------------------------------------------------------------------------

class TestConstruction:
    """Tests for CitationGraph construction."""

    def test_empty_graph(self, empty_graph: CitationGraph) -> None:
        assert empty_graph.node_count == 0
        assert empty_graph.edge_count == 0

    def test_add_document(self) -> None:
        g = CitationGraph()
        g.add_document("doc1", "Title", ["Author A"], 2024)
        assert g.node_count == 1
        data = g.graph.nodes["doc1"]
        assert data["title"] == "Title"
        assert data["authors"] == ["Author A"]
        assert data["year"] == 2024

    def test_add_document_default_metadata(self) -> None:
        g = CitationGraph()
        g.add_document("doc1")
        assert g.node_count == 1
        data = g.graph.nodes["doc1"]
        assert data["title"] == ""
        assert data["authors"] == []
        assert data["year"] is None

    def test_add_document_updates_existing(self) -> None:
        g = CitationGraph()
        g.add_document("doc1", "Old Title", ["Old Author"], 2020)
        g.add_document("doc1", "New Title", ["New Author"], 2024)
        data = g.graph.nodes["doc1"]
        assert data["title"] == "New Title"
        assert data["year"] == 2024

    def test_add_citation(self) -> None:
        g = CitationGraph()
        g.add_document("a")
        g.add_document("b")
        g.add_citation("a", "b")
        assert g.edge_count == 1
        assert g.graph.has_edge("a", "b")

    def test_add_citation_auto_creates_nodes(self) -> None:
        g = CitationGraph()
        g.add_citation("a", "b")
        assert g.node_count == 2
        assert g.edge_count == 1
        # Nodes should have empty metadata
        assert g.graph.nodes["a"]["title"] == ""

    def test_add_citation_cumulative_weight(self) -> None:
        g = CitationGraph()
        g.add_citation("a", "b", weight=2.0)
        g.add_citation("a", "b", weight=3.0)
        assert g.graph["a"]["b"]["weight"] == 5.0

    def test_build_graph(self) -> None:
        g = CitationGraph()
        docs = [
            {"doc_id": "d1", "title": "Paper 1", "authors": ["A"], "year": 2023},
            {"doc_id": "d2", "title": "Paper 2", "authors": ["B"], "year": 2024},
        ]
        citations = [
            {"from_doc_id": "d2", "to_doc_id": "d1", "weight": 1.5},
        ]
        g.build_graph(docs, citations)
        assert g.node_count == 2
        assert g.edge_count == 1
        assert g.graph.nodes["d1"]["title"] == "Paper 1"
        assert g.graph["d2"]["d1"]["weight"] == 1.5

    def test_build_graph_clears_previous(self, sample_graph: CitationGraph) -> None:
        sample_graph.build_graph(
            [{"doc_id": "x", "title": "Only This"}],
            [],
        )
        assert sample_graph.node_count == 1
        assert sample_graph.edge_count == 0


# ---------------------------------------------------------------------------
# Analysis tests
# ---------------------------------------------------------------------------

class TestAnalysis:
    """Tests for network analysis methods."""

    def test_pagerank_sample(self, sample_graph: CitationGraph) -> None:
        pr = sample_graph.get_pagerank()
        # doc1 should have highest PageRank (most cited)
        assert pr["doc1"] > pr["doc4"]
        assert all(isinstance(v, float) for v in pr.values())

    def test_pagerank_empty(self, empty_graph: CitationGraph) -> None:
        assert empty_graph.get_pagerank() == {}

    def test_betweenness_centrality(self, sample_graph: CitationGraph) -> None:
        bc = sample_graph.get_betweenness_centrality()
        assert all(isinstance(v, float) for v in bc.values())
        # doc1 has high betweenness since it's cited by everyone
        assert bc["doc1"] >= bc["doc4"]

    def test_betweenness_centrality_empty(self, empty_graph: CitationGraph) -> None:
        assert empty_graph.get_betweenness_centrality() == {}

    def test_in_degree(self, sample_graph: CitationGraph) -> None:
        indeg = sample_graph.get_in_degree()
        assert indeg["doc1"] == 3  # cited by doc2, doc3, doc4
        assert indeg["doc2"] == 2  # cited by doc3, doc4
        assert indeg["doc3"] == 1  # cited by doc4
        assert indeg["doc4"] == 0

    def test_out_degree(self, sample_graph: CitationGraph) -> None:
        outdeg = sample_graph.get_out_degree()
        assert outdeg["doc4"] == 3  # cites doc1, doc2, doc3
        assert outdeg["doc3"] == 2  # cites doc1, doc2
        assert outdeg["doc2"] == 1  # cites doc1
        assert outdeg["doc1"] == 0

    def test_shortest_path(self, sample_graph: CitationGraph) -> None:
        path = sample_graph.get_shortest_path("doc4", "doc1")
        assert path is not None
        assert path[0] == "doc4"
        assert path[-1] == "doc1"

    def test_shortest_path_direct(self, sample_graph: CitationGraph) -> None:
        path = sample_graph.get_shortest_path("doc3", "doc1")
        assert path == ["doc3", "doc1"]

    def test_shortest_path_no_path(self) -> None:
        g = CitationGraph()
        g.add_document("a")
        g.add_document("b")
        # No edge, and direction a->b wouldn't help b->a anyway
        assert g.get_shortest_path("a", "b") is None
        assert g.get_shortest_path("b", "a") is None

    def test_shortest_path_missing_node(self, sample_graph: CitationGraph) -> None:
        assert sample_graph.get_shortest_path("nonexistent", "doc1") is None
        assert sample_graph.get_shortest_path("doc1", "nonexistent") is None


# ---------------------------------------------------------------------------
# Recommendation tests
# ---------------------------------------------------------------------------

class TestRecommendations:
    """Tests for co-citation-based recommendations."""

    def test_recommendations_basic(self, sample_graph: CitationGraph) -> None:
        recs = sample_graph.get_recommendations("doc1", top_k=3)
        # doc1 has no predecessors (no one that cites doc1 is cited BY doc1)
        # Wait, predecessors of doc1 are those that cite doc1: doc2, doc3, doc4
        # So co-citation: papers that share citing papers with doc1
        # But we need predecessors of OTHER papers
        # doc2 and doc3 are both cited by doc4, so they share a co-citation
        # But we're looking at doc1's predecessors: {doc2, doc3, doc4}
        # For doc2: predecessors = {doc3, doc4}; shared with doc1 = {doc3, doc4}
        # So doc2 should be recommended
        assert len(recs) > 0
        # Verify structure
        for rec in recs:
            assert "doc_id" in rec
            assert "title" in rec
            assert "score" in rec

    def test_recommendations_top_k(self, sample_graph: CitationGraph) -> None:
        recs = sample_graph.get_recommendations("doc1", top_k=2)
        assert len(recs) <= 2

    def test_recommendations_missing_doc(self, sample_graph: CitationGraph) -> None:
        recs = sample_graph.get_recommendations("nonexistent")
        assert recs == []

    def test_recommendations_no_citations(self) -> None:
        g = CitationGraph()
        g.add_document("lonely", "Lonely Paper", ["Nobody"], 2024)
        recs = g.get_recommendations("lonely")
        assert recs == []


# ---------------------------------------------------------------------------
# Export tests
# ---------------------------------------------------------------------------

class TestExport:
    """Tests for export methods."""

    def test_export_to_json(self, sample_graph: CitationGraph) -> None:
        result = sample_graph.export_to_json()
        data = json.loads(result)

        assert "nodes" in data
        assert "edges" in data
        assert len(data["nodes"]) == 4
        assert len(data["edges"]) == 6

        # Verify node structure
        node_ids = {n["id"] for n in data["nodes"]}
        assert node_ids == {"doc1", "doc2", "doc3", "doc4"}

        # Check a specific node
        doc1 = next(n for n in data["nodes"] if n["id"] == "doc1")
        assert doc1["title"] == "Attention Is All You Need"
        assert doc1["authors"] == ["Vaswani et al."]
        assert doc1["year"] == 2017

        # Check an edge
        edge = next(e for e in data["edges"] if e["source"] == "doc2")
        assert edge["target"] == "doc1"
        assert edge["weight"] == 1.0

    def test_export_to_json_empty(self, empty_graph: CitationGraph) -> None:
        result = empty_graph.export_to_json()
        data = json.loads(result)
        assert data["nodes"] == []
        assert data["edges"] == []

    def test_export_to_gexf(self, sample_graph: CitationGraph) -> None:
        with tempfile.NamedTemporaryFile(suffix=".gexf", delete=False) as f:
            path = f.name

        try:
            sample_graph.export_to_gexf(path)
            assert os.path.exists(path)
            assert os.path.getsize(path) > 0

            # Verify it's valid GEXF by reading it back
            loaded = nx.read_gexf(path)
            assert loaded.number_of_nodes() == 4
            assert loaded.number_of_edges() == 6
        finally:
            os.unlink(path)

    def test_export_to_gexf_authors_as_string(self) -> None:
        """Authors list must be converted to string for GEXF."""
        g = CitationGraph()
        g.add_document("a", "Title", ["Author One", "Author Two"], 2024)
        with tempfile.NamedTemporaryFile(suffix=".gexf", delete=False) as f:
            path = f.name
        try:
            g.export_to_gexf(path)
            loaded = nx.read_gexf(path)
            # Authors should be stored as comma-separated string
            assert "Author One" in loaded.nodes["a"].get("authors", "")
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Properties tests
# ---------------------------------------------------------------------------

class TestProperties:
    """Tests for graph properties."""

    def test_node_count(self, sample_graph: CitationGraph) -> None:
        assert sample_graph.node_count == 4

    def test_edge_count(self, sample_graph: CitationGraph) -> None:
        assert sample_graph.edge_count == 6

    def test_graph_property_returns_digraph(self, sample_graph: CitationGraph) -> None:
        assert isinstance(sample_graph.graph, nx.DiGraph)

    def test_custom_graph_initialization(self) -> None:
        dg = nx.DiGraph()
        dg.add_node("x")
        g = CitationGraph(graph=dg)
        assert g.node_count == 1
        assert g.graph is dg
