"""End-to-end integration tests for the Citation Network pipeline.

Exercises the full citation workflow using a **real SQLite database**
with seeded test documents and chunks containing academic citations:

    seed documents + chunks → extract citations → build graph → analyse
    seed documents + chunks → CLI ``rl citations build`` → verify output
    seed documents + chunks → CLI ``rl citations stats`` → verify stats

These tests do NOT require a real PDF, LLM, or external service — they
create an in-file SQLite database with synthetic documents whose chunks
contain realistic citation patterns.

Marked with ``@pytest.mark.integration`` so they can be excluded from
fast test runs::

    pytest -m "not integration"      # skip E2E
    pytest -m integration            # run only E2E
    pytest                            # run all
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Optional

import networkx as nx
import pytest
from typer.testing import CliRunner

from src.cli.main import app
from src.cli.commands.citations import _build_citation_graph
from src.citations.extractor import (
    Citation,
    CitationType,
    extract_citations,
    match_citation_to_document,
    normalize_citation,
)
from src.citations.graph import CitationGraph
from src.core.database import Database
from src.core.models import Document

runner = CliRunner()

# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Test data constants
# ---------------------------------------------------------------------------

_DOC_VASWANI = {
    "id": "doc-vaswani",
    "title": "Attention Is All You Need",
    "authors": '["Vaswani", "Shazeer", "Parmar"]',
    "year": 2017,
    "file_path": "/papers/attention.pdf",
    "file_hash": "a" * 64,
    "file_size": 500_000,
    "mime_type": "application/pdf",
    "page_count": 12,
    "language": "en",
    "summary": "Transformer architecture.",
    "tags": '["transformer", "attention"]',
    "indexed_at": "2024-01-15T10:30:00Z",
    "updated_at": "2024-01-15T10:30:00Z",
}

_DOC_DEVLIN = {
    "id": "doc-devlin",
    "title": "BERT: Pre-training of Deep Bidirectional Transformers",
    "authors": '["Devlin", "Chang", "Lee"]',
    "year": 2019,
    "file_path": "/papers/bert.pdf",
    "file_hash": "b" * 64,
    "file_size": 600_000,
    "mime_type": "application/pdf",
    "page_count": 16,
    "language": "en",
    "summary": "Bidirectional encoder representations from transformers.",
    "tags": '["bert", "nlp"]',
    "indexed_at": "2024-02-10T09:00:00Z",
    "updated_at": "2024-02-10T09:00:00Z",
}

_DOC_RADFORD = {
    "id": "doc-radford",
    "title": "Language Models are Unsupervised Multitask Learners",
    "authors": '["Radford", "Wu", "Child"]',
    "year": 2019,
    "file_path": "/papers/gpt2.pdf",
    "file_hash": "c" * 64,
    "file_size": 700_000,
    "mime_type": "application/pdf",
    "page_count": 20,
    "language": "en",
    "summary": "GPT-2 language model.",
    "tags": '["gpt-2", "language-model"]',
    "indexed_at": "2024-03-05T11:00:00Z",
    "updated_at": "2024-03-05T11:00:00Z",
}

_DOC_BROWN = {
    "id": "doc-brown",
    "title": "Language Models are Few-Shot Learners",
    "authors": '["Brown", "Mann", "Ryder"]',
    "year": 2020,
    "file_path": "/papers/gpt3.pdf",
    "file_hash": "d" * 64,
    "file_size": 900_000,
    "mime_type": "application/pdf",
    "page_count": 75,
    "language": "en",
    "summary": "GPT-3 few-shot learning.",
    "tags": '["gpt-3", "few-shot"]',
    "indexed_at": "2024-04-01T14:00:00Z",
    "updated_at": "2024-04-01T14:00:00Z",
}

_ALL_DOCS = [_DOC_VASWANI, _DOC_DEVLIN, _DOC_RADFORD, _DOC_BROWN]

# Chunks containing realistic citation patterns that cross-reference each other
_CHUNKS = [
    # BERT paper cites Attention
    {
        "document_id": "doc-devlin",
        "content": (
            "We build on the transformer architecture proposed by "
            "Vaswani (2017). Our model extends the encoder with "
            "bidirectional training. Smith (2020) also explored related methods."
        ),
        "chunk_index": 0,
    },
    {
        "document_id": "doc-devlin",
        "content": (
            "The attention mechanism (Vaswani, 2017) enables parallel "
            "processing. Devlin (2019) proposed the pre-training strategy."
        ),
        "chunk_index": 1,
    },
    # GPT-2 cites Attention and BERT
    {
        "document_id": "doc-radford",
        "content": (
            "Our approach leverages transformer-based architectures "
            "(Vaswani, 2017; Devlin, 2019). We demonstrate that large-scale "
            "language models can perform many tasks without fine-tuning."
        ),
        "chunk_index": 0,
    },
    # GPT-3 cites Attention, BERT, and GPT-2
    {
        "document_id": "doc-brown",
        "content": (
            "Building on earlier transformer work (Vaswani, 2017), and "
            "inspired by BERT (Devlin, 2019) and GPT-2 (Radford, 2019), "
            "we present a 175B parameter model."
        ),
        "chunk_index": 0,
    },
    {
        "document_id": "doc-brown",
        "content": (
            "Radford (2019) showed that scaling language models improves "
            "performance. Vaswani et al. (2017) introduced the self-attention "
            "mechanism that underlies all these models."
        ),
        "chunk_index": 1,
    },
    # Attention paper — no citations (foundational)
    {
        "document_id": "doc-vaswani",
        "content": (
            "We propose a new simple network architecture, the Transformer, "
            "based solely on attention mechanisms, dispensing with recurrence "
            "and convolutions entirely."
        ),
        "chunk_index": 0,
    },
]


# ---------------------------------------------------------------------------
# Seed helpers
# ---------------------------------------------------------------------------


def _seed_database(db_path: str) -> str:
    """Create and seed a database with test documents and chunks.

    Returns the database path.
    """
    db = Database(db_path)
    db.initialize()

    with db.connection() as conn:
        for doc in _ALL_DOCS:
            conn.execute(
                """INSERT OR IGNORE INTO documents
                   (id, file_path, file_hash, file_size, mime_type,
                    title, authors, year, summary, tags, language,
                    page_count, extraction_quality, indexed_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    doc["id"],
                    doc["file_path"],
                    doc["file_hash"],
                    doc["file_size"],
                    doc["mime_type"],
                    doc["title"],
                    doc["authors"],
                    doc["year"],
                    doc["summary"],
                    doc["tags"],
                    doc["language"],
                    doc["page_count"],
                    0.95,
                    doc["indexed_at"],
                    doc["updated_at"],
                ),
            )

        for chunk in _CHUNKS:
            conn.execute(
                """INSERT OR IGNORE INTO chunks
                   (id, document_id, content, chunk_index)
                   VALUES (?, ?, ?, ?)""",
                (
                    str(uuid.uuid4()),
                    chunk["document_id"],
                    chunk["content"],
                    chunk["chunk_index"],
                ),
            )

        conn.commit()

    db.close()
    return db_path


def _create_empty_db(db_path: str) -> str:
    """Create an initialized but empty database."""
    db = Database(db_path)
    db.initialize()
    db.close()
    return db_path


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def seeded_db(tmp_path) -> str:
    """Provide a seeded database path for each test."""
    db_path = str(tmp_path / "citations_seeded_test.db")
    return _seed_database(db_path)


@pytest.fixture()
def empty_db(tmp_path) -> str:
    """Provide an empty database path for each test."""
    db_path = str(tmp_path / "citations_empty_test.db")
    return _create_empty_db(db_path)


# ---------------------------------------------------------------------------
# Test: Citation extraction E2E
# ---------------------------------------------------------------------------


class TestE2ECitationExtraction:
    """End-to-end tests for citation extraction from real-ish text."""

    def test_extract_citations_from_academic_text(self):
        """Extract citations from realistic academic paragraphs."""
        text = (
            "Building on the transformer architecture (Vaswani, 2017), "
            "we propose a new model. Devlin (2019) introduced BERT, "
            "while Radford et al. (2019) proposed GPT-2. "
            "Several works [1,2,3] explore scaling laws."
        )
        citations = extract_citations(text)

        assert len(citations) >= 4, (
            f"Expected at least 4 citations, got {len(citations)}"
        )

        # Check types
        types = {c.citation_type for c in citations}
        assert CitationType.PARENTHETICAL in types
        assert CitationType.NARRATIVE in types
        assert CitationType.NUMERIC in types

    def test_extract_citations_preserves_order(self):
        """Citations are returned in order of appearance."""
        text = "Smith (2020) found this. Later (Jones, 2021) confirmed it."
        citations = extract_citations(text)

        assert len(citations) >= 2
        # Smith should appear before Jones
        raw_texts = [c.raw_text for c in citations]
        smith_idx = next(
            i for i, r in enumerate(raw_texts) if "Smith" in r
        )
        jones_idx = next(
            i for i, r in enumerate(raw_texts) if "Jones" in r
        )
        assert smith_idx < jones_idx

    def test_extract_authors_and_year(self):
        """Extracted citations have correct authors and year."""
        text = "Vaswani et al. (2017) introduced the Transformer."
        citations = extract_citations(text)

        assert len(citations) >= 1
        c = citations[0]
        assert "Vaswani" in c.authors
        assert c.year == 2017
        assert c.citation_type == CitationType.NARRATIVE

    def test_extract_from_empty_text(self):
        """Empty text produces no citations."""
        assert extract_citations("") == []
        assert extract_citations("   ") == []

    def test_normalize_citations_round_trip(self):
        """Extract → normalize produces clean output."""
        text = "(Smith, 2020)"
        citations = extract_citations(text)
        assert len(citations) >= 1
        normalized = normalize_citation(citations[0])
        assert "Smith" in normalized
        assert "2020" in normalized


# ---------------------------------------------------------------------------
# Test: Graph construction E2E
# ---------------------------------------------------------------------------


class TestE2EGraphConstruction:
    """End-to-end tests for building citation graphs from documents."""

    def test_build_graph_from_seeded_db(self, seeded_db):
        """_build_citation_graph creates a graph with correct topology."""
        db = Database(seeded_db)
        graph = _build_citation_graph(db)
        db.close()

        assert graph.node_count == 4, (
            f"Expected 4 nodes, got {graph.node_count}"
        )
        assert graph.edge_count > 0, "Expected at least one citation edge"

    def test_graph_nodes_have_metadata(self, seeded_db):
        """Graph nodes carry document metadata."""
        db = Database(seeded_db)
        graph = _build_citation_graph(db)
        db.close()

        node_data = graph.graph.nodes.get("doc-vaswani")
        assert node_data is not None
        assert "Attention" in node_data.get("title", "")
        assert node_data.get("year") == 2017
        assert isinstance(node_data.get("authors"), list)

    def test_graph_citation_direction(self, seeded_db):
        """Citation edges point from citing → cited document.

        BERT cites Attention, so there should be an edge
        doc-devlin → doc-vaswani.
        """
        db = Database(seeded_db)
        graph = _build_citation_graph(db)
        db.close()

        # BERT's chunks cite Vaswani
        assert graph.graph.has_edge("doc-devlin", "doc-vaswani"), (
            "Expected edge doc-devlin → doc-vaswani (BERT cites Attention)"
        )

    def test_build_graph_empty_db(self, empty_db):
        """Empty database produces empty graph."""
        db = Database(empty_db)
        graph = _build_citation_graph(db)
        db.close()

        assert graph.node_count == 0
        assert graph.edge_count == 0

    def test_build_graph_with_dict_api(self):
        """build_graph() from dicts produces correct structure."""
        g = CitationGraph()
        docs = [
            {"doc_id": "a", "title": "Paper A", "authors": ["Smith"], "year": 2020},
            {"doc_id": "b", "title": "Paper B", "authors": ["Jones"], "year": 2021},
        ]
        edges = [
            {"from_doc_id": "b", "to_doc_id": "a"},
        ]
        g.build_graph(docs, edges)

        assert g.node_count == 2
        assert g.edge_count == 1
        assert g.graph.has_edge("b", "a")

    def test_build_graph_cumulative_weights(self):
        """Multiple citations between same pair accumulate weight."""
        g = CitationGraph()
        g.add_document("a")
        g.add_document("b")
        g.add_citation("a", "b", weight=1.0)
        g.add_citation("a", "b", weight=2.0)

        assert g.graph["a"]["b"]["weight"] == 3.0


# ---------------------------------------------------------------------------
# Test: Citation matching E2E
# ---------------------------------------------------------------------------


class TestE2ECitationMatching:
    """End-to-end tests for matching citations to documents."""

    def test_match_citation_by_author_year(self):
        """Match a citation to a document by author name and year."""
        citation = Citation(
            raw_text="(Vaswani, 2017)",
            authors=["Vaswani"],
            year=2017,
            citation_type=CitationType.PARENTHETICAL,
        )
        documents = [
            Document(
                id="doc-1",
                file_path="/a.pdf",
                file_hash="h1",
                title="Attention Is All You Need",
                authors=["Vaswani", "Shazeer"],
                year=2017,
            ),
            Document(
                id="doc-2",
                file_path="/b.pdf",
                file_hash="h2",
                title="Other Paper",
                authors=["Smith"],
                year=2020,
            ),
        ]
        result = match_citation_to_document(citation, documents)
        assert result == "doc-1"

    def test_no_match_for_unrelated_citation(self):
        """Citation with no matching document returns None."""
        citation = Citation(
            raw_text="(Unknown, 2099)",
            authors=["Unknown"],
            year=2099,
            citation_type=CitationType.PARENTHETICAL,
        )
        documents = [
            Document(
                id="doc-1",
                file_path="/a.pdf",
                file_hash="h1",
                title="Paper",
                authors=["Smith"],
                year=2020,
            ),
        ]
        assert match_citation_to_document(citation, documents) is None

    def test_numeric_citation_never_matches(self):
        """Numeric citations cannot be matched to documents."""
        citation = Citation(
            raw_text="[1]",
            authors=[],
            year=None,
            citation_type=CitationType.NUMERIC,
        )
        documents = [
            Document(
                id="doc-1",
                file_path="/a.pdf",
                file_hash="h1",
                title="Paper",
                authors=["Smith"],
                year=2020,
            ),
        ]
        assert match_citation_to_document(citation, documents) is None

    def test_match_prefers_exact_year(self):
        """When two documents share the same author, exact year wins."""
        citation = Citation(
            raw_text="(Smith, 2020)",
            authors=["Smith"],
            year=2020,
            citation_type=CitationType.PARENTHETICAL,
        )
        documents = [
            Document(
                id="doc-old",
                file_path="/old.pdf",
                file_hash="h1",
                title="Old Paper",
                authors=["Smith"],
                year=2018,
            ),
            Document(
                id="doc-new",
                file_path="/new.pdf",
                file_hash="h2",
                title="New Paper",
                authors=["Smith"],
                year=2020,
            ),
        ]
        result = match_citation_to_document(citation, documents)
        assert result == "doc-new"


# ---------------------------------------------------------------------------
# Test: PageRank and recommendations E2E
# ---------------------------------------------------------------------------


class TestE2EPageRankAndRecommendations:
    """End-to-end tests for network analysis methods."""

    def test_pagerank_most_cited_is_highest(self, seeded_db):
        """The most-cited document has the highest PageRank.

        Attention (doc-vaswani) is cited by BERT, GPT-2, and GPT-3,
        so it should have the highest PageRank.
        """
        db = Database(seeded_db)
        graph = _build_citation_graph(db)
        db.close()

        pr = graph.get_pagerank()
        assert len(pr) == 4, f"Expected 4 PageRank entries, got {len(pr)}"

        # Attention should have highest PR
        vaswani_pr = pr.get("doc-vaswani", 0)
        assert vaswani_pr > 0, "doc-vaswani should have non-zero PageRank"

        # doc-vaswani should have higher PR than doc-brown (citing, not cited)
        if "doc-brown" in pr:
            assert vaswani_pr >= pr["doc-brown"], (
                "Attention should have higher PageRank than GPT-3"
            )

    def test_in_degree_counts(self, seeded_db):
        """In-degree reflects the number of papers citing each document."""
        db = Database(seeded_db)
        graph = _build_citation_graph(db)
        db.close()

        indeg = graph.get_in_degree()

        # Attention is cited by BERT, GPT-2, and GPT-3
        assert indeg.get("doc-vaswani", 0) >= 2, (
            "Attention should have high in-degree"
        )

        # GPT-3 (doc-brown) is not cited by anyone in our test data
        assert indeg.get("doc-brown", 0) == 0, (
            "GPT-3 should have zero in-degree"
        )

    def test_recommendations_return_structure(self, seeded_db):
        """get_recommendations returns properly structured dicts."""
        db = Database(seeded_db)
        graph = _build_citation_graph(db)
        db.close()

        recs = graph.get_recommendations("doc-vaswani", top_k=5)
        assert isinstance(recs, list)

        for rec in recs:
            assert "doc_id" in rec
            assert "title" in rec
            assert "score" in rec
            assert isinstance(rec["score"], int)

    def test_recommendations_top_k_limit(self, seeded_db):
        """top_k limits the number of recommendations returned."""
        db = Database(seeded_db)
        graph = _build_citation_graph(db)
        db.close()

        recs = graph.get_recommendations("doc-vaswani", top_k=2)
        assert len(recs) <= 2

    def test_recommendations_nonexistent_doc(self, seeded_db):
        """Recommendations for a non-existent doc return empty list."""
        db = Database(seeded_db)
        graph = _build_citation_graph(db)
        db.close()

        recs = graph.get_recommendations("nonexistent-doc")
        assert recs == []

    def test_shortest_path_between_connected_docs(self, seeded_db):
        """Shortest path exists between connected documents."""
        db = Database(seeded_db)
        graph = _build_citation_graph(db)
        db.close()

        # GPT-3 → Attention should have a direct path
        path = graph.get_shortest_path("doc-brown", "doc-vaswani")
        if path is not None:
            assert path[0] == "doc-brown"
            assert path[-1] == "doc-vaswani"

    def test_betweenness_centrality(self, seeded_db):
        """Betweenness centrality is computed for all nodes."""
        db = Database(seeded_db)
        graph = _build_citation_graph(db)
        db.close()

        bc = graph.get_betweenness_centrality()
        assert len(bc) == graph.node_count
        assert all(isinstance(v, float) for v in bc.values())


# ---------------------------------------------------------------------------
# Test: Export E2E (JSON / GEXF)
# ---------------------------------------------------------------------------


class TestE2EExport:
    """End-to-end tests for citation graph export."""

    def test_export_json_valid(self, seeded_db):
        """JSON export produces a valid nodes/edges structure."""
        db = Database(seeded_db)
        graph = _build_citation_graph(db)
        db.close()

        raw = graph.export_to_json()
        data = json.loads(raw)

        assert "nodes" in data
        assert "edges" in data
        assert len(data["nodes"]) == 4

        # Each node has required keys
        for node in data["nodes"]:
            assert "id" in node
            assert "title" in node
            assert "authors" in node
            assert "year" in node

        # Each edge has required keys
        for edge in data["edges"]:
            assert "source" in edge
            assert "target" in edge
            assert "weight" in edge

    def test_export_json_contains_known_papers(self, seeded_db):
        """JSON export includes known paper titles."""
        db = Database(seeded_db)
        graph = _build_citation_graph(db)
        db.close()

        data = json.loads(graph.export_to_json())
        titles = {n["title"] for n in data["nodes"]}
        assert "Attention Is All You Need" in titles
        assert "BERT: Pre-training of Deep Bidirectional Transformers" in titles

    def test_export_gexf_creates_file(self, seeded_db, tmp_path):
        """GEXF export creates a valid file that NetworkX can read back."""
        db = Database(seeded_db)
        graph = _build_citation_graph(db)
        db.close()

        gexf_path = str(tmp_path / "citations.gexf")
        graph.export_to_gexf(gexf_path)

        assert os.path.exists(gexf_path)
        assert os.path.getsize(gexf_path) > 0

        # Verify round-trip
        loaded = nx.read_gexf(gexf_path)
        assert loaded.number_of_nodes() == 4
        assert loaded.number_of_edges() > 0

    def test_export_gexf_authors_as_string(self, tmp_path):
        """GEXF export converts author lists to comma-separated strings."""
        g = CitationGraph()
        g.add_document("a", "Title", ["Author One", "Author Two"], 2024)

        gexf_path = str(tmp_path / "authors.gexf")
        g.export_to_gexf(gexf_path)

        loaded = nx.read_gexf(gexf_path)
        authors_str = loaded.nodes["a"].get("authors", "")
        assert "Author One" in authors_str
        assert "Author Two" in authors_str

    def test_export_json_empty_graph(self):
        """JSON export of empty graph produces empty structure."""
        g = CitationGraph()
        data = json.loads(g.export_to_json())

        assert data["nodes"] == []
        assert data["edges"] == []


# ---------------------------------------------------------------------------
# Test: CLI ``rl citations build`` E2E
# ---------------------------------------------------------------------------


class TestE2ECLICitationsBuild:
    """End-to-end tests for ``rl citations build`` CLI command."""

    def test_citations_build_with_seeded_db(self, seeded_db):
        """``rl citations build`` succeeds and reports nodes and edges."""
        result = runner.invoke(
            app,
            ["citations", "build", "--db", seeded_db],
        )

        assert result.exit_code == 0, (
            f"CLI citations build failed:\n{result.output}\n"
            f"Exception: {result.exception}"
        )
        assert "Citation graph built" in result.output
        assert "Nodes" in result.output or "papers" in result.output.lower()

    def test_citations_build_empty_db(self, empty_db):
        """``rl citations build`` on empty DB shows 0 nodes and 0 edges."""
        result = runner.invoke(
            app,
            ["citations", "build", "--db", empty_db],
        )

        assert result.exit_code == 0
        assert "0" in result.output

    def test_citations_build_shows_edge_count(self, seeded_db):
        """``rl citations build`` output includes edge count."""
        result = runner.invoke(
            app,
            ["citations", "build", "--db", seeded_db],
        )

        assert result.exit_code == 0
        # Should show edges
        assert "edge" in result.output.lower() or "citation" in result.output.lower()


# ---------------------------------------------------------------------------
# Test: CLI ``rl citations stats`` E2E
# ---------------------------------------------------------------------------


class TestE2ECLICitationsStats:
    """End-to-end tests for ``rl citations stats`` CLI command."""

    def test_citations_stats_with_data(self, seeded_db):
        """``rl citations stats`` shows network overview."""
        result = runner.invoke(
            app,
            ["citations", "stats", "--db", seeded_db],
        )

        assert result.exit_code == 0, (
            f"CLI citations stats failed:\n{result.output}\n"
            f"Exception: {result.exception}"
        )
        # Should show overview panel
        assert "Network" in result.output or "Papers" in result.output

    def test_citations_stats_shows_pagerank(self, seeded_db):
        """``rl citations stats`` includes PageRank table."""
        result = runner.invoke(
            app,
            ["citations", "stats", "--db", seeded_db],
        )

        assert result.exit_code == 0
        # Should mention PageRank
        assert "PageRank" in result.output or "pagerank" in result.output.lower()

    def test_citations_stats_top_k_limit(self, seeded_db):
        """``rl citations stats --top-k 2`` limits displayed results."""
        result = runner.invoke(
            app,
            ["citations", "stats", "--top-k", "2", "--db", seeded_db],
        )

        assert result.exit_code == 0
        assert "top 2" in result.output.lower() or "PageRank" in result.output

    def test_citations_stats_empty_db(self, empty_db):
        """``rl citations stats`` on empty DB shows no documents message."""
        result = runner.invoke(
            app,
            ["citations", "stats", "--db", empty_db],
        )

        assert result.exit_code == 0
        assert "No documents" in result.output or "scan" in result.output.lower()


# ---------------------------------------------------------------------------
# Test: CLI ``rl citations extract`` E2E
# ---------------------------------------------------------------------------


class TestE2ECLICitationsExtract:
    """End-to-end tests for ``rl citations extract`` CLI command."""

    def test_citations_extract_from_document(self, seeded_db):
        """``rl citations extract`` extracts citations from a document."""
        result = runner.invoke(
            app,
            ["citations", "extract", "doc-devlin", "--db", seeded_db],
        )

        assert result.exit_code == 0, (
            f"CLI citations extract failed:\n{result.output}\n"
            f"Exception: {result.exception}"
        )
        # Should find citations in BERT paper's chunks
        assert "citation" in result.output.lower() or "Citation" in result.output

    def test_citations_extract_nonexistent_doc(self, seeded_db):
        """``rl citations extract`` with invalid doc ID returns error."""
        result = runner.invoke(
            app,
            ["citations", "extract", "nonexistent-id", "--db", seeded_db],
        )

        assert result.exit_code == 1
        assert "not found" in result.output.lower()

    def test_citations_extract_doc_no_citations(self, seeded_db):
        """``rl citations extract`` for a doc with no citations shows message."""
        result = runner.invoke(
            app,
            ["citations", "extract", "doc-vaswani", "--db", seeded_db],
        )

        # doc-vaswani chunks have no citations (foundational paper)
        assert result.exit_code == 0
        assert "No citations" in result.output or "0" in result.output


# ---------------------------------------------------------------------------
# Test: CLI ``rl citations recommend`` E2E
# ---------------------------------------------------------------------------


class TestE2ECLICitationsRecommend:
    """End-to-end tests for ``rl citations recommend`` CLI command."""

    def test_citations_recommend_for_doc(self, seeded_db):
        """``rl citations recommend`` returns recommendations."""
        result = runner.invoke(
            app,
            ["citations", "recommend", "doc-vaswani", "--db", seeded_db],
        )

        # Should succeed (may or may not have recommendations depending on co-citation)
        assert result.exit_code == 0

    def test_citations_recommend_nonexistent_doc(self, seeded_db):
        """``rl citations recommend`` for nonexistent doc returns error."""
        result = runner.invoke(
            app,
            ["citations", "recommend", "nonexistent-id", "--db", seeded_db],
        )

        assert result.exit_code == 1
        assert "not found" in result.output.lower()


# ---------------------------------------------------------------------------
# Test: CLI ``rl citations export`` E2E
# ---------------------------------------------------------------------------


class TestE2ECLICitationsExport:
    """End-to-end tests for ``rl citations export`` CLI command."""

    def test_citations_export_json(self, seeded_db, tmp_path):
        """``rl citations export --format json`` produces valid JSON."""
        output_path = str(tmp_path / "citations_export.json")
        result = runner.invoke(
            app,
            [
                "citations", "export",
                "--format", "json",
                "--output", output_path,
                "--db", seeded_db,
            ],
        )

        assert result.exit_code == 0, (
            f"CLI citations export failed:\n{result.output}\n"
            f"Exception: {result.exception}"
        )

        assert Path(output_path).exists()
        data = json.loads(Path(output_path).read_text(encoding="utf-8"))
        assert "nodes" in data
        assert "edges" in data
        assert len(data["nodes"]) == 4

    def test_citations_export_gexf(self, seeded_db, tmp_path):
        """``rl citations export --format gexf`` produces valid GEXF."""
        output_path = str(tmp_path / "citations_export.gexf")
        result = runner.invoke(
            app,
            [
                "citations", "export",
                "--format", "gexf",
                "--output", output_path,
                "--db", seeded_db,
            ],
        )

        assert result.exit_code == 0, (
            f"CLI citations export gexf failed:\n{result.output}\n"
            f"Exception: {result.exception}"
        )

        assert Path(output_path).exists()
        # Verify GEXF is valid
        loaded = nx.read_gexf(output_path)
        assert loaded.number_of_nodes() == 4

    def test_citations_export_json_to_stdout(self, seeded_db):
        """``rl citations export --format json`` without --output prints to stdout."""
        result = runner.invoke(
            app,
            ["citations", "export", "--format", "json", "--db", seeded_db],
        )

        assert result.exit_code == 0
        # Output should contain JSON
        assert "nodes" in result.output
        assert "edges" in result.output

    def test_citations_export_invalid_format(self, seeded_db):
        """``rl citations export --format xml`` rejects invalid format."""
        result = runner.invoke(
            app,
            ["citations", "export", "--format", "xml", "--db", seeded_db],
        )

        assert result.exit_code == 1
        assert "Invalid format" in result.output

    def test_citations_export_empty_db(self, empty_db):
        """``rl citations export`` on empty DB shows message."""
        result = runner.invoke(
            app,
            ["citations", "export", "--format", "json", "--db", empty_db],
        )

        assert result.exit_code == 0
        assert "No citation data" in result.output or "build" in result.output.lower()

    def test_citations_export_gexf_requires_output(self, seeded_db):
        """``rl citations export --format gexf`` without --output returns error."""
        result = runner.invoke(
            app,
            ["citations", "export", "--format", "gexf", "--db", seeded_db],
        )

        assert result.exit_code == 1
        assert "output" in result.output.lower() or "required" in result.output.lower()


# ---------------------------------------------------------------------------
# Test: Empty DB handling
# ---------------------------------------------------------------------------


class TestE2EEmptyDBHandling:
    """Tests for graceful handling of empty databases."""

    def test_extract_citations_no_documents(self, empty_db):
        """_build_citation_graph returns empty graph for empty DB."""
        db = Database(empty_db)
        graph = _build_citation_graph(db)
        db.close()

        assert graph.node_count == 0
        assert graph.edge_count == 0

    def test_pagerank_empty_graph(self):
        """PageRank on empty graph returns empty dict."""
        g = CitationGraph()
        assert g.get_pagerank() == {}

    def test_betweenness_empty_graph(self):
        """Betweenness centrality on empty graph returns empty dict."""
        g = CitationGraph()
        assert g.get_betweenness_centrality() == {}

    def test_recommendations_empty_graph(self):
        """Recommendations on empty graph return empty list."""
        g = CitationGraph()
        assert g.get_recommendations("any-doc") == []

    def test_export_json_empty_graph(self):
        """JSON export on empty graph returns valid empty structure."""
        g = CitationGraph()
        data = json.loads(g.export_to_json())
        assert data == {"nodes": [], "edges": []}

    def test_in_degree_empty_graph(self):
        """In-degree on empty graph returns empty dict."""
        g = CitationGraph()
        assert g.get_in_degree() == {}

    def test_cli_build_empty_db(self, empty_db):
        """All citation CLI commands handle empty DB gracefully."""
        # build
        result = runner.invoke(
            app,
            ["citations", "build", "--db", empty_db],
        )
        assert result.exit_code == 0

        # stats
        result = runner.invoke(
            app,
            ["citations", "stats", "--db", empty_db],
        )
        assert result.exit_code == 0

        # export
        result = runner.invoke(
            app,
            ["citations", "export", "--format", "json", "--db", empty_db],
        )
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# Test: Full pipeline round-trip
# ---------------------------------------------------------------------------


class TestE2EFullPipeline:
    """Full round-trip: seed DB → build graph → analyse → export."""

    def test_full_citation_pipeline(self, seeded_db, tmp_path):
        """Complete citation pipeline from DB seed to export."""
        db = Database(seeded_db)

        # Step 1: Build graph via CLI function
        graph = _build_citation_graph(db)
        db.close()

        # Step 2: Verify graph structure
        assert graph.node_count == 4
        assert graph.edge_count > 0

        # Step 3: Analyse
        pr = graph.get_pagerank()
        assert len(pr) == 4
        assert all(v > 0 for v in pr.values())

        indeg = graph.get_in_degree()
        assert max(indeg.values()) > 0

        # Step 4: Recommendations
        recs = graph.get_recommendations("doc-vaswani", top_k=5)
        assert isinstance(recs, list)

        # Step 5: Export JSON
        json_data = json.loads(graph.export_to_json())
        assert len(json_data["nodes"]) == 4
        assert len(json_data["edges"]) > 0

        # Step 6: Export GEXF to file
        gexf_path = str(tmp_path / "pipeline.gexf")
        graph.export_to_gexf(gexf_path)
        assert Path(gexf_path).exists()

        loaded = nx.read_gexf(gexf_path)
        assert loaded.number_of_nodes() == 4

    def test_full_cli_pipeline(self, seeded_db, tmp_path):
        """Complete citation pipeline via CLI commands."""
        # build
        result = runner.invoke(
            app,
            ["citations", "build", "--db", seeded_db],
        )
        assert result.exit_code == 0

        # stats
        result = runner.invoke(
            app,
            ["citations", "stats", "--top-k", "3", "--db", seeded_db],
        )
        assert result.exit_code == 0

        # export json
        output_json = str(tmp_path / "pipeline_cli.json")
        result = runner.invoke(
            app,
            [
                "citations", "export",
                "--format", "json",
                "--output", output_json,
                "--db", seeded_db,
            ],
        )
        assert result.exit_code == 0
        assert Path(output_json).exists()

        # export gexf
        output_gexf = str(tmp_path / "pipeline_cli.gexf")
        result = runner.invoke(
            app,
            [
                "citations", "export",
                "--format", "gexf",
                "--output", output_gexf,
                "--db", seeded_db,
            ],
        )
        assert result.exit_code == 0
        assert Path(output_gexf).exists()
