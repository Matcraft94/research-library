"""Citation graph builder and analyser.

Builds a directed citation graph from documents and their extracted
citations, then provides network-analysis methods such as PageRank,
betweenness centrality, shortest-path lookup, co-citation-based
recommendations, and export to JSON / GEXF.

The graph is **directed**: an edge *A → B* means document *A* cites
document *B*.  Nodes carry metadata (title, authors, year).  Edges
may carry a ``weight`` attribute when the same citation is detected
multiple times.

Usage::

    from src.citations.graph import CitationGraph

    graph = CitationGraph()
    graph.add_document("doc1", "Attention Is All You Need", ["Vaswani et al."], 2017)
    graph.add_document("doc2", "BERT", ["Devlin et al."], 2019)
    graph.add_citation("doc2", "doc1")

    pagerank = graph.get_pagerank()
    recommendations = graph.get_recommendations("doc2", top_k=5)
    graph.export_to_gexf("citations.gexf")
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from typing import Any, Optional

import networkx as nx

logger = logging.getLogger(__name__)


class CitationGraph:
    """Builds and analyses a directed graph of paper citations.

    Wraps :class:`networkx.DiGraph` and adds document metadata,
    network-analysis helpers, and export utilities.

    Parameters
    ----------
    graph:
        Optional pre-built NetworkX ``DiGraph``.  When *None*, a new
        empty graph is created.
    """

    def __init__(self, graph: nx.DiGraph | None = None) -> None:
        self._graph: nx.DiGraph = graph if graph is not None else nx.DiGraph()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def graph(self) -> nx.DiGraph:
        """Underlying NetworkX directed graph."""
        return self._graph

    @property
    def node_count(self) -> int:
        """Number of document nodes in the graph."""
        return self._graph.number_of_nodes()

    @property
    def edge_count(self) -> int:
        """Number of citation edges in the graph."""
        return self._graph.number_of_edges()

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def build_graph(
        self,
        documents: list[dict[str, Any]],
        citations: list[dict[str, Any]],
    ) -> None:
        """Build the citation graph from document and citation lists.

        Parameters
        ----------
        documents:
            List of document dicts.  Each dict must contain ``doc_id``
            and may include ``title``, ``authors`` (list[str]), and
            ``year`` (int).
        citations:
            List of citation dicts.  Each dict must contain
            ``from_doc_id`` and ``to_doc_id`` and may include
            ``weight`` (float, default 1.0).
        """
        self._graph.clear()

        for doc in documents:
            self.add_document(
                doc_id=doc["doc_id"],
                title=doc.get("title", ""),
                authors=doc.get("authors", []),
                year=doc.get("year"),
            )

        for cit in citations:
            self.add_citation(
                from_doc_id=cit["from_doc_id"],
                to_doc_id=cit["to_doc_id"],
                weight=cit.get("weight", 1.0),
            )

        logger.info(
            "Built citation graph: %d nodes, %d edges.",
            self._graph.number_of_nodes(),
            self._graph.number_of_edges(),
        )

    def add_document(
        self,
        doc_id: str,
        title: str = "",
        authors: list[str] | None = None,
        year: int | None = None,
    ) -> None:
        """Add a document node to the graph.

        If the node already exists its metadata is updated.

        Parameters
        ----------
        doc_id:
            Unique document identifier.
        title:
            Document title.
        authors:
            List of author names.
        year:
            Publication year.
        """
        self._graph.add_node(
            doc_id,
            title=title,
            authors=authors or [],
            year=year,
        )

    def add_citation(
        self,
        from_doc_id: str,
        to_doc_id: str,
        weight: float = 1.0,
    ) -> None:
        """Add a directed citation edge (*from_doc_id* → *to_doc_id*).

        If the edge already exists its weight is incremented by
        *weight* (cumulative).  Missing endpoints are auto-created
        with empty metadata.

        Parameters
        ----------
        from_doc_id:
            Citing document.
        to_doc_id:
            Cited document.
        weight:
            Edge weight (default 1.0).
        """
        # Auto-create nodes with empty metadata if missing
        if from_doc_id not in self._graph:
            self._graph.add_node(from_doc_id, title="", authors=[], year=None)
        if to_doc_id not in self._graph:
            self._graph.add_node(to_doc_id, title="", authors=[], year=None)

        if self._graph.has_edge(from_doc_id, to_doc_id):
            self._graph[from_doc_id][to_doc_id]["weight"] += weight
        else:
            self._graph.add_edge(from_doc_id, to_doc_id, weight=weight)

    # ------------------------------------------------------------------
    # Analysis methods
    # ------------------------------------------------------------------

    def get_pagerank(self, **kwargs: Any) -> dict[str, float]:
        """Compute PageRank for every document.

        Parameters
        ----------
        **kwargs:
            Forwarded to :func:`networkx.pagerank` (e.g. ``alpha``,
            ``max_iter``, ``weight``).

        Returns
        -------
        dict[str, float]
            Mapping of ``doc_id → PageRank score``.
        """
        if self._graph.number_of_nodes() == 0:
            return {}
        kwargs.setdefault("weight", "weight")
        return nx.pagerank(self._graph, **kwargs)

    def get_betweenness_centrality(self, **kwargs: Any) -> dict[str, float]:
        """Compute betweenness centrality for every document.

        Parameters
        ----------
        **kwargs:
            Forwarded to :func:`networkx.betweenness_centrality`.

        Returns
        -------
        dict[str, float]
            Mapping of ``doc_id → betweenness score``.
        """
        if self._graph.number_of_nodes() == 0:
            return {}
        kwargs.setdefault("weight", "weight")
        return nx.betweenness_centrality(self._graph, **kwargs)

    def get_in_degree(self) -> dict[str, int]:
        """Return the in-degree (citation count received) for each paper.

        Returns
        -------
        dict[str, int]
            Mapping of ``doc_id → number of incoming citations``.
        """
        return dict(self._graph.in_degree())

    def get_out_degree(self) -> dict[str, int]:
        """Return the out-degree (citation count made) for each paper.

        Returns
        -------
        dict[str, int]
            Mapping of ``doc_id → number of outgoing citations``.
        """
        return dict(self._graph.out_degree())

    def get_shortest_path(
        self, from_id: str, to_id: str
    ) -> list[str] | None:
        """Find the shortest directed path between two documents.

        Parameters
        ----------
        from_id:
            Source document ID.
        to_id:
            Target document ID.

        Returns
        -------
        list[str] | None
            Ordered list of ``doc_id`` strings forming the path, or
            ``None`` when no path exists or either node is absent.
        """
        if from_id not in self._graph or to_id not in self._graph:
            return None
        try:
            return nx.shortest_path(self._graph, from_id, to_id)
        except nx.NetworkXNoPath:
            return None

    def get_recommendations(
        self, doc_id: str, top_k: int = 5
    ) -> list[dict[str, Any]]:
        """Recommend similar papers based on co-citation similarity.

        Two papers are *co-cited* when they are both cited by the same
        third paper.  The recommendation score is the number of shared
        citing papers (Jaccard-like co-citation count).

        Parameters
        ----------
        doc_id:
            Document to find recommendations for.
        top_k:
            Maximum number of recommendations.

        Returns
        -------
        list[dict[str, Any]]
            Each dict contains ``doc_id``, ``title``, ``year``,
            ``score`` (co-citation count), and ``authors``.
        """
        if doc_id not in self._graph:
            return []

        # Papers that cite doc_id
        citing_doc: set[str] = set(self._graph.predecessors(doc_id))

        # Build co-citation scores for all other papers
        scores: dict[str, int] = defaultdict(int)
        for other in self._graph.nodes():
            if other == doc_id:
                continue
            other_citing: set[str] = set(self._graph.predecessors(other))
            shared = citing_doc & other_citing
            if shared:
                scores[other] = len(shared)

        # Sort by score descending
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)

        recommendations: list[dict[str, Any]] = []
        for other_id, score in ranked[:top_k]:
            data = self._graph.nodes[other_id]
            recommendations.append({
                "doc_id": other_id,
                "title": data.get("title", ""),
                "year": data.get("year"),
                "authors": data.get("authors", []),
                "score": score,
            })

        return recommendations

    # ------------------------------------------------------------------
    # Export methods
    # ------------------------------------------------------------------

    def export_to_json(self) -> str:
        """Export the graph as a JSON string.

        The output schema::

            {
              "nodes": [
                {"id": "...", "title": "...", "authors": [...], "year": 2024}
              ],
              "edges": [
                {"source": "...", "target": "...", "weight": 1.0}
              ]
            }

        Returns
        -------
        str
            JSON string with nodes and edges.
        """
        nodes = []
        for node_id, data in self._graph.nodes(data=True):
            nodes.append({
                "id": node_id,
                "title": data.get("title", ""),
                "authors": data.get("authors", []),
                "year": data.get("year"),
            })

        edges = []
        for source, target, data in self._graph.edges(data=True):
            edges.append({
                "source": source,
                "target": target,
                "weight": data.get("weight", 1.0),
            })

        return json.dumps(
            {"nodes": nodes, "edges": edges},
            ensure_ascii=False,
            indent=2,
        )

    def export_to_gexf(self, path: str) -> None:
        """Export the graph to a GEXF file for visualisation in Gephi.

        Parameters
        ----------
        path:
            Destination file path (e.g. ``"citations.gexf"``).
        """
        # GEXF export needs serialisable node/edge attributes.
        # Convert list fields (authors) to comma-separated strings.
        export_graph = nx.DiGraph()
        for node_id, data in self._graph.nodes(data=True):
            export_data = dict(data)
            authors = export_data.pop("authors", [])
            export_data["authors"] = ", ".join(authors) if authors else ""
            if export_data.get("year") is None:
                export_data["year"] = ""
            export_graph.add_node(node_id, **export_data)

        for source, target, data in self._graph.edges(data=True):
            export_graph.add_edge(source, target, **data)

        nx.write_gexf(export_graph, path)
        logger.info("Exported citation graph to GEXF: %s", path)
