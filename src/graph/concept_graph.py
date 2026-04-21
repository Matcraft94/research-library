"""Concept graph builder for the knowledge graph.

Assembles extracted concepts into a navigable graph using NetworkX,
supporting subgraph extraction, centrality analysis, shortest path
finding, and export to multiple visualization formats (Mermaid, DOT,
D3 JSON).

Usage::

    from src.graph.concept_graph import ConceptGraph
    from src.core.database import Database

    db = Database("./data/library.db")
    db.initialize()

    graph = ConceptGraph(db=db)
    graph.build_from_documents()

    # Get central concepts
    central = graph.get_central_concepts(top_k=5)

    # Export for visualization
    mermaid = graph.export_mermaid()
    dot = graph.export_dot()
    d3_json = graph.export_d3_json()
"""

from __future__ import annotations

import json
import logging
from collections import deque
from typing import Any, Optional

import networkx as nx

from src.core.database import Database
from src.core.models import ConceptEdge, ConceptNode

logger = logging.getLogger(__name__)


class ConceptGraph:
    """Builds and queries a navigable graph of concepts.

    Reads concepts and their relationships from the database,
    constructs a NetworkX graph, and provides methods for
    traversal, analysis, and export.

    Parameters
    ----------
    db:
        Database instance (must be initialized with concept schema).
    """

    def __init__(self, db: Database) -> None:
        self._db = db
        self._graph = nx.Graph()
        self._nodes: dict[str, ConceptNode] = {}
        self._built = False

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def build_from_documents(
        self,
        document_ids: list[str] | None = None,
    ) -> dict[str, list]:
        """Build the concept graph from documents in the database.

        Loads concepts and edges from the database. If *document_ids*
        is provided, only concepts associated with those documents
        are included. Otherwise, all concepts are loaded.

        Parameters
        ----------
        document_ids:
            Optional list of document UUIDs to scope the graph.

        Returns
        -------
        dict
            ``{"nodes": [...ConceptNode], "edges": [...ConceptEdge]}``
        """
        self._graph.clear()
        self._nodes.clear()
        self._built = False

        # 1. Load concepts
        if document_ids:
            concept_rows = self._load_concepts_for_documents(document_ids)
        else:
            concept_rows = self._load_all_concepts()

        # 2. Add nodes
        for row in concept_rows:
            node = ConceptNode(
                id=row["id"],
                name=row["name"],
                definition=row["definition"],
                frequency=row["frequency"],
            )
            self._nodes[node.id] = node
            self._graph.add_node(node.id, name=node.name, definition=node.definition)

        # 3. Load and add edges
        node_ids = set(self._nodes.keys())
        edge_rows = self._load_edges(node_ids)
        self._edges: list[ConceptEdge] = []

        for row in edge_rows:
            source_id = row["source_id"]
            target_id = row["target_id"]
            if source_id in node_ids and target_id in node_ids:
                edge = ConceptEdge(
                    source_id=source_id,
                    target_id=target_id,
                    weight=row["weight"],
                    edge_type=row["edge_type"],
                )
                self._edges.append(edge)
                self._graph.add_edge(
                    source_id, target_id,
                    weight=edge.weight,
                    edge_type=edge.edge_type,
                )

        self._built = True
        logger.info(
            "Built concept graph: %d nodes, %d edges.",
            self._graph.number_of_nodes(),
            self._graph.number_of_edges(),
        )

        return self.get_graph()

    # ------------------------------------------------------------------
    # Query methods
    # ------------------------------------------------------------------

    def get_graph(self) -> dict[str, list]:
        """Return the current graph as nodes and edges lists.

        Returns
        -------
        dict
            ``{"nodes": [...ConceptNode], "edges": [...ConceptEdge]}``
        """
        nodes = list(self._nodes.values())
        edges = list(getattr(self, "_edges", []))
        return {"nodes": nodes, "edges": edges}

    def get_subgraph(
        self, concept_name: str, depth: int = 2
    ) -> dict[str, list]:
        """Extract a local subgraph around a concept.

        Performs a BFS from the named concept to the specified depth
        and returns the induced subgraph.

        Parameters
        ----------
        concept_name:
            Name of the center concept.
        depth:
            Number of hops to include (0 = just the concept itself).

        Returns
        -------
        dict
            ``{"nodes": [...ConceptNode], "edges": [...ConceptEdge]}``
        """
        # Find node ID by name
        center_id = self._find_node_id_by_name(concept_name)
        if center_id is None:
            return {"nodes": [], "edges": []}

        if depth == 0:
            return {
                "nodes": [self._nodes[center_id]],
                "edges": [],
            }

        # BFS to find reachable nodes within depth
        visited: set[str] = {center_id}
        queue: deque[tuple[str, int]] = deque([(center_id, 0)])

        while queue:
            node_id, current_depth = queue.popleft()
            if current_depth >= depth:
                continue
            for neighbor in self._graph.neighbors(node_id):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, current_depth + 1))

        # Build subgraph
        sub_nodes = [self._nodes[nid] for nid in visited if nid in self._nodes]
        sub_edges = [
            edge for edge in getattr(self, "_edges", [])
            if edge.source_id in visited and edge.target_id in visited
        ]

        return {"nodes": sub_nodes, "edges": sub_edges}

    def get_central_concepts(self, top_k: int = 10) -> list[ConceptNode]:
        """Return the most central concepts by weighted degree.

        Uses the sum of edge weights as the centrality metric.

        Parameters
        ----------
        top_k:
            Maximum number of concepts to return.

        Returns
        -------
        list[ConceptNode]
            Concepts sorted by centrality (highest first).
        """
        if not self._nodes:
            return []

        # Compute weighted degree for each node
        weighted_degrees: dict[str, float] = {}
        for node_id in self._graph.nodes():
            degree = 0.0
            for _, neighbor, data in self._graph.edges(node_id, data=True):
                degree += data.get("weight", 1.0)
            weighted_degrees[node_id] = degree

        # Sort by weighted degree descending
        sorted_ids = sorted(
            weighted_degrees.keys(),
            key=lambda nid: weighted_degrees[nid],
            reverse=True,
        )

        result = []
        for nid in sorted_ids[:top_k]:
            if nid in self._nodes:
                result.append(self._nodes[nid])

        return result

    def find_path(
        self, from_concept: str, to_concept: str
    ) -> list[ConceptNode] | None:
        """Find the shortest path between two concepts.

        Uses BFS (unweighted shortest path) on the graph.

        Parameters
        ----------
        from_concept:
            Name of the source concept.
        to_concept:
            Name of the target concept.

        Returns
        -------
        list[ConceptNode] | None
            Ordered list of concepts forming the path, or ``None``
            if no path exists or a concept is not found.
        """
        source_id = self._find_node_id_by_name(from_concept)
        target_id = self._find_node_id_by_name(to_concept)

        if source_id is None or target_id is None:
            return None

        if source_id == target_id:
            return [self._nodes[source_id]]

        try:
            path_ids = nx.shortest_path(self._graph, source_id, target_id)
        except nx.NetworkXNoPath:
            return None
        except nx.NodeNotFound:
            return None

        return [self._nodes[nid] for nid in path_ids if nid in self._nodes]

    # ------------------------------------------------------------------
    # Export methods
    # ------------------------------------------------------------------

    def export_mermaid(self) -> str:
        """Export the graph as a Mermaid flowchart string.

        Nodes are referenced by sanitized name (spaces replaced with
        underscores). Edge weights are shown as labels.

        Returns
        -------
        str
            Mermaid-compatible graph definition.
        """
        lines = ["graph TD"]

        if not self._nodes:
            return "\n".join(lines)

        # Build a mapping of node_id -> safe mermaid label
        labels: dict[str, str] = {}
        for nid, node in self._nodes.items():
            safe = _sanitize_label(node.name)
            labels[nid] = safe
            lines.append(f"    {safe}[\"{node.name}\"]")

        for edge in getattr(self, "_edges", []):
            src = labels.get(edge.source_id)
            tgt = labels.get(edge.target_id)
            if src and tgt:
                if edge.weight != 1.0:
                    lines.append(f"    {src} -- \"{edge.weight:.1f}\" --> {tgt}")
                else:
                    lines.append(f"    {src} --- {tgt}")

        return "\n".join(lines)

    def export_dot(self) -> str:
        """Export the graph as a Graphviz DOT string.

        Returns
        -------
        str
            DOT-compatible graph definition.
        """
        lines = ["graph concept_graph {"]

        for nid, node in self._nodes.items():
            safe = _sanitize_label(node.name)
            lines.append(f'    {safe} [label="{node.name}"];')

        for edge in getattr(self, "_edges", []):
            src_label = _sanitize_label(
                self._nodes[edge.source_id].name
            ) if edge.source_id in self._nodes else edge.source_id
            tgt_label = _sanitize_label(
                self._nodes[edge.target_id].name
            ) if edge.target_id in self._nodes else edge.target_id
            if edge.weight != 1.0:
                lines.append(
                    f'    {src_label} -- {tgt_label} [label="{edge.weight:.1f}"];'
                )
            else:
                lines.append(f"    {src_label} -- {tgt_label};")

        lines.append("}")
        return "\n".join(lines)

    def export_d3_json(self) -> str:
        """Export the graph as a D3.js-compatible JSON string.

        The output follows the D3 force-layout convention::

            {
              "nodes": [{"id": "...", "name": "...", "definition": "..."}],
              "links": [{"source": "...", "target": "...", "value": 1.0}]
            }

        Returns
        -------
        str
            JSON string.
        """
        nodes = [
            {
                "id": node.id,
                "name": node.name,
                "definition": node.definition,
                "frequency": node.frequency,
            }
            for node in self._nodes.values()
        ]

        links = [
            {
                "source": edge.source_id,
                "target": edge.target_id,
                "value": edge.weight,
            }
            for edge in getattr(self, "_edges", [])
        ]

        return json.dumps({"nodes": nodes, "links": links}, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _find_node_id_by_name(self, name: str) -> str | None:
        """Look up a node ID by concept name."""
        for nid, node in self._nodes.items():
            if node.name == name:
                return nid
        return None

    def _load_all_concepts(self) -> list:
        """Load all concepts from the database."""
        return self._db.fetchall(
            "SELECT id, name, definition, frequency FROM concepts ORDER BY name"
        )

    def _load_concepts_for_documents(
        self, document_ids: list[str]
    ) -> list:
        """Load concepts associated with specific documents."""
        if not document_ids:
            return []

        placeholders = ",".join("?" for _ in document_ids)
        return self._db.fetchall(
            f"""SELECT DISTINCT c.id, c.name, c.definition, c.frequency
                FROM concepts c
                INNER JOIN concept_document_map cdm ON c.id = cdm.concept_id
                WHERE cdm.document_id IN ({placeholders})
                ORDER BY c.name""",
            tuple(document_ids),
        )

    def _load_edges(self, node_ids: set[str]) -> list:
        """Load edges where both endpoints are in *node_ids*."""
        if not node_ids:
            return []

        return self._db.fetchall(
            "SELECT source_id, target_id, weight, edge_type FROM concept_edges"
        )


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def _sanitize_label(name: str) -> str:
    """Sanitize a concept name for use as a graph label identifier.

    Replaces spaces and special characters with underscores, keeping
    only alphanumeric characters and underscores.
    """
    result: list[str] = []
    for ch in name:
        if ch.isalnum() or ch == "_":
            result.append(ch)
        else:
            result.append("_")
    label = "".join(result)
    # Ensure it starts with a letter or underscore (valid identifier)
    if label and label[0].isdigit():
        label = "_" + label
    return label or "node"
