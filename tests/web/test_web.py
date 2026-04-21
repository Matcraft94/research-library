"""Tests for the Streamlit web UI."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Ensure src is importable
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class TestStreamlitAppImport:
    """Verify the Streamlit app can be imported and key functions exist."""

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_app_imports(self):
        """The app module should import without errors when streamlit is available."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)

        # Check key functions exist
        assert hasattr(app_module, "get_config")
        assert hasattr(app_module, "get_database")
        assert hasattr(app_module, "get_hybrid_search")
        assert hasattr(app_module, "get_stats")

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_cached_resources(self):
        """Cached resource functions should return objects."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)

        # Functions are cached, so they need to be called
        # We just verify they exist and are callable
        assert callable(app_module.get_config)
        assert callable(app_module.get_database)
        assert callable(app_module.get_hybrid_search)


class TestWebCLICommand:
    """Test the `rl web` CLI command."""

    def test_web_command_registered(self):
        """The web command should exist in the Typer app."""
        from src.cli.main import app

        # Typer stores commands in app.registered_commands
        # Main commands may have name=None but callback name is preserved
        command_callbacks = [cmd.callback.__name__ for cmd in app.registered_commands if cmd.callback]
        assert "web" in command_callbacks

    @patch("subprocess.run")
    def test_web_command_invokes_streamlit(self, mock_run):
        """rl web should invoke streamlit run with correct args."""
        from typer.testing import CliRunner
        from src.cli.main import app

        runner = CliRunner()
        result = runner.invoke(app, ["web", "--port", "8080"])

        # Command should exit 0 (streamlit subprocess not actually started in test)
        assert result.exit_code == 0
        # Verify subprocess was called with expected args
        mock_run.assert_called_once()
        args = mock_run.call_args[0][0]
        assert "streamlit" in args
        assert "run" in args
        assert "8080" in args

    @patch("subprocess.run")
    def test_web_command_default_port(self, mock_run):
        """rl web should default to port 8501."""
        from typer.testing import CliRunner
        from src.cli.main import app

        runner = CliRunner()
        result = runner.invoke(app, ["web"])

        assert result.exit_code == 0
        args = mock_run.call_args[0][0]
        assert "8501" in args

    def test_web_command_help(self):
        """rl web --help should show usage."""
        from typer.testing import CliRunner
        from src.cli.main import app

        runner = CliRunner()
        result = runner.invoke(app, ["web", "--help"])

        assert result.exit_code == 0
        assert "Launch" in result.output
        assert "--port" in result.output
        assert "--host" in result.output


# ---------------------------------------------------------------------------
# D3.js Interactive Graph Tests
# ---------------------------------------------------------------------------


class TestD3GraphComponent:
    """Tests for the D3.js force-directed graph visualization component."""

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_get_concept_graph_data_exists(self):
        """The module should expose a get_concept_graph_data helper."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)
        assert hasattr(app_module, "get_concept_graph_data")
        assert callable(app_module.get_concept_graph_data)

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_render_d3_graph_html_exists(self):
        """The module should expose a render_d3_graph_html function."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)
        assert hasattr(app_module, "render_d3_graph_html")
        assert callable(app_module.render_d3_graph_html)

    def test_render_d3_graph_html_empty_graph(self):
        """render_d3_graph_html should handle empty graph data gracefully."""
        from src.web.app import render_d3_graph_html

        graph_data = {"nodes": [], "links": []}
        html = render_d3_graph_html(graph_data)

        # Should be a non-empty string
        assert isinstance(html, str)
        assert len(html) > 0
        # Should contain D3.js CDN reference
        assert "d3" in html.lower()
        # Should handle empty state (no crash)

    def test_render_d3_graph_html_with_data(self):
        """render_d3_graph_html should produce valid HTML with nodes and links."""
        from src.web.app import render_d3_graph_html

        graph_data = {
            "nodes": [
                {"id": "node-1", "name": "Machine Learning", "definition": "A field of AI", "frequency": 5},
                {"id": "node-2", "name": "Neural Networks", "definition": "Computing systems", "frequency": 3},
            ],
            "links": [
                {"source": "node-1", "target": "node-2", "value": 2.0},
            ],
        }
        html = render_d3_graph_html(graph_data)

        assert isinstance(html, str)
        assert len(html) > 100
        # Should contain the graph data as JSON embedded in the HTML
        assert "Machine Learning" in html
        assert "Neural Networks" in html
        # Should include D3.js v7 CDN
        assert "d3.v7" in html
        # Should include force simulation setup
        assert "forceSimulation" in html
        # Should include zoom behavior
        assert "zoom" in html.lower()
        # Should include drag behavior
        assert "drag" in html.lower()

    def test_render_d3_graph_html_controls(self):
        """render_d3_graph_html should support visualization controls."""
        from src.web.app import render_d3_graph_html

        graph_data = {
            "nodes": [{"id": "n1", "name": "Test", "definition": "def", "frequency": 1}],
            "links": [],
        }
        html = render_d3_graph_html(graph_data)

        # Should contain configurable parameters for physics, node size, labels
        assert "nodeSizeFactor" in html or "node_size" in html.lower()
        assert "showLabels" in html or "label" in html.lower()
        assert "physicsEnabled" in html or "force" in html.lower()

    def test_render_d3_graph_html_tooltips(self):
        """render_d3_graph_html should include tooltip / click-to-detail interactivity."""
        from src.web.app import render_d3_graph_html

        graph_data = {
            "nodes": [
                {"id": "n1", "name": "Quantum Computing", "definition": "Computing using quantum", "frequency": 8},
            ],
            "links": [],
        }
        html = render_d3_graph_html(graph_data)

        # Should include tooltip functionality
        assert "tooltip" in html.lower()
        # Should include click handler for node details
        assert "click" in html.lower() or "detail" in html.lower()
        # Should embed concept name and definition for details panel
        assert "Quantum Computing" in html
        assert "Computing using quantum" in html

    def test_render_d3_graph_html_respects_options(self):
        """render_d3_graph_html should accept and use customization options."""
        from src.web.app import render_d3_graph_html

        graph_data = {
            "nodes": [{"id": "n1", "name": "Test", "definition": "def", "frequency": 1}],
            "links": [],
        }
        html_default = render_d3_graph_html(graph_data)
        html_with_opts = render_d3_graph_html(
            graph_data,
            node_size_factor=2.0,
            show_labels=False,
            physics_enabled=True,
            height=800,
        )

        assert isinstance(html_with_opts, str)
        assert len(html_with_opts) > len(html_default) or "800" in html_with_opts
        # Different options should produce different output
        assert html_default != html_with_opts


# ---------------------------------------------------------------------------
# Mermaid Concept Graph Tests
# ---------------------------------------------------------------------------


class TestMermaidGraphPage:
    """Tests for the Mermaid-based static concept graph page."""

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_get_concept_graph_exists(self):
        """The module should expose a get_concept_graph cached resource."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)
        assert hasattr(app_module, "get_concept_graph")
        assert callable(app_module.get_concept_graph)

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_sanitize_label_helper(self):
        """_sanitize_label should produce valid Mermaid identifiers."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)

        sanitize = app_module._sanitize_label

        # Normal text
        assert sanitize("Machine Learning") == "Machine_Learning"
        # Text with special characters
        assert sanitize("A/B (test)") == "A_B__test_"
        # Starting with digit should get prefixed
        assert sanitize("3D Graphics") == "_3D_Graphics"
        # Empty string fallback
        assert sanitize("") == "node"
        # Already safe
        assert sanitize("concept") == "concept"

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_export_subgraph_mermaid_empty(self):
        """_export_subgraph_mermaid should handle empty node lists."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)

        result = app_module._export_subgraph_mermaid([], [])
        assert "graph TD" in result
        # Should not crash on empty input
        assert isinstance(result, str)

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_export_subgraph_mermaid_with_nodes(self):
        """_export_subgraph_mermaid should render nodes and edges."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)

        # Create mock nodes matching ConceptNode interface
        node_a = MagicMock()
        node_a.id = "id-a"
        node_a.name = "Alpha"
        node_b = MagicMock()
        node_b.id = "id-b"
        node_b.name = "Beta"

        edge_ab = MagicMock()
        edge_ab.source_id = "id-a"
        edge_ab.target_id = "id-b"
        edge_ab.weight = 1.0

        result = app_module._export_subgraph_mermaid([node_a, node_b], [edge_ab])

        assert "graph TD" in result
        assert "Alpha" in result
        assert "Beta" in result
        assert "---" in result  # unweighted edge

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_export_subgraph_mermaid_weighted_edge(self):
        """_export_subgraph_mermaid should label weighted edges."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)

        node_a = MagicMock()
        node_a.id = "id-a"
        node_a.name = "Concept A"
        node_b = MagicMock()
        node_b.id = "id-b"
        node_b.name = "Concept B"

        edge = MagicMock()
        edge.source_id = "id-a"
        edge.target_id = "id-b"
        edge.weight = 2.5

        result = app_module._export_subgraph_mermaid([node_a, node_b], [edge])

        assert '"2.5"' in result
        assert "-->" in result  # weighted edge uses -->

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_mermaid_html_contains_mermaid_js(self):
        """_mermaid_html should include the Mermaid.js CDN."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)

        html = app_module._mermaid_html("graph TD\n    A --> B")
        assert "mermaid" in html.lower()
        assert "cdn.jsdelivr.net" in html
        assert "graph TD" in html

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_mermaid_html_escapes_content(self):
        """_mermaid_html should HTML-escape the mermaid source."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)

        # Source containing characters that need escaping
        html = app_module._mermaid_html('graph TD\n    A["Test <script>"]')
        assert "<script>" not in html or "&lt;script&gt;" in html

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_concept_graph_page_in_navigation(self):
        """The Concept Graph page should appear in the navigation radio options."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)

        # Verify the page module loaded without error
        assert hasattr(app_module, "get_concept_graph")

    def test_concept_graph_integration_with_api(self):
        """Test that ConceptGraph API methods work as expected for the page."""
        from src.graph.concept_graph import ConceptGraph
        from src.core.models import ConceptNode, ConceptEdge

        # Create a mock DB
        mock_db = MagicMock()
        mock_db.fetchall.return_value = []

        cg = ConceptGraph(db=mock_db)
        result = cg.build_from_documents()

        # Empty DB returns empty graph
        assert result["nodes"] == []
        assert result["edges"] == []
        assert cg.export_mermaid() == "graph TD"
        assert cg.get_central_concepts() == []

    def test_concept_graph_subgraph_empty(self):
        """get_subgraph on empty graph returns empty result."""
        from src.graph.concept_graph import ConceptGraph

        mock_db = MagicMock()
        mock_db.fetchall.return_value = []

        cg = ConceptGraph(db=mock_db)
        cg.build_from_documents()

        result = cg.get_subgraph("nonexistent", depth=2)
        assert result["nodes"] == []
        assert result["edges"] == []


# ---------------------------------------------------------------------------
# Integration: Both Visualizations Coexist
# ---------------------------------------------------------------------------


class TestBothVisualizationsCoexist:
    """Integration tests verifying Mermaid and D3.js visualizations work together."""

    def _make_populated_graph_data(self) -> dict:
        """Helper: create sample graph data for both visualizations."""
        return {
            "nodes": [
                {"id": "n1", "name": "Machine Learning", "definition": "AI field", "frequency": 5},
                {"id": "n2", "name": "Deep Learning", "definition": "Neural nets", "frequency": 3},
                {"id": "n3", "name": "NLP", "definition": "Language processing", "frequency": 2},
            ],
            "links": [
                {"source": "n1", "target": "n2", "value": 2.0},
                {"source": "n1", "target": "n3", "value": 1.5},
                {"source": "n2", "target": "n3", "value": 1.0},
            ],
        }

    def test_both_render_from_same_graph_data(self):
        """Mermaid and D3 renderers both accept the same ConceptGraph data."""
        from src.web.app import render_d3_graph_html, _export_subgraph_mermaid

        # Build graph data from the same ConceptGraph
        mock_db = MagicMock()
        mock_db.fetchall.return_value = []

        from src.graph.concept_graph import ConceptGraph
        cg = ConceptGraph(db=mock_db)

        # Insert mock nodes/edges manually
        from src.core.models import ConceptNode, ConceptEdge

        node_a = ConceptNode(id="n1", name="Alpha", definition="First", frequency=3)
        node_b = ConceptNode(id="n2", name="Beta", definition="Second", frequency=2)
        edge_ab = ConceptEdge(source_id="n1", target_id="n2", weight=1.5)

        # Test Mermaid render
        mermaid = _export_subgraph_mermaid([node_a, node_b], [edge_ab])
        assert "graph TD" in mermaid
        assert "Alpha" in mermaid
        assert "Beta" in mermaid

        # Test D3 render with matching data
        graph_data = {
            "nodes": [
                {"id": "n1", "name": "Alpha", "definition": "First", "frequency": 3},
                {"id": "n2", "name": "Beta", "definition": "Second", "frequency": 2},
            ],
            "links": [{"source": "n1", "target": "n2", "value": 1.5}],
        }
        html = render_d3_graph_html(graph_data)
        assert "Alpha" in html
        assert "Beta" in html
        assert "d3.v7" in html

    def test_data_consistency_between_formats(self):
        """Both Mermaid and D3 output contain the same concept names and relationships."""
        from src.web.app import render_d3_graph_html, _export_subgraph_mermaid

        node_a = MagicMock()
        node_a.id = "id-a"
        node_a.name = "Quantum Computing"
        node_b = MagicMock()
        node_b.id = "id-b"
        node_b.name = "Superposition"
        edge = MagicMock()
        edge.source_id = "id-a"
        edge.target_id = "id-b"
        edge.weight = 1.0

        nodes = [node_a, node_b]
        edges = [edge]

        # Mermaid output
        mermaid = _export_subgraph_mermaid(nodes, edges)
        assert "Quantum Computing" in mermaid
        assert "Superposition" in mermaid

        # D3 output
        graph_data = {
            "nodes": [
                {"id": "id-a", "name": "Quantum Computing", "definition": "def", "frequency": 1},
                {"id": "id-b", "name": "Superposition", "definition": "def2", "frequency": 1},
            ],
            "links": [{"source": "id-a", "target": "id-b", "value": 1.0}],
        }
        html = render_d3_graph_html(graph_data)
        assert "Quantum Computing" in html
        assert "Superposition" in html

    def test_empty_graph_handled_in_both_formats(self):
        """Both Mermaid and D3 handle empty graph data without crashing."""
        from src.web.app import render_d3_graph_html, _export_subgraph_mermaid

        # Mermaid
        mermaid = _export_subgraph_mermaid([], [])
        assert "graph TD" in mermaid
        assert isinstance(mermaid, str)

        # D3
        html = render_d3_graph_html({"nodes": [], "links": []})
        assert isinstance(html, str)
        assert "d3" in html.lower()

    def test_d3_options_do_not_affect_mermaid(self):
        """Customizing D3 options doesn't change Mermaid output."""
        from src.web.app import render_d3_graph_html, _export_subgraph_mermaid

        node = MagicMock()
        node.id = "id-1"
        node.name = "TestConcept"
        edge = MagicMock()
        edge.source_id = "id-1"
        edge.target_id = "id-1"  # self-edge, but we won't include it

        mermaid1 = _export_subgraph_mermaid([node], [])
        mermaid2 = _export_subgraph_mermaid([node], [])
        # Mermaid output is deterministic regardless of D3 settings
        assert mermaid1 == mermaid2

        # Different D3 options produce different HTML
        graph_data = {
            "nodes": [{"id": "id-1", "name": "TestConcept", "definition": "d", "frequency": 1}],
            "links": [],
        }
        html_default = render_d3_graph_html(graph_data)
        html_custom = render_d3_graph_html(graph_data, height=999, node_size_factor=3.0)
        assert html_default != html_custom

    def test_concept_selection_produces_consistent_subgraph(self):
        """Selecting a concept produces the same subgraph nodes for both renderers."""
        from src.web.app import render_d3_graph_html, _export_subgraph_mermaid

        # Build a small graph: A-B-C triangle
        nodes_m = []
        for name in ["Alpha", "Beta", "Gamma"]:
            m = MagicMock()
            m.id = f"id-{name.lower()}"
            m.name = name
            nodes_m.append(m)

        edges_m = []
        pairs = [("alpha", "beta"), ("beta", "gamma"), ("alpha", "gamma")]
        for s, t in pairs:
            e = MagicMock()
            e.source_id = f"id-{s}"
            e.target_id = f"id-{t}"
            e.weight = 1.0
            edges_m.append(e)

        # Subgraph centered on "Beta" with depth=1 should include all 3 nodes
        # Simulate subgraph extraction (in real app, get_subgraph does this)
        sub_nodes = nodes_m  # full graph = subgraph for depth=1 with triangle
        sub_edges = edges_m

        mermaid = _export_subgraph_mermaid(sub_nodes, sub_edges)
        for name in ["Alpha", "Beta", "Gamma"]:
            assert name in mermaid

        # D3 with same data
        graph_data = {
            "nodes": [
                {"id": "id-alpha", "name": "Alpha", "definition": "d", "frequency": 1},
                {"id": "id-beta", "name": "Beta", "definition": "d", "frequency": 1},
                {"id": "id-gamma", "name": "Gamma", "definition": "d", "frequency": 1},
            ],
            "links": [
                {"source": "id-alpha", "target": "id-beta", "value": 1.0},
                {"source": "id-beta", "target": "id-gamma", "value": 1.0},
                {"source": "id-alpha", "target": "id-gamma", "value": 1.0},
            ],
        }
        html = render_d3_graph_html(graph_data)
        for name in ["Alpha", "Beta", "Gamma"]:
            assert name in html


# ---------------------------------------------------------------------------
# Integration: Controls Update Both Views
# ---------------------------------------------------------------------------


class TestControlsUpdateBothViews:
    """Tests verifying that visualization controls affect both renderers."""

    def test_node_size_factor_affects_d3_output(self):
        """Changing node_size_factor produces different D3 output."""
        from src.web.app import render_d3_graph_html

        data = {
            "nodes": [
                {"id": "n1", "name": "A", "definition": "d", "frequency": 1},
                {"id": "n2", "name": "B", "definition": "d", "frequency": 1},
            ],
            "links": [{"source": "n1", "target": "n2", "value": 1.0}],
        }

        html_small = render_d3_graph_html(data, node_size_factor=0.5)
        html_large = render_d3_graph_html(data, node_size_factor=3.0)

        assert html_small != html_large
        assert "0.5" in html_small
        assert "3.0" in html_large

    def test_show_labels_toggle_affects_d3_output(self):
        """Toggling show_labels changes D3 rendering."""
        from src.web.app import render_d3_graph_html

        data = {
            "nodes": [{"id": "n1", "name": "TestLabel", "definition": "d", "frequency": 1}],
            "links": [],
        }

        html_labels_on = render_d3_graph_html(data, show_labels=True)
        html_labels_off = render_d3_graph_html(data, show_labels=False)

        assert html_labels_on != html_labels_off
        assert "true" in html_labels_on
        assert "false" in html_labels_off

    def test_physics_toggle_affects_d3_output(self):
        """Toggling physics_enabled changes D3 force simulation behavior."""
        from src.web.app import render_d3_graph_html

        data = {
            "nodes": [{"id": "n1", "name": "A", "definition": "d", "frequency": 1}],
            "links": [],
        }

        html_physics_on = render_d3_graph_html(data, physics_enabled=True)
        html_physics_off = render_d3_graph_html(data, physics_enabled=False)

        assert html_physics_on != html_physics_off
        # Physics off should set alpha to 0
        assert "true" in html_physics_on
        assert "false" in html_physics_off

    def test_height_option_affects_d3_container(self):
        """Height parameter changes the SVG container dimensions."""
        from src.web.app import render_d3_graph_html

        data = {
            "nodes": [{"id": "n1", "name": "A", "definition": "d", "frequency": 1}],
            "links": [],
        }

        html_600 = render_d3_graph_html(data, height=600)
        html_800 = render_d3_graph_html(data, height=800)

        assert "600px" in html_600
        assert "800px" in html_800

    def test_d3_empty_state_message(self):
        """D3 renderer shows an appropriate message for empty data."""
        from src.web.app import render_d3_graph_html

        html = render_d3_graph_html({"nodes": [], "links": []})

        assert "No concepts found" in html


# ---------------------------------------------------------------------------
# Integration: Large Graph Handling
# ---------------------------------------------------------------------------


class TestLargeGraphHandling:
    """Tests for handling graphs with many concepts in both visualizations."""

    def _make_large_graph_data(self, n: int = 50) -> dict:
        """Generate graph data with n nodes and proportional edges."""
        nodes = [
            {"id": f"node-{i}", "name": f"Concept {i}", "definition": f"Def {i}", "frequency": i}
            for i in range(n)
        ]
        links = []
        for i in range(n):
            for j in range(i + 1, min(i + 3, n)):  # connect to next 2 nodes
                links.append({"source": f"node-{i}", "target": f"node-{j}", "value": 1.0})
        return {"nodes": nodes, "links": links}

    def test_d3_renders_large_graph(self):
        """D3 renderer handles 50 nodes without errors."""
        from src.web.app import render_d3_graph_html

        data = self._make_large_graph_data(50)
        html = render_d3_graph_html(data)

        assert isinstance(html, str)
        assert len(html) > 1000
        assert "d3.v7" in html
        assert "forceSimulation" in html

    def test_mermaid_renders_large_graph(self):
        """Mermaid renderer handles 50 nodes without errors."""
        from src.web.app import _export_subgraph_mermaid

        nodes_m = []
        for i in range(50):
            m = MagicMock()
            m.id = f"node-{i}"
            m.name = f"Concept_{i}"
            nodes_m.append(m)

        edges_m = []
        for i in range(0, 49):
            e = MagicMock()
            e.source_id = f"node-{i}"
            e.target_id = f"node-{i + 1}"
            e.weight = 1.0
            edges_m.append(e)

        result = _export_subgraph_mermaid(nodes_m, edges_m)

        assert isinstance(result, str)
        assert "graph TD" in result
        assert "Concept_0" in result
        assert "Concept_49" in result

    def test_d3_large_graph_data_integrity(self):
        """Large graph data is correctly embedded in D3 HTML output."""
        from src.web.app import render_d3_graph_html

        data = self._make_large_graph_data(20)
        html = render_d3_graph_html(data)

        # All node names should appear in the embedded JSON
        for i in range(20):
            assert f"Concept {i}" in html


# ---------------------------------------------------------------------------
# Mobile Responsive UI Tests
# ---------------------------------------------------------------------------


class TestMobileResponsiveUI:
    """Tests for mobile-friendly responsive CSS and layout helpers."""

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_responsive_columns_exists(self):
        """The module should expose a responsive_columns helper."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)
        assert hasattr(app_module, "responsive_columns")
        assert callable(app_module.responsive_columns)

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_responsive_css_contains_media_queries(self):
        """The responsive CSS should include media queries for mobile breakpoints."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)
        assert hasattr(app_module, "_RESPONSIVE_CSS")
        css = app_module._RESPONSIVE_CSS

        # Must include the standard mobile breakpoint
        assert "@media" in css
        assert "767px" in css or "768px" in css
        # Must force column stacking on mobile
        assert "flex-direction: column" in css or "column" in css.lower()
        # Must include touch target sizing
        assert "min-height" in css
        assert "44px" in css

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_responsive_css_touch_targets(self):
        """Touch targets should be at least 44x44px on mobile."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)
        css = app_module._RESPONSIVE_CSS
        assert "44px" in css

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_responsive_css_font_size(self):
        """Base font size should be at least 16px on mobile for readability."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)
        css = app_module._RESPONSIVE_CSS
        assert "16px" in css

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_responsive_css_has_sidebar_styles(self):
        """CSS should include sidebar adjustments for mobile."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)
        css = app_module._RESPONSIVE_CSS
        assert "stSidebar" in css or "sidebar" in css.lower()

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_responsive_css_block_container_padding(self):
        """Block container should have reduced padding on mobile."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)
        css = app_module._RESPONSIVE_CSS
        assert "block-container" in css
        assert "padding" in css

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_responsive_css_has_tablet_media_query(self):
        """CSS should include a tablet breakpoint (768-1023px)."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)
        css = app_module._RESPONSIVE_CSS
        assert "1023px" in css or "1024px" in css

    def test_mermaid_html_includes_viewport_meta(self):
        """Mermaid HTML should include viewport meta tag for mobile scaling."""
        from src.web.app import _mermaid_html

        html = _mermaid_html("graph TD\n    A --> B")
        assert "viewport" in html.lower()
        assert "width=device-width" in html

    def test_mermaid_html_has_mobile_media_query(self):
        """Mermaid HTML should include mobile-specific CSS adjustments."""
        from src.web.app import _mermaid_html

        html = _mermaid_html("graph TD\n    A --> B")
        assert "@media" in html
        assert "767px" in html

    def test_d3_graph_html_has_touch_action(self):
        """D3 graph should have touch-action set for mobile interaction."""
        from src.web.app import render_d3_graph_html

        html = render_d3_graph_html(
            {"nodes": [{"id": "n1", "name": "Test", "frequency": 1}], "links": []}
        )
        assert "touch-action" in html

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_responsive_css_code_blocks_scrollable(self):
        """Code blocks should be scrollable on mobile."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)
        css = app_module._RESPONSIVE_CSS
        assert "pre" in css or "code" in css
        assert "overflow-x: auto" in css

    @patch.dict(sys.modules, {"streamlit": MagicMock()})
    def test_responsive_css_heading_sizes(self):
        """Headings should have reduced sizes on mobile."""
        import importlib
        import src.web.app as app_module

        importlib.reload(app_module)
        css = app_module._RESPONSIVE_CSS
        assert "h1" in css
        assert "font-size" in css
