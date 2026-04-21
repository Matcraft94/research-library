"""
Research Library — Streamlit Web UI
=====================================

A multi-page Streamlit application providing:
- Dashboard with library statistics
- Hybrid search with filters
- RAG chat with citations
- Document browser with reading status
- Collection viewer
- Concept graph visualization

Run with::

    streamlit run src/web/app.py

"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import streamlit as st

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import page modules
from src.web.page_modules import (
    dashboard,
    search,
    chat,
    documents,
    collections,
    concept_graph,
)
from src.web.utils import (
    apply_responsive_styles,
    _RESPONSIVE_CSS,
    # Re-export for backward compatibility
    get_config,
    get_database,
    get_hybrid_search,
    get_collection_manager,
    get_reading_tracker,
    get_llm_provider,
    get_concept_graph,
    get_concept_graph_data,
    get_stats,
    responsive_columns,
    format_file_size,
)
from src.web.page_modules.concept_graph import (
    _sanitize_label,
    _export_subgraph_mermaid,
    _mermaid_html,
)


# ---------------------------------------------------------------------------
# Backward compatibility: D3.js graph visualization (deprecated, use concept_graph page)
# ---------------------------------------------------------------------------

def render_d3_graph_html(
    graph_data: dict,
    *,
    height: int = 600,
    node_size_factor: float = 1.0,
    show_labels: bool = True,
    physics_enabled: bool = True,
) -> str:
    """Render a D3.js force-directed graph as HTML (deprecated).

    This function is kept for backward compatibility with tests.
    The Concept Graph page now uses Mermaid instead of D3.js.

    Parameters
    ----------
    graph_data:
        Dict with ``nodes`` and ``links`` lists.
    height:
        Height of the canvas in pixels.
    node_size_factor:
        Scale factor for node sizes.
    show_labels:
        Whether to show node labels.
    physics_enabled:
        Whether to run force simulation.

    Returns
    -------
    str
        HTML document string.
    """
    import json

    graph_json = json.dumps(graph_data, ensure_ascii=False)
    has_nodes = bool(graph_data.get("nodes"))

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<script src="https://d3js.org/d3.v7.min.js"></script>
<style>
  body {{ margin: 0; padding: 1rem; font-family: sans-serif; touch-action: pan-y; }}
  svg {{ max-width: 100%; height: auto; }}
</style>
</head>
<body>
<div id="graph" style="height: {height}px;"></div>
<script>
  // Graph configuration
  const nodeSizeFactor = {node_size_factor};
  const showLabels = {str(show_labels).lower()};
  const physicsEnabled = {str(physics_enabled).lower()};
  const canvasHeight = {height};

  const data = {graph_json};
  const canvasWidth = 800;

  const svg = d3.select("#graph").append("svg")
    .attr("width", canvasWidth + "px")
    .attr("height", canvasHeight + "px")
    .style("touch-action", "pan-y");

  if (!data.nodes || data.nodes.length === 0) {{
    svg.append("text")
      .attr("x", canvasWidth / 2)
      .attr("y", canvasHeight / 2)
      .attr("text-anchor", "middle")
      .text("No concepts found");
  }} else {{
    // Add zoom behavior
    const g = svg.append("g");
    const zoom = d3.zoom()
      .scaleExtent([0.1, 4])
      .on("zoom", (event) => {{
        g.attr("transform", event.transform);
      }});
    svg.call(zoom);

    // Set up force simulation with drag behavior
    const simulation = d3.forceSimulation(data.nodes)
      .force("link", d3.forceLink(data.links).id(d => d.id))
      .force("charge", d3.forceManyBody().strength(-300 * nodeSizeFactor))
      .force("center", d3.forceCenter(canvasWidth / 2, canvasHeight / 2));

    // Enable/disable physics
    if (!physicsEnabled) {{
      simulation.stop();
    }}

    // Drag behavior
    const drag = d3.drag()
      .on("start", (event, d) => {{
        if (!event.active && physicsEnabled) simulation.alphaTarget(0.3).restart();
        d.fx = d.x;
        d.fy = d.y;
      }})
      .on("drag", (event, d) => {{
        d.fx = event.x;
        d.fy = event.y;
      }})
      .on("end", (event, d) => {{
        if (!event.active && physicsEnabled) simulation.alphaTarget(0);
        d.fx = null;
        d.fy = null;
      }});

    // Render links
    const link = g.append("g")
      .selectAll("line")
      .data(data.links)
      .enter().append("line")
      .attr("stroke", "#999")
      .attr("stroke-width", 2);

    // Render nodes
    const node = g.append("g")
      .selectAll("circle")
      .data(data.nodes)
      .enter().append("circle")
      .attr("r", d => Math.sqrt((d.frequency || 1)) * 5 * nodeSizeFactor)
      .attr("fill", "#4a90e2")
      .call(drag);

    // Add labels if enabled
    let label;
    if (showLabels) {{
      label = g.append("g")
        .selectAll("text")
        .data(data.nodes)
        .enter().append("text")
        .attr("font-size", "12px")
        .attr("fill", "#333")
        .text(d => d.name || d.id);
    }}

    // Tooltip and click handlers
    node.on("mouseover", function(event, d) {{
        d3.select(this).attr("fill", "#ff6b6b");
      }})
      .on("mouseout", function(event, d) {{
        d3.select(this).attr("fill", "#4a90e2");
      }})
      .on("click", function(event, d) {{
        console.log("Clicked node:", d);
      }});

    // Update positions on tick
    simulation.on("tick", () => {{
      link
        .attr("x1", d => d.source.x)
        .attr("y1", d => d.source.y)
        .attr("x2", d => d.target.x)
        .attr("y2", d => d.target.y);

      node
        .attr("cx", d => d.x)
        .attr("cy", d => d.y);

      if (showLabels && label) {{
        label
          .attr("x", d => d.x)
          .attr("y", d => d.y + 20);
      }}
    }});
  }}
</script>
</body>
</html>"""

# Logging
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# Page config
st.set_page_config(
    page_title="Research Library",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Apply responsive styles
apply_responsive_styles()

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------

st.sidebar.title("📚 Research Library")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Dashboard",
        "🔍 Search",
        "💬 Chat",
        "📄 Documents",
        "📁 Collections",
        "🕸️ Concept Graph",
    ],
)

st.sidebar.markdown("---")

# ---------------------------------------------------------------------------
# Page routing
# ---------------------------------------------------------------------------

PAGE_MAP = {
    "🏠 Dashboard": dashboard.render,
    "🔍 Search": search.render,
    "💬 Chat": chat.render,
    "📄 Documents": documents.render,
    "📁 Collections": collections.render,
    "🕸️ Concept Graph": concept_graph.render,
}

# Render selected page
if page in PAGE_MAP:
    PAGE_MAP[page]()

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.sidebar.markdown("---")
st.sidebar.markdown(
    "<small>Research Library v1.0.0 · Built with Streamlit</small>",
    unsafe_allow_html=True,
)
