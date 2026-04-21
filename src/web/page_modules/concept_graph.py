"""Concept Graph page for the Research Library Web UI.

Visualizes concept relationships with Mermaid diagrams.
"""

from __future__ import annotations

import html as html_module

import streamlit as st

from src.web.utils import (
    get_concept_graph,
    responsive_columns,
)


def _sanitize_label(name: str) -> str:
    """Sanitize a concept name for Mermaid label identifiers."""
    result: list[str] = []
    for ch in name:
        if ch.isalnum() or ch == "_":
            result.append(ch)
        else:
            result.append("_")
    label = "".join(result)
    if label and label[0].isdigit():
        label = "_" + label
    return label or "node"


def _export_subgraph_mermaid(nodes: list, edges: list) -> str:
    """Export nodes/edges as a Mermaid flowchart string."""
    lines = ["graph TD"]

    if not nodes:
        return "\n".join(lines)

    labels: dict[str, str] = {}
    for node in nodes:
        safe = _sanitize_label(node.name)
        labels[node.id] = safe
        lines.append(f'    {safe}["{node.name}"]')

    for edge in edges:
        src = labels.get(edge.source_id)
        tgt = labels.get(edge.target_id)
        if src and tgt:
            if edge.weight != 1.0:
                lines.append(f'    {src} -- "{edge.weight:.1f}" --> {tgt}')
            else:
                lines.append(f"    {src} --- {tgt}")

    return "\n".join(lines)


def _mermaid_html(mermaid_src: str) -> str:
    """Wrap a Mermaid graph definition in a self-contained HTML page."""
    escaped = html_module.escape(mermaid_src)
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
<style>
  body {{ margin: 0; padding: 1rem; font-family: sans-serif; }}
  .mermaid {{ max-width: 100%; overflow-x: auto; }}
  @media screen and (max-width: 767px) {{
    body {{ padding: 0.5rem; font-size: 14px; }}
    .mermaid {{ min-width: 300px; }}
  }}
</style>
</head>
<body>
<pre class="mermaid">{escaped}</pre>
<script>mermaid.initialize({{startOnLoad:true, theme:"default"}});</script>
</body>
</html>"""


def render():
    """Render the concept graph page."""
    st.title("🕸️ Concept Graph")
    st.markdown("---")

    graph = get_concept_graph()
    graph_data = graph.get_graph()
    total_nodes = len(graph_data["nodes"])
    total_edges = len(graph_data["edges"])

    # Graph statistics
    st.subheader("📊 Graph Statistics")
    stat1, stat2, stat3 = responsive_columns([1, 1, 1])
    stat1.metric("🔵 Total Concepts", total_nodes)
    stat2.metric("🔗 Total Edges", total_edges)
    stat3.metric("📈 Avg. Connections", f"{(2 * total_edges / total_nodes):.1f}" if total_nodes else "0")

    st.markdown("---")

    # Controls
    st.subheader("🎛️ Controls")

    concept_names = [node.name for node in graph_data["nodes"]]

    col_focus, col_depth = responsive_columns([2, 1])
    with col_focus:
        selected_concept = st.selectbox(
            "Focus concept",
            options=["(None — show full graph)"] + concept_names,
            index=0,
        )
    with col_depth:
        depth = st.slider("Subgraph depth", min_value=0, max_value=3, value=1,
                          help="0 = center node only, 1 = direct neighbors, etc.")

    show_full = st.button("🔄 Show full graph")

    st.markdown("---")

    # Determine which subgraph to render
    if show_full or selected_concept == "(None — show full graph)":
        sub_data = graph_data
        display_label = "Full Concept Graph"
    else:
        sub_data = graph.get_subgraph(selected_concept, depth=depth)
        display_label = f"Subgraph: {selected_concept} (depth={depth})"

    sub_nodes = sub_data["nodes"]
    sub_edges = sub_data["edges"]

    # Central concepts
    central = graph.get_central_concepts(top_k=5)
    if central:
        with st.expander("🏆 Top Central Concepts", expanded=False):
            for i, node in enumerate(central, 1):
                conn_count = sum(
                    1 for e in graph_data["edges"]
                    if e.source_id == node.id or e.target_id == node.id
                )
                st.markdown(
                    f"{i}. **{node.name}** — {conn_count} connections"
                    + (f" · *{node.definition}*" if node.definition else "")
                )

    # Render the Mermaid diagram
    if not sub_nodes:
        st.info("No concepts in the database yet. Index documents with concept extraction enabled to populate the graph.")
    else:
        st.subheader(display_label)
        st.caption(f"{len(sub_nodes)} concepts · {len(sub_edges)} relationships")

        mermaid_src = _export_subgraph_mermaid(sub_nodes, sub_edges)

        st.components.v1.html(
            _mermaid_html(mermaid_src),
            height=max(400, min(len(sub_nodes) * 30, 900)),
            scrolling=True,
        )
