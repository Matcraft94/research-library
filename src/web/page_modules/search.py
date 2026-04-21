"""Search page for the Research Library Web UI.

Provides hybrid search with filters for documents.
"""

from __future__ import annotations

import streamlit as st

from src.web.utils import (
    get_hybrid_search,
    responsive_columns,
)


def render():
    """Render the search page."""
    st.title("🔍 Search")
    st.markdown("---")

    search_col1, search_col2 = responsive_columns([3, 1])

    with search_col1:
        query = st.text_input("Search query", placeholder="Enter keywords...", label_visibility="collapsed")

    with search_col2:
        search_mode = st.selectbox(
            "Mode",
            ["hybrid", "fts", "vector", "document"],
            index=0,
        )

    # Filters
    with st.expander("Filters"):
        col1, col2 = responsive_columns([1, 1])
        with col1:
            status_filter = st.selectbox(
                "Reading status",
                ["Any", "unread", "reading", "read"],
                index=0,
            )
        with col2:
            top_k = st.slider("Results", min_value=1, max_value=50, value=10)

    if query:
        with st.spinner("Searching..."):
            engine = get_hybrid_search()
            status = None if status_filter == "Any" else status_filter
            results = engine.search(query, mode=search_mode, top_k=top_k, status_filter=status)

        if results:
            st.success(f"Found {len(results)} results")
            for i, r in enumerate(results, 1):
                with st.container():
                    st.markdown(f"**{i}. {r.document_title or 'Untitled'}**")
                    col_a, col_b = responsive_columns([4, 1])
                    with col_a:
                        st.markdown(f"```\n{r.content[:200]}...\n```")
                    with col_b:
                        st.markdown(f"**Score:** `{r.score:.4f}`")
                        if hasattr(r, 'page') and r.page:
                            st.markdown(f"**Page:** {r.page}")
                        if hasattr(r, 'document_id') and r.document_id:
                            st.markdown(f"**Doc ID:** `{r.document_id}`")
                    st.markdown("---")
        else:
            st.info("No results found.")
