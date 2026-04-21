"""Dashboard page for the Research Library Web UI.

Shows library statistics, reading status, and recent documents.
"""

from __future__ import annotations

import streamlit as st

from src.web.utils import (
    get_stats,
    responsive_columns,
)


def render():
    """Render the dashboard page."""
    st.title("🏠 Dashboard")
    st.markdown("---")

    stats = get_stats()

    # KPI cards — stack on mobile via responsive_columns
    col1, col2, col3, col4 = responsive_columns([1, 1, 1, 1])
    col1.metric("📄 Documents", stats["total_docs"])
    col2.metric("🧩 Chunks", stats["total_chunks"])
    col3.metric("💬 Quotes", stats["total_quotes"])
    col4.metric("📁 Collections", stats["total_collections"])

    st.markdown("---")

    # Reading status chart
    if stats["reading_counts"]:
        st.subheader("📊 Reading Status")
        reading_data = {
            "unread": stats["reading_counts"].get("unread", 0),
            "reading": stats["reading_counts"].get("reading", 0),
            "read": stats["reading_counts"].get("read", 0),
        }
        st.bar_chart(reading_data)

    # Top tags
    if stats["top_tags"]:
        st.subheader("🏷️ Top Tags")
        tag_df = {tag: count for tag, count in stats["top_tags"]}
        st.bar_chart(tag_df)

    # Recent documents
    if stats["recent_docs"]:
        st.subheader("🕒 Recently Indexed")
        for doc_id, title, indexed_at in stats["recent_docs"]:
            display_title = title or "Untitled"
            st.markdown(
                f"- **{display_title}**<br>"
                f"<span style='color:gray; font-size:0.85em;'>ID: `{doc_id}` · {indexed_at[:10]}</span>",
                unsafe_allow_html=True,
            )
