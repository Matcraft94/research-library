"""Documents page for the Research Library Web UI.

Browse and filter documents with reading status management.
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.web.utils import (
    get_database,
    get_reading_tracker,
    format_file_size,
    responsive_columns,
)


def render():
    """Render the documents page."""
    st.title("📄 Documents")
    st.markdown("---")

    # Filters
    col1, col2, col3 = responsive_columns([1, 1, 1])
    with col1:
        status_filter = st.selectbox(
            "Filter by status",
            ["All", "unread", "reading", "read"],
            index=0,
        )
    with col2:
        sort_by = st.selectbox(
            "Sort by",
            ["Newest", "Title", "Year"],
            index=0,
        )
    with col3:
        search_term = st.text_input("Search titles", placeholder="Filter...")

    db = get_database()
    tracker = get_reading_tracker()

    # Build query
    query = "SELECT id, file_path, title, authors, year, tags, page_count, file_size, indexed_at FROM documents WHERE 1=1"
    params = []

    if status_filter != "All":
        query = """
            SELECT d.id, d.file_path, d.title, d.authors, d.year, d.tags, d.page_count, d.file_size, d.indexed_at
            FROM documents d
            JOIN reading_status rs ON d.id = rs.document_id
            WHERE rs.status = ?
        """
        params = [status_filter]

    if search_term:
        query += " AND (title LIKE ? OR tags LIKE ?)"
        params.extend([f"%{search_term}%", f"%{search_term}%"])

    if sort_by == "Newest":
        query += " ORDER BY indexed_at DESC"
    elif sort_by == "Title":
        query += " ORDER BY COALESCE(title, file_path) ASC"
    elif sort_by == "Year":
        query += " ORDER BY COALESCE(year, 0) DESC"

    with db.connection() as conn:
        cursor = conn.execute(query, params)
        docs = cursor.fetchall()

    st.subheader(f"Showing {len(docs)} documents")

    for doc in docs:
        doc_id, file_path, title, authors, year, tags, page_count, file_size, indexed_at = doc
        display_title = title or Path(file_path).name

        with st.container():
            col_a, col_b = responsive_columns([4, 1])
            with col_a:
                st.markdown(f"**{display_title}**")
                meta_parts = []
                if year:
                    meta_parts.append(f"📅 {year}")
                if page_count:
                    meta_parts.append(f"📄 {page_count} pages")
                if file_size:
                    meta_parts.append(f"💾 {format_file_size(file_size)}")
                if authors and authors != '[]':
                    try:
                        author_list = json.loads(authors)
                        if author_list:
                            meta_parts.append(f"✍️ {', '.join(author_list[:2])}")
                    except json.JSONDecodeError:
                        pass

                st.markdown(f"<span style='color:gray;'>{' · '.join(meta_parts)}</span>", unsafe_allow_html=True)

                if tags and tags != '[]':
                    try:
                        tag_list = json.loads(tags)
                        st.markdown(" ".join([f"`{tag}`" for tag in tag_list[:5]]))
                    except json.JSONDecodeError:
                        pass

            with col_b:
                # Reading status
                status_info = tracker.get_status(doc_id)
                if status_info:
                    current_status = status_info.get("status", "unread")
                else:
                    current_status = "unread"

                status_color = {"unread": "⚪", "reading": "🟡", "read": "🟢"}
                st.markdown(f"**{status_color.get(current_status, '⚪')} {current_status.capitalize()}**")

                # Quick actions
                new_status = st.selectbox(
                    "Update",
                    ["unread", "reading", "read"],
                    index=["unread", "reading", "read"].index(current_status),
                    key=f"status_{doc_id}",
                )
                if new_status != current_status:
                    tracker.update_status(doc_id, new_status)
                    st.success(f"Marked as {new_status}")
                    st.rerun()

            st.markdown("---")
