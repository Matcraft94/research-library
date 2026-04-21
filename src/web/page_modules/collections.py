"""Collections page for the Research Library Web UI.

Display virtual shelves/collections of documents.
"""

from __future__ import annotations

import streamlit as st

from src.web.utils import get_collection_manager


def render():
    """Render the collections page."""
    st.title("📁 Collections")
    st.markdown("---")

    cm = get_collection_manager()
    collections = cm.list_all()

    if collections:
        for coll in collections:
            with st.expander(f"📁 {coll.name}"):
                if coll.description:
                    st.markdown(f"*{coll.description}*")

                docs = cm.list_documents(coll.id)
                st.markdown(f"**{len(docs)} documents**")

                for doc in docs:
                    st.markdown(f"- {doc.title or doc.file_path}")
    else:
        st.info("No collections yet. Create one with `rl collection create <name>`")
