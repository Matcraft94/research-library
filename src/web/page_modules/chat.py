"""Chat (RAG) page for the Research Library Web UI.

Provides conversational interface with document retrieval.
"""

from __future__ import annotations

import asyncio
import logging

import streamlit as st

from src.web.utils import (
    get_database,
    responsive_columns,
)
from src.search.rag_pipeline import RAGPipeline

logger = logging.getLogger(__name__)


def render():
    """Render the chat page."""
    st.title("💬 Chat with your Library")
    st.markdown("---")

    # Initialize chat history and RAG pipeline in session state
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "rag_pipeline" not in st.session_state:
        db = get_database()
        st.session_state.rag_pipeline = RAGPipeline(db)

    # Display chat history
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-message-user"><b>You:</b> {msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-message-assistant"><b>Assistant:</b> {msg["content"]}</div>', unsafe_allow_html=True)
            if msg.get("sources"):
                with st.expander("Sources"):
                    for src in msg["sources"]:
                        st.markdown(f"- **[{src.get('number', '?')}] {src.get('title', 'Unknown')}** (p. {src.get('page', '?')})")

    # Input
    user_input = st.chat_input("Ask a question about your documents...")

    if user_input:
        # Show user message
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        st.markdown(f'<div class="chat-message-user"><b>You:</b> {user_input}</div>', unsafe_allow_html=True)

        with st.spinner("Thinking..."):
            pipeline = st.session_state.rag_pipeline

            try:
                response = asyncio.run(
                    pipeline.chat(user_input, mode="hybrid", temperature=0.3)
                )
                answer = response.answer
                sources = [
                    {
                        "number": src.number,
                        "title": src.title,
                        "page": src.page,
                    }
                    for src in response.sources
                ]
            except Exception as e:
                logger.error(f"RAG chat failed: {e}")
                answer = f"Sorry, I encountered an error: {e}"
                sources = []

            # Show assistant response
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
            })
            st.markdown(f'<div class="chat-message-assistant"><b>Assistant:</b> {answer}</div>', unsafe_allow_html=True)

            if sources:
                with st.expander("Sources"):
                    for src in sources:
                        st.markdown(f"- **[{src['number']}] {src['title']}** (p. {src['page'] or '?'})")

    # Clear chat button
    if st.session_state.chat_history and st.button("Clear Chat"):
        st.session_state.chat_history = []
        if "rag_pipeline" in st.session_state:
            st.session_state.rag_pipeline.clear_history()
        st.rerun()
