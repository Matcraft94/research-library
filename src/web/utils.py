"""Shared utilities for the Research Library Web UI.

Provides common helpers used across web pages:
- Responsive column layouts
- Cached resource getters (database, search, LLM, etc.)
- CSS styling and mobile detection
- Formatting utilities
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import streamlit as st

# Ensure project root is on path
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
import sys
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Imports from research-library codebase
from src.core.config import load_config
from src.core.database import Database
from src.core.models import ReadingState
from src.search.hybrid_search import HybridSearch
from src.search.rag_pipeline import RAGPipeline
from src.core.collections import CollectionManager
from src.core.reading_tracker import ReadingTracker
from src.core.llm.registry import get_provider
from src.graph.concept_graph import ConceptGraph

# Logger
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Mobile detection JavaScript
# ---------------------------------------------------------------------------
_MOBILE_DETECT_JS = """
<script>
(function() {
    const mobile = window.innerWidth < 768;
    document.documentElement.setAttribute('data-viewport', mobile ? 'mobile' : 'desktop');
})();
</script>
"""

# ---------------------------------------------------------------------------
# Responsive CSS
# ---------------------------------------------------------------------------
_RESPONSIVE_CSS = """
<style>
/* Base (desktop) styles */
.st-emotion-cache-1v0mbdj { width: 100%; }

.search-result {
    padding: 1rem;
    border-radius: 0.5rem;
    background-color: #f8f9fa;
    margin-bottom: 0.5rem;
    border-left: 4px solid #4a90e2;
}

.chat-message-user {
    background-color: #e3f2fd;
    padding: 1rem;
    border-radius: 0.5rem;
    margin-bottom: 0.5rem;
}

.chat-message-assistant {
    background-color: #f5f5f5;
    padding: 1rem;
    border-radius: 0.5rem;
    margin-bottom: 0.5rem;
}

/* Mobile responsive (< 768px) */
@media screen and (max-width: 767px) {
    div[data-testid="column"] {
        width: 100% !important;
        flex: 1 1 100% !important;
        max-width: 100% !important;
        min-width: 100% !important;
    }

    div[data-testid="columns"] {
        flex-direction: column !important;
        gap: 0.5rem !important;
    }

    section[data-testid="stSidebar"] {
        width: 280px !important;
        min-width: 280px !important;
    }

    html, body, .stApp {
        font-size: 16px !important;
    }

    button, .stButton > button, .stSelectbox label + div > div,
    .stTextInput label + div > div > input, .stSlider label + div > div > div,
    [data-testid="stBaseButton"], .stChatInput textarea, .st-expanderHeader {
        min-height: 44px !important;
        padding-top: 8px !important;
        padding-bottom: 8px !important;
    }

    .stRadio label {
        padding: 10px 12px !important;
        min-height: 44px !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.5rem !important;
    }

    .search-result {
        padding: 0.75rem;
        font-size: 0.95rem;
        word-break: break-word;
    }

    .chat-message-user, .chat-message-assistant {
        padding: 0.75rem;
        font-size: 0.95rem;
    }

    .streamlit-expanderHeader {
        min-height: 48px !important;
        font-size: 1rem !important;
    }

    .stDataFrame, table {
        overflow-x: auto !important;
        -webkit-overflow-scrolling: touch;
    }

    .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
        padding-top: 2rem !important;
        max-width: 100% !important;
    }

    pre, code {
        overflow-x: auto !important;
        white-space: pre-wrap !important;
        word-break: break-word;
    }

    h1 { font-size: 1.6rem !important; }
    h2, h3 { font-size: 1.2rem !important; }

    .stSelectbox div[data-baseweb="select"] {
        min-height: 44px !important;
    }

    .stTabs [role="tablist"] {
        overflow-x: auto !important;
        -webkit-overflow-scrolling: touch;
    }
}

/* Large mobile / small tablet (768–1024px) */
@media screen and (min-width: 768px) and (max-width: 1023px) {
    div[data-testid="column"] {
        min-width: 45% !important;
    }

    .block-container {
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
    }
}
</style>
"""


def apply_responsive_styles():
    """Apply mobile detection JS and responsive CSS."""
    st.markdown(_MOBILE_DETECT_JS, unsafe_allow_html=True)
    st.markdown(_RESPONSIVE_CSS, unsafe_allow_html=True)
    
    # Detect mobile on Python side
    _is_mobile = st.query_params.get("viewport") == "mobile"
    if "is_mobile" not in st.session_state:
        st.session_state.is_mobile = False
    if _is_mobile != st.session_state.is_mobile:
        st.session_state.is_mobile = _is_mobile


def responsive_columns(spec: list[float | int], *, gap: str = "small") -> list:
    """Return columns that stack on mobile.

    On desktop, behaves like ``st.columns(spec)``. On mobile the CSS
    forces columns to stack vertically.

    Parameters
    ----------
    spec:
        Column width ratios, e.g. ``[3, 1]`` or ``[1, 2, 1]``.
    gap:
        Gap size passed to ``st.columns``.

    Returns
    -------
    list
        Streamlit column objects.
    """
    return st.columns(spec, gap=gap)


# ---------------------------------------------------------------------------
# Cached resource getters
# ---------------------------------------------------------------------------

@st.cache_resource
def get_config():
    """Load config.toml once and cache."""
    return load_config()


@st.cache_resource
def get_database():
    """Open DB and initialise schema once."""
    cfg = get_config()
    db_path = cfg.database.path
    db = Database(db_path)
    db.initialize()
    return db


@st.cache_resource
def get_hybrid_search():
    """Create HybridSearch engine once."""
    db = get_database()
    return HybridSearch(db)


@st.cache_resource
def get_collection_manager():
    """Create CollectionManager once."""
    db = get_database()
    return CollectionManager(db)


@st.cache_resource
def get_reading_tracker():
    """Create ReadingTracker once."""
    db = get_database()
    return ReadingTracker(db)


@st.cache_resource
def get_llm_provider():
    """Instantiate the configured LLM provider once."""
    cfg = get_config()
    llm_cfg = cfg.llm
    if llm_cfg:
        return get_provider(llm_cfg.model_dump())
    return None


@st.cache_resource
def get_concept_graph():
    """Create ConceptGraph and build from all documents."""
    db = get_database()
    graph = ConceptGraph(db=db)
    graph.build_from_documents()
    return graph


def get_concept_graph_data() -> dict:
    """Fetch concept graph data formatted for D3.js.

    Returns
    -------
    dict
        Graph data with ``nodes`` and ``links``, or empty structure.
    """
    try:
        cg = get_concept_graph()
        raw = cg.export_d3_json()
        return json.loads(raw)
    except Exception as exc:
        logger.warning("Failed to load concept graph: %s", exc)
        return {"nodes": [], "links": []}


# ---------------------------------------------------------------------------
# Stats helper
# ---------------------------------------------------------------------------

def get_stats():
    """Fetch aggregate statistics from the database."""
    import json
    db = get_database()
    with db.connection() as conn:
        total_docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        total_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        total_quotes = conn.execute("SELECT COUNT(*) FROM quotes").fetchone()[0]
        total_collections = conn.execute("SELECT COUNT(*) FROM collections").fetchone()[0]

        # Reading stats
        cursor = conn.execute(
            """
            SELECT COALESCE(rs.status, 'unread') as status, COUNT(*) as cnt
            FROM documents d
            LEFT JOIN reading_status rs ON d.id = rs.document_id
            GROUP BY status
            """
        )
        reading_counts = {row[0]: row[1] for row in cursor.fetchall()}

        # Recent documents
        cursor = conn.execute(
            """
            SELECT id, title, indexed_at FROM documents
            ORDER BY indexed_at DESC
            LIMIT 10
            """
        )
        recent_docs = cursor.fetchall()

        # Top tags
        cursor = conn.execute("SELECT tags FROM documents WHERE tags != '[]'")
        tag_counts: dict[str, int] = {}
        for row in cursor.fetchall():
            tags = json.loads(row[0])
            for tag in tags:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
        top_tags = sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)[:10]

    return {
        "total_docs": total_docs,
        "total_chunks": total_chunks,
        "total_quotes": total_quotes,
        "total_collections": total_collections,
        "reading_counts": reading_counts,
        "recent_docs": recent_docs,
        "top_tags": top_tags,
    }


# ---------------------------------------------------------------------------
# Formatting utilities
# ---------------------------------------------------------------------------

def format_file_size(size_bytes: int) -> str:
    """Format bytes as human-readable string.

    Parameters
    ----------
    size_bytes:
        Size in bytes.

    Returns
    -------
    str
        Formatted string like "1.5 MB".
    """
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 ** 2:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024 ** 3:
        return f"{size_bytes / (1024 ** 2):.1f} MB"
    else:
        return f"{size_bytes / (1024 ** 3):.1f} GB"


def _sanitize_label(name: str) -> str:
    """Sanitize a concept name for Mermaid safe_id.

    Replaces spaces and special characters to create valid Mermaid IDs.
    """
    safe = name.replace(" ", "_").replace("-", "_").replace(".", "_")
    safe = "".join(c for c in safe if c.isalnum() or c == "_")
    return safe.lower()[:30]
