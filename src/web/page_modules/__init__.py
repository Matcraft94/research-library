"""Web pages for the Research Library Streamlit UI."""

from src.web.page_modules import dashboard
from src.web.page_modules import search
from src.web.page_modules import chat
from src.web.page_modules import documents
from src.web.page_modules import collections
from src.web.page_modules import concept_graph

__all__ = [
    "dashboard",
    "search",
    "chat",
    "documents",
    "collections",
    "concept_graph",
]
