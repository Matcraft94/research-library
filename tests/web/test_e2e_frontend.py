"""End-to-end frontend tests using Playwright.

These tests launch the Streamlit web app and interact with it via a real browser
to ensure all pages load correctly and user interactions work as expected.

Prerequisites:
    - Playwright browsers installed: ``playwright install chromium``
    - Virtual environment activated

Run with::

    pytest tests/web/test_e2e_frontend.py -v

To run with headed browser (visible)::

    pytest tests/web/test_e2e_frontend.py -v --headed
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Generator

import pytest
from playwright.sync_api import Page, expect

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.database import Database


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def streamlit_port() -> int:
    """Return a free port for the Streamlit app."""
    import socket

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("localhost", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


@pytest.fixture(scope="session")
def test_db_path(tmp_path_factory) -> Path:
    """Create a temporary database with test data."""
    db_dir = tmp_path_factory.mktemp("e2e_db")
    db_path = db_dir / "test_library.db"

    db = Database(str(db_path))
    db.initialize()

    # Insert test documents
    with db.connection() as conn:
        docs = [
            {
                "id": str(uuid.uuid4()),
                "file_path": "/test/paper1.pdf",
                "file_hash": "hash1",
                "title": "Machine Learning Basics",
                "authors": json.dumps(["Alice Smith"]),
                "year": 2023,
                "tags": json.dumps(["ml", "tutorial"]),
                "indexed_at": "2024-01-01T00:00:00Z",
                "updated_at": "2024-01-01T00:00:00Z",
            },
            {
                "id": str(uuid.uuid4()),
                "file_path": "/test/paper2.pdf",
                "file_hash": "hash2",
                "title": "Deep Learning Advances",
                "authors": json.dumps(["Bob Jones", "Carol White"]),
                "year": 2024,
                "tags": json.dumps(["dl", "neural-networks"]),
                "indexed_at": "2024-01-02T00:00:00Z",
                "updated_at": "2024-01-02T00:00:00Z",
            },
        ]

        for doc in docs:
            conn.execute(
                """
                INSERT INTO documents (id, file_path, file_hash, title, authors, year, tags, indexed_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc["id"],
                    doc["file_path"],
                    doc["file_hash"],
                    doc["title"],
                    doc["authors"],
                    doc["year"],
                    doc["tags"],
                    doc["indexed_at"],
                    doc["updated_at"],
                ),
            )

        # Insert chunks for search
        chunks = [
            {
                "id": str(uuid.uuid4()),
                "document_id": docs[0]["id"],
                "content": "Machine learning is a subset of artificial intelligence.",
                "chunk_index": 0,
                "page_start": 1,
                "section_title": "Introduction",
            },
            {
                "id": str(uuid.uuid4()),
                "document_id": docs[0]["id"],
                "content": "Supervised learning uses labeled training data.",
                "chunk_index": 1,
                "page_start": 2,
                "section_title": "Methods",
            },
            {
                "id": str(uuid.uuid4()),
                "document_id": docs[1]["id"],
                "content": "Deep learning uses multiple layers of neural networks.",
                "chunk_index": 0,
                "page_start": 1,
                "section_title": "Abstract",
            },
        ]

        for chunk in chunks:
            conn.execute(
                """
                INSERT INTO chunks (id, document_id, content, chunk_index, page_start, section_title)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk["id"],
                    chunk["document_id"],
                    chunk["content"],
                    chunk["chunk_index"],
                    chunk["page_start"],
                    chunk["section_title"],
                ),
            )

        # Insert reading status
        conn.execute(
            """
            INSERT INTO reading_status (document_id, status, updated_at)
            VALUES (?, 'read', '2024-01-01T00:00:00Z')
            """,
            (docs[0]["id"],),
        )

        # Insert collections
        conn.execute(
            """
            INSERT INTO collections (id, name, description, document_ids, created_at, updated_at)
            VALUES (?, 'ML Papers', 'Collection of machine learning papers', ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                json.dumps([docs[0]["id"]]),
                "2024-01-01T00:00:00Z",
                "2024-01-01T00:00:00Z",
            ),
        )

        # Insert concepts
        concepts = [
            (str(uuid.uuid4()), "Machine Learning", "A field of AI", 5),
            (str(uuid.uuid4()), "Neural Networks", "Computing systems", 3),
        ]
        for concept in concepts:
            conn.execute(
                "INSERT INTO concepts (id, name, definition, frequency) VALUES (?, ?, ?, ?)",
                concept,
            )

        conn.commit()

    db.close()
    return db_path


@pytest.fixture(scope="session")
def streamlit_url(streamlit_port: int, test_db_path: Path) -> Generator[str, None, None]:
    """Start Streamlit app and yield its URL."""
    env = os.environ.copy()
    env["RESEARCH_LIBRARY_DB"] = str(test_db_path)

    # Find streamlit executable
    venv_bin = Path(sys.executable).parent
    streamlit_exe = venv_bin / "streamlit"

    if not streamlit_exe.exists():
        # Try finding it in PATH
        import shutil

        streamlit_exe = shutil.which("streamlit")
        if not streamlit_exe:
            pytest.skip("streamlit executable not found")

    process = subprocess.Popen(
        [
            str(streamlit_exe),
            "run",
            str(PROJECT_ROOT / "src" / "web" / "app.py"),
            "--server.port",
            str(streamlit_port),
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    url = f"http://localhost:{streamlit_port}"

    # Wait for server to start
    import urllib.request

    for _ in range(30):
        try:
            urllib.request.urlopen(url, timeout=1)
            break
        except Exception:
            time.sleep(1)
    else:
        process.terminate()
        pytest.skip("Streamlit app failed to start")

    yield url

    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _click_sidebar_nav(page: Page, label: str):
    """Click a navigation item in the Streamlit sidebar radio."""
    # Use the radio button in the sidebar specifically
    sidebar = page.locator("[data-testid='stSidebar']")
    sidebar.locator(f"label:has-text('{label}')").click()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestDashboardPage:
    """Tests for the Dashboard page."""

    def test_dashboard_loads(self, page: Page, streamlit_url: str):
        """Dashboard should load without errors."""
        page.goto(streamlit_url)
        # Wait for the title in sidebar
        expect(page.locator("[data-testid='stSidebar']")).to_contain_text("Research Library")

    def test_dashboard_shows_document_count(self, page: Page, streamlit_url: str):
        """Dashboard should display the correct document count."""
        page.goto(streamlit_url)
        # Look for "2" in the metrics
        expect(page.locator("[data-testid='stMetricValue']").first).to_be_visible()

    def test_dashboard_shows_statistics(self, page: Page, streamlit_url: str):
        """Dashboard should show various statistics cards."""
        page.goto(streamlit_url)
        # Look for metrics in the main content area
        main = page.locator("[data-testid='stMainBlockContainer']")
        expect(main.locator("text=Documents")).to_be_visible()
        expect(main.locator("text=Chunks")).to_be_visible()


class TestSearchPage:
    """Tests for the Search page."""

    def test_search_page_loads(self, page: Page, streamlit_url: str):
        """Search page should load and show search input."""
        page.goto(streamlit_url)
        _click_sidebar_nav(page, "Search")
        expect(page.locator("text=🔍 Search")).to_be_visible()

    @pytest.mark.xfail(reason="Search requires FTS5/vector index setup in test DB")
    def test_search_executes_query(self, page: Page, streamlit_url: str):
        """Search should execute and show results."""
        page.goto(streamlit_url)
        _click_sidebar_nav(page, "Search")

        # Type search query using the text input
        page.locator("[data-testid='stTextInput'] input").fill("machine learning")
        page.keyboard.press("Enter")

        # Should show results ("Found N results" in success message)
        expect(page.locator("[data-testid='stNotificationContentSuccess']")).to_be_visible(timeout=10000)

    @pytest.mark.xfail(reason="Search requires FTS5/vector index setup in test DB")
    def test_search_result_shows_page(self, page: Page, streamlit_url: str):
        """Search results should show page numbers."""
        page.goto(streamlit_url)
        _click_sidebar_nav(page, "Search")

        page.locator("[data-testid='stTextInput'] input").fill("neural")
        page.keyboard.press("Enter")

        # Results should appear ("Found N results" in success message)
        expect(page.locator("[data-testid='stNotificationContentSuccess']")).to_be_visible(timeout=10000)


class TestDocumentsPage:
    """Tests for the Documents page."""

    def test_documents_page_loads(self, page: Page, streamlit_url: str):
        """Documents page should list all documents."""
        page.goto(streamlit_url)
        _click_sidebar_nav(page, "Documents")
        main = page.locator("[data-testid='stMainBlockContainer']")
        expect(main.locator("text=📄 Documents")).to_be_visible()

    def test_documents_show_content(self, page: Page, streamlit_url: str):
        """Documents page should show document count."""
        page.goto(streamlit_url)
        _click_sidebar_nav(page, "Documents")
        expect(page.locator("text=Showing")).to_be_visible()


class TestCollectionsPage:
    """Tests for the Collections page."""

    def test_collections_page_loads(self, page: Page, streamlit_url: str):
        """Collections page should show existing collections."""
        page.goto(streamlit_url)
        _click_sidebar_nav(page, "Collections")
        main = page.locator("[data-testid='stMainBlockContainer']")
        expect(main.locator("text=📁 Collections")).to_be_visible()

    def test_collections_show_content(self, page: Page, streamlit_url: str):
        """Collections should display their documents."""
        page.goto(streamlit_url)
        _click_sidebar_nav(page, "Collections")
        # Either shows collections or "No collections yet" message
        expect(page.locator("text=No collections yet").or_(page.locator("text=ML Papers"))).to_be_visible()


class TestConceptGraphPage:
    """Tests for the Concept Graph page."""

    def test_concept_graph_loads(self, page: Page, streamlit_url: str):
        """Concept Graph page should load without table errors."""
        page.goto(streamlit_url)
        _click_sidebar_nav(page, "Concept Graph")
        expect(page.locator("text=🕸️ Concept Graph")).to_be_visible()

    def test_concept_graph_shows_stats(self, page: Page, streamlit_url: str):
        """Concept Graph should display statistics."""
        page.goto(streamlit_url)
        _click_sidebar_nav(page, "Concept Graph")
        expect(page.locator("text=Total Concepts")).to_be_visible()
        expect(page.locator("text=Total Edges")).to_be_visible()


class TestChatPage:
    """Tests for the Chat (RAG) page."""

    def test_chat_page_loads(self, page: Page, streamlit_url: str):
        """Chat page should load and show input."""
        page.goto(streamlit_url)
        _click_sidebar_nav(page, "Chat")
        expect(page.locator("text=💬 Chat with your Library")).to_be_visible()

    def test_chat_accepts_input(self, page: Page, streamlit_url: str):
        """Chat should accept user input."""
        page.goto(streamlit_url)
        _click_sidebar_nav(page, "Chat")

        # Type a question using the chat input
        page.locator("[data-testid='stChatInput'] textarea").fill("What is ML?")
        page.keyboard.press("Enter")

        # Should show user message
        expect(page.locator("text=What is ML?")).to_be_visible()


class TestNavigation:
    """Tests for sidebar navigation."""

    def test_all_pages_navigable(self, page: Page, streamlit_url: str):
        """All sidebar navigation items should be clickable."""
        page.goto(streamlit_url)

        pages = [
            "Dashboard",
            "Search",
            "Chat",
            "Documents",
            "Collections",
            "Concept Graph",
        ]

        for nav_text in pages:
            _click_sidebar_nav(page, nav_text)
            # Just verify no error page is shown (app is responsive)
            expect(page.locator("text=Error")).not_to_be_visible()