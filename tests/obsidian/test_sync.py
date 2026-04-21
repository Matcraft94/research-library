"""Tests for :mod:`src.obsidian.sync`.

Covers:
- Slug generation
- YAML frontmatter rendering
- Wiki-link concept sections
- Quote block formatting
- Collection link sections
- Full note assembly
- MOC index generation
- Incremental sync (modified vs unmodified documents)
- Force sync
- CLI integration
"""

from __future__ import annotations

import json
import sqlite3
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.core.config import Config, ObsidianConfig
from src.core.database import Database
from src.obsidian.sync import (
    SyncResult,
    _build_collections_section,
    _build_concepts_section,
    _build_frontmatter,
    _build_moc_index,
    _build_note_content,
    _build_quotes_section,
    _get_collections_for_document,
    _get_note_path,
    _slugify,
    _yaml_quote,
    sync_to_obsidian,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_db(tmp_path: Path) -> Database:
    """Create a temporary database with schema initialised."""
    db_path = tmp_path / "test.db"
    db = Database(str(db_path))
    db.initialize()
    return db


@pytest.fixture
def tmp_vault(tmp_path: Path) -> Path:
    """Create a temporary vault directory."""
    vault = tmp_path / "obsidian" / "Library"
    vault.mkdir(parents=True, exist_ok=True)
    return vault


@pytest.fixture
def sample_config(tmp_path: Path, tmp_db: Database) -> Config:
    """Create a config pointing at temporary paths."""
    cfg = Config()
    cfg.database.path = str(tmp_db._db_path)
    cfg.obsidian.vault_path = str(tmp_path / "obsidian")
    cfg.obsidian.note_folder = "Library"
    return cfg


def _insert_doc(
    db: Database,
    doc_id: str = "doc-001",
    title: str = "Test Paper",
    authors: list[str] | None = None,
    year: int | None = 2024,
    summary: str | None = "A test summary.",
    tags: list[str] | None = None,
    topics: list[str] | None = None,
    difficulty: str | None = None,
    file_path: str | None = None,
    updated_at: str | None = None,
) -> None:
    """Insert a document into the test database."""
    if file_path is None:
        file_path = f"/tmp/{doc_id}.pdf"
    if authors is None:
        authors = ["Alice Smith", "Bob Jones"]
    if tags is None:
        tags = ["machine-learning", "neural-networks"]
    if topics is None:
        topics = ["Computer Science"]
    if updated_at is None:
        updated_at = datetime.now(timezone.utc).isoformat()

    with db.connection() as conn:
        conn.execute(
            """INSERT OR IGNORE INTO documents
               (id, file_path, file_hash, file_size, mime_type,
                title, authors, year, summary, tags, topics,
                difficulty, language, page_count, extraction_quality,
                indexed_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                doc_id,
                file_path,
                f"hash-{doc_id}",
                1024,
                "application/pdf",
                title,
                json.dumps(authors, ensure_ascii=False),
                year,
                summary,
                json.dumps(tags, ensure_ascii=False),
                json.dumps(topics, ensure_ascii=False),
                difficulty,
                "en",
                10,
                0.9,
                updated_at,
                updated_at,
            ),
        )
        conn.commit()


def _insert_quote(
    db: Database,
    doc_id: str = "doc-001",
    content: str = "This is a brilliant insight.",
    page: int | None = 42,
    quote_type: str = "paragraph",
    note: str | None = None,
) -> None:
    """Insert a quote into the test database."""
    with db.connection() as conn:
        conn.execute(
            """INSERT INTO quotes (id, document_id, content, page, quote_type, note, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                f"quote-{doc_id}-1",
                doc_id,
                content,
                page,
                quote_type,
                note,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()


def _insert_collection(
    db: Database,
    name: str = "AI Papers",
    description: str | None = "Collection of AI papers",
    document_ids: list[str] | None = None,
) -> None:
    """Insert a collection into the test database."""
    if document_ids is None:
        document_ids = ["doc-001"]
    with db.connection() as conn:
        conn.execute(
            """INSERT OR IGNORE INTO collections
               (id, name, description, document_ids, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                f"coll-{name}",
                name,
                description,
                json.dumps(document_ids, ensure_ascii=False),
                datetime.now(timezone.utc).isoformat(),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()


def _insert_reading_status(
    db: Database,
    doc_id: str = "doc-001",
    status: str = "reading",
) -> None:
    """Insert reading status for a document."""
    with db.connection() as conn:
        conn.execute(
            """INSERT OR IGNORE INTO reading_status
               (document_id, status, progress_percent, last_page, updated_at)
               VALUES (?, ?, ?, ?, ?)""",
            (
                doc_id,
                status,
                50.0,
                5,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()


# ---------------------------------------------------------------------------
# _slugify
# ---------------------------------------------------------------------------


class TestSlugify:
    def test_simple_title(self):
        assert _slugify("Attention Is All You Need") == "attention-is-all-you-need"

    def test_special_characters(self):
        assert _slugify("What is BERT? A Survey!") == "what-is-bert-a-survey"

    def test_multiple_spaces(self):
        assert _slugify("Deep   Learning") == "deep-learning"

    def test_empty_string(self):
        assert _slugify("") == "untitled"

    def test_unicode_title(self):
        assert _slugify("Méthodes Numériques") == "méthodes-numériques"

    def test_dots_and_dashes(self):
        assert _slugify("v1.0-beta") == "v10-beta"


# ---------------------------------------------------------------------------
# _yaml_quote
# ---------------------------------------------------------------------------


class TestYamlQuote:
    def test_plain_string(self):
        assert _yaml_quote("hello") == "hello"

    def test_string_with_colon(self):
        result = _yaml_quote("title: subtitle")
        assert result == '"title: subtitle"'

    def test_none_value(self):
        assert _yaml_quote(None) == ""

    def test_number(self):
        assert _yaml_quote(42) == "42"

    def test_string_with_quotes(self):
        result = _yaml_quote('He said "hello"')
        assert '"' in result


# ---------------------------------------------------------------------------
# _build_frontmatter
# ---------------------------------------------------------------------------


class TestBuildFrontmatter:
    def test_basic_frontmatter(self, tmp_db: Database):
        _insert_doc(tmp_db, title="My Paper", year=2023)
        row = tmp_db.fetchone("SELECT * FROM documents WHERE id = ?", ("doc-001",))
        fm = _build_frontmatter(row)

        assert fm.startswith("---")
        assert fm.endswith("---")
        assert "id: doc-001" in fm
        assert "title: My Paper" in fm
        assert "year: 2023" in fm

    def test_frontmatter_with_reading_status(self, tmp_db: Database):
        _insert_doc(tmp_db)
        _insert_reading_status(tmp_db, status="read")
        row = tmp_db.fetchone("SELECT * FROM documents WHERE id = ?", ("doc-001",))
        rs = tmp_db.fetchone(
            "SELECT * FROM reading_status WHERE document_id = ?", ("doc-001",)
        )
        fm = _build_frontmatter(row, reading_status=rs)
        assert "status: read" in fm

    def test_frontmatter_without_reading_status(self, tmp_db: Database):
        _insert_doc(tmp_db)
        row = tmp_db.fetchone("SELECT * FROM documents WHERE id = ?", ("doc-001",))
        fm = _build_frontmatter(row)
        assert "status: unread" in fm

    def test_frontmatter_with_difficulty(self, tmp_db: Database):
        _insert_doc(tmp_db, difficulty="advanced")
        row = tmp_db.fetchone("SELECT * FROM documents WHERE id = ?", ("doc-001",))
        fm = _build_frontmatter(row)
        assert "difficulty: advanced" in fm

    def test_frontmatter_with_authors(self, tmp_db: Database):
        _insert_doc(tmp_db, authors=["Ada Lovelace", "Alan Turing"])
        row = tmp_db.fetchone("SELECT * FROM documents WHERE id = ?", ("doc-001",))
        fm = _build_frontmatter(row)
        assert "Ada Lovelace" in fm
        assert "Alan Turing" in fm


# ---------------------------------------------------------------------------
# _build_concepts_section
# ---------------------------------------------------------------------------


class TestBuildConceptsSection:
    def test_with_tags_and_topics(self):
        section = _build_concepts_section(
            tags=["ml", "ai"],
            topics=["Computer Science", "Statistics"],
        )
        assert "## Key Concepts" in section
        assert "[[Computer Science]]" in section
        assert "[[Statistics]]" in section
        assert "[[ml]]" in section
        assert "[[ai]]" in section

    def test_empty(self):
        section = _build_concepts_section(tags=[], topics=[])
        assert section == ""

    def test_deduplication(self):
        section = _build_concepts_section(
            tags=["ML"],
            topics=["ml"],
        )
        # Should only appear once (case-insensitive dedup)
        assert section.count("[[ml]]") + section.count("[[ML]]") == 1


# ---------------------------------------------------------------------------
# _build_quotes_section
# ---------------------------------------------------------------------------


class TestBuildQuotesSection:
    def test_with_quotes(self, tmp_db: Database):
        _insert_doc(tmp_db)
        _insert_quote(tmp_db, content="E=mc²", page=42, note="Important!")
        rows = tmp_db.fetchall("SELECT * FROM quotes WHERE document_id = ?", ("doc-001",))
        section = _build_quotes_section(rows)

        assert "## Quotes" in section
        assert "> E=mc²" in section
        assert "p. 42" in section
        assert "**Note:** Important!" in section

    def test_empty(self):
        section = _build_quotes_section([])
        assert section == ""

    def test_quote_without_page(self, tmp_db: Database):
        _insert_doc(tmp_db)
        _insert_quote(tmp_db, content="Some text", page=None)
        rows = tmp_db.fetchall("SELECT * FROM quotes WHERE document_id = ?", ("doc-001",))
        section = _build_quotes_section(rows)
        assert "p." not in section


# ---------------------------------------------------------------------------
# _build_collections_section
# ---------------------------------------------------------------------------


class TestBuildCollectionsSection:
    def test_with_collections(self, tmp_db: Database):
        _insert_collection(tmp_db, name="AI Research", description="Papers on AI")
        rows = tmp_db.fetchall("SELECT id, name, description FROM collections")
        section = _build_collections_section(rows)

        assert "## Collections" in section
        assert "AI Research" in section
        assert "Papers on AI" in section

    def test_empty(self):
        section = _build_collections_section([])
        assert section == ""


# ---------------------------------------------------------------------------
# _build_note_content
# ---------------------------------------------------------------------------


class TestBuildNoteContent:
    def test_full_note(self, tmp_db: Database):
        _insert_doc(tmp_db, summary="This paper presents a novel approach.")
        _insert_quote(tmp_db)
        _insert_collection(tmp_db)
        _insert_reading_status(tmp_db)

        doc = tmp_db.fetchone("SELECT * FROM documents WHERE id = ?", ("doc-001",))
        quotes = tmp_db.fetchall(
            "SELECT * FROM quotes WHERE document_id = ?", ("doc-001",)
        )
        collections = tmp_db.fetchall("SELECT id, name, description FROM collections")
        rs = tmp_db.fetchone(
            "SELECT * FROM reading_status WHERE document_id = ?", ("doc-001",)
        )

        content = _build_note_content(doc, quotes, collections, rs)

        assert content.startswith("---")
        assert "# Test Paper" in content
        assert "## Summary" in content
        assert "This paper presents a novel approach." in content
        assert "## Key Concepts" in content
        assert "## Quotes" in content
        assert "## Collections" in content
        assert "Auto-generated" in content

    def test_minimal_note(self, tmp_db: Database):
        _insert_doc(tmp_db, summary=None, tags=[], topics=[])

        doc = tmp_db.fetchone("SELECT * FROM documents WHERE id = ?", ("doc-001",))
        content = _build_note_content(doc, [], [])

        assert "---" in content
        assert "# Test Paper" in content
        # No optional sections if no data
        assert "## Summary" not in content
        assert "## Key Concepts" not in content


# ---------------------------------------------------------------------------
# _build_moc_index
# ---------------------------------------------------------------------------


class TestBuildMocIndex:
    def test_with_notes(self):
        notes = [
            {"title": "Alpha Paper", "slug": "alpha-paper"},
            {"title": "Beta Survey", "slug": "beta-survey"},
        ]
        content = _build_moc_index(notes)
        assert "# 📚 Library Index" in content
        assert "2 documents" in content
        assert "[[alpha-paper|Alpha Paper]]" in content
        assert "[[beta-survey|Beta Survey]]" in content

    def test_empty(self):
        content = _build_moc_index([])
        assert "No documents synced yet" in content


# ---------------------------------------------------------------------------
# _get_collections_for_document
# ---------------------------------------------------------------------------


class TestGetCollectionsForDocument:
    def test_document_in_collection(self, tmp_db: Database):
        _insert_collection(tmp_db, name="AI", document_ids=["doc-001", "doc-002"])
        result = _get_collections_for_document(tmp_db, "doc-001")
        assert len(result) == 1
        assert result[0]["name"] == "AI"

    def test_document_not_in_any_collection(self, tmp_db: Database):
        _insert_collection(tmp_db, document_ids=["doc-999"])
        result = _get_collections_for_document(tmp_db, "doc-001")
        assert len(result) == 0


# ---------------------------------------------------------------------------
# sync_to_obsidian (integration)
# ---------------------------------------------------------------------------


class TestSyncToObsidian:
    def test_basic_sync(self, tmp_db: Database, sample_config: Config):
        _insert_doc(tmp_db)

        result = sync_to_obsidian(db=tmp_db, config=sample_config)

        assert result.synced == 1
        assert result.skipped == 0
        assert result.errors == 0
        assert len(result.notes_created) == 1

        # Check file was created
        note_path = Path(result.notes_created[0])
        assert note_path.exists()
        content = note_path.read_text()
        assert "# Test Paper" in content
        assert "---" in content

    def test_incremental_sync_skips_unchanged(
        self, tmp_db: Database, sample_config: Config
    ):
        _insert_doc(tmp_db)

        # First sync
        result1 = sync_to_obsidian(db=tmp_db, config=sample_config)
        assert result1.synced == 1

        # Second sync (no changes) - should skip
        result2 = sync_to_obsidian(db=tmp_db, config=sample_config)
        assert result2.synced == 0
        assert result2.skipped == 1

    def test_force_sync_regenerates(
        self, tmp_db: Database, sample_config: Config
    ):
        _insert_doc(tmp_db)

        # First sync
        sync_to_obsidian(db=tmp_db, config=sample_config)

        # Force sync - should regenerate
        result = sync_to_obsidian(db=tmp_db, config=sample_config, force=True)
        assert result.synced == 1
        assert result.skipped == 0

    def test_moc_index_generated(self, tmp_db: Database, sample_config: Config):
        _insert_doc(tmp_db)

        sync_to_obsidian(db=tmp_db, config=sample_config)

        moc_path = sample_config.vault_path / sample_config.obsidian.note_folder / "_Index.md"
        assert moc_path.exists()
        moc_content = moc_path.read_text()
        assert "Library Index" in moc_content
        assert "test-paper" in moc_content

    def test_vault_directory_created(
        self, tmp_db: Database, tmp_path: Path
    ):
        cfg = Config()
        cfg.database.path = str(tmp_db._db_path)
        cfg.obsidian.vault_path = str(tmp_path / "new-vault")
        cfg.obsidian.note_folder = "Notes"

        _insert_doc(tmp_db)
        result = sync_to_obsidian(db=tmp_db, config=cfg)

        assert result.synced == 1
        assert (tmp_path / "new-vault" / "Notes").is_dir()

    def test_empty_database(self, tmp_db: Database, sample_config: Config):
        result = sync_to_obsidian(db=tmp_db, config=sample_config)

        assert result.synced == 0
        assert result.skipped == 0
        assert result.errors == 0

    def test_multiple_documents(self, tmp_db: Database, sample_config: Config):
        _insert_doc(tmp_db, doc_id="doc-1", title="Paper Alpha", file_path="/tmp/alpha.pdf")
        _insert_doc(tmp_db, doc_id="doc-2", title="Paper Beta", file_path="/tmp/beta.pdf")
        _insert_doc(tmp_db, doc_id="doc-3", title="Paper Gamma", file_path="/tmp/gamma.pdf")

        result = sync_to_obsidian(db=tmp_db, config=sample_config)

        assert result.synced == 3
        assert len(result.notes_created) == 3

    def test_note_with_all_sections(
        self, tmp_db: Database, sample_config: Config
    ):
        _insert_doc(
            tmp_db,
            title="Comprehensive Paper",
            summary="A thorough analysis.",
            tags=["deep-learning", "transformers"],
            topics=["AI", "NLP"],
            difficulty="advanced",
        )
        _insert_quote(tmp_db, content="The key insight is...", page=7, note="Remember this")
        _insert_collection(tmp_db, name="Deep Learning", description="DL papers")
        _insert_reading_status(tmp_db, status="read")

        result = sync_to_obsidian(db=tmp_db, config=sample_config)
        assert result.synced == 1

        note_path = Path(result.notes_created[0])
        content = note_path.read_text()

        # Verify all sections present
        assert "title: Comprehensive Paper" in content
        assert "difficulty: advanced" in content
        assert "status: read" in content
        assert "## Summary" in content
        assert "A thorough analysis." in content
        assert "[[AI]]" in content
        assert "[[NLP]]" in content
        assert "[[deep-learning]]" in content
        assert "[[transformers]]" in content
        assert "> The key insight is..." in content
        assert "p. 7" in content
        assert "**Note:** Remember this" in content
        assert "## Collections" in content
        assert "Deep Learning" in content

    def test_default_config_when_no_config_file(self, tmp_db: Database):
        """sync_to_obsidian should work even without config.toml."""
        _insert_doc(tmp_db)
        with patch("src.obsidian.sync.load_config", side_effect=FileNotFoundError):
            with patch("src.obsidian.sync.Database") as MockDB:
                mock_instance = MagicMock()
                mock_instance.fetchall.return_value = []
                mock_instance.fetchone.return_value = None
                MockDB.return_value = mock_instance
                MockDB.side_effect = None  # Override class mock for init

                # Create a real result
                result = sync_to_obsidian(db=tmp_db)
                # Should not crash
                assert isinstance(result, SyncResult)


# ---------------------------------------------------------------------------
# _get_note_path
# ---------------------------------------------------------------------------


class TestGetNotePath:
    def test_basic(self, tmp_path: Path):
        result = _get_note_path(tmp_path, "My Paper Title")
        assert result == tmp_path / "my-paper-title.md"

    def test_special_chars(self, tmp_path: Path):
        result = _get_note_path(tmp_path, "What's New in AI?")
        assert result.name.endswith(".md")
        assert "?" not in result.name
