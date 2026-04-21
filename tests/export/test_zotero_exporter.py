"""Tests for the ZoteroExporter module.

Covers:
  - ``get_exportable_documents`` — with and without collection filter
  - ``export_to_csv`` — CSV structure, BOM, author formatting, tags
  - ``export_to_csl_json`` — JSON structure, CSL compliance, creators
  - Edge cases — empty DB, missing collection, malformed JSON
"""

from __future__ import annotations

import csv
import json
import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.core.database import Database
from src.export.zotero_exporter import (
    _authors_to_csv,
    _doc_to_csl_item,
    _parse_authors,
    _tags_to_csv,
    export_to_csv,
    export_to_csl_json,
    get_exportable_documents,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    """Return a path to a temporary database file."""
    return tmp_path / "test_library.db"


@pytest.fixture()
def db_with_docs(db_path: Path) -> Database:
    """Return an initialised Database with sample documents."""
    database = Database(db_path)
    database.initialize()
    conn = database.connect()

    conn.executemany(
        "INSERT INTO documents "
        "(id, file_path, file_hash, title, authors, tags, summary, "
        "language, page_count, year, indexed_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                "doc-1",
                "/papers/neural_nets.pdf",
                "hash1",
                "Neural Networks for Beginners",
                '["Smith, John", "Doe, Jane"]',
                '["neural-networks", "deep-learning"]',
                "An introductory text on neural networks.",
                "en",
                120,
                2023,
                "2023-06-15T10:00:00",
                "2023-06-15T10:00:00",
            ),
            (
                "doc-2",
                "/papers/transformers.pdf",
                "hash2",
                "Attention Is All You Need",
                '["Vaswani, Ashish", "Shazeer, Noam"]',
                '["transformers", "attention"]',
                "The seminal transformer paper.",
                "en",
                15,
                2017,
                "2017-06-12T08:00:00",
                "2017-06-12T08:00:00",
            ),
            (
                "doc-3",
                "/papers/gan_es.pdf",
                "hash3",
                "Redes Generativas Adversarias",
                '["Garcia, Maria"]',
                '["gan", "generative"]',
                "Un resumen de las GANs.",
                "es",
                45,
                2022,
                "2022-01-20T12:00:00",
                "2022-01-20T12:00:00",
            ),
        ],
    )

    # Create a collection containing doc-1 and doc-2
    conn.execute(
        "INSERT INTO collections "
        "(id, name, description, document_ids, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (
            "col-ml",
            "Machine Learning",
            "ML papers",
            json.dumps(["doc-1", "doc-2"]),
            "2023-01-01T00:00:00",
            "2023-01-01T00:00:00",
        ),
    )
    conn.commit()
    yield database
    database.close()


@pytest.fixture()
def empty_db(db_path: Path) -> Database:
    """Return an initialised Database with no documents."""
    database = Database(db_path)
    database.initialize()
    yield database
    database.close()


# ---------------------------------------------------------------------------
# Author parsing tests
# ---------------------------------------------------------------------------


class TestParseAuthors:
    """Tests for ``_parse_authors``."""

    def test_comma_separated(self) -> None:
        result = _parse_authors('["Smith, John", "Doe, Jane"]')
        assert result == [
            {"family": "Smith", "given": "John"},
            {"family": "Doe", "given": "Jane"},
        ]

    def test_first_last_format(self) -> None:
        result = _parse_authors('["John Smith"]')
        assert result == [{"family": "Smith", "given": "John"}]

    def test_single_name(self) -> None:
        result = _parse_authors('["Plato"]')
        assert result == [{"family": "Plato", "given": ""}]

    def test_empty_list(self) -> None:
        result = _parse_authors("[]")
        assert result == []

    def test_malformed_json(self) -> None:
        result = _parse_authors("not json")
        assert result == []

    def test_none_value(self) -> None:
        result = _parse_authors(None)  # type: ignore[arg-type]
        assert result == []

    def test_multiple_authors_mixed_format(self) -> None:
        result = _parse_authors('["Smith, John", "Jane Doe"]')
        assert len(result) == 2
        assert result[0] == {"family": "Smith", "given": "John"}
        assert result[1] == {"family": "Doe", "given": "Jane"}


class TestAuthorsToCsv:
    """Tests for ``_authors_to_csv``."""

    def test_comma_format_preserved(self) -> None:
        result = _authors_to_csv('["Smith, John"]')
        assert result == "Smith, John"

    def test_first_last_converted(self) -> None:
        result = _authors_to_csv('["John Smith"]')
        assert result == "Smith, John"

    def test_multiple_authors(self) -> None:
        result = _authors_to_csv('["Smith, John", "Jane Doe"]')
        assert result == "Smith, John; Doe, Jane"

    def test_empty(self) -> None:
        assert _authors_to_csv("[]") == ""

    def test_malformed(self) -> None:
        assert _authors_to_csv("bad json") == ""


class TestTagsToCsv:
    """Tests for ``_tags_to_csv``."""

    def test_normal_tags(self) -> None:
        result = _tags_to_csv('["neural-networks", "deep-learning"]')
        assert result == "neural-networks; deep-learning"

    def test_empty(self) -> None:
        assert _tags_to_csv("[]") == ""

    def test_whitespace_stripped(self) -> None:
        result = _tags_to_csv('["  tag1  ", " tag2 "]')
        assert result == "tag1; tag2"

    def test_malformed(self) -> None:
        assert _tags_to_csv("not json") == ""


# ---------------------------------------------------------------------------
# get_exportable_documents tests
# ---------------------------------------------------------------------------


class TestGetExportableDocuments:
    """Tests for ``get_exportable_documents``."""

    def test_returns_all_documents(self, db_with_docs: Database) -> None:
        docs = get_exportable_documents(db_with_docs)
        assert len(docs) == 3

    def test_filters_by_collection(self, db_with_docs: Database) -> None:
        docs = get_exportable_documents(db_with_docs, collection_id="col-ml")
        assert len(docs) == 2
        titles = {d["title"] for d in docs}
        assert "Neural Networks for Beginners" in titles
        assert "Attention Is All You Need" in titles

    def test_nonexistent_collection_returns_empty(self, db_with_docs: Database) -> None:
        docs = get_exportable_documents(db_with_docs, collection_id="no-such-col")
        assert docs == []

    def test_empty_db(self, empty_db: Database) -> None:
        docs = get_exportable_documents(empty_db)
        assert docs == []

    def test_empty_collection(self, db_with_docs: Database) -> None:
        # Insert an empty collection
        conn = db_with_docs.connect()
        conn.execute(
            "INSERT INTO collections "
            "(id, name, description, document_ids, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("col-empty", "Empty", "", "[]", "2023-01-01T00:00:00", "2023-01-01T00:00:00"),
        )
        conn.commit()

        docs = get_exportable_documents(db_with_docs, collection_id="col-empty")
        assert docs == []


# ---------------------------------------------------------------------------
# CSV export tests
# ---------------------------------------------------------------------------


class TestExportToCsv:
    """Tests for ``export_to_csv``."""

    def test_exports_all_documents(
        self, db_with_docs: Database, tmp_path: Path
    ) -> None:
        csv_path = tmp_path / "export.csv"
        count = export_to_csv(db_with_docs._db_path, csv_path)
        assert count == 3
        assert csv_path.exists()

    def test_csv_has_bom(self, db_with_docs: Database, tmp_path: Path) -> None:
        csv_path = tmp_path / "export.csv"
        export_to_csv(db_with_docs._db_path, csv_path)

        raw = csv_path.read_bytes()
        # UTF-8 BOM
        assert raw[:3] == b"\xef\xbb\xbf"

    def test_csv_headers(
        self, db_with_docs: Database, tmp_path: Path
    ) -> None:
        csv_path = tmp_path / "export.csv"
        export_to_csv(db_with_docs._db_path, csv_path)

        with open(csv_path, encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            assert "Item Type" in reader.fieldnames
            assert "Title" in reader.fieldnames
            assert "Author" in reader.fieldnames
            assert "Tags" in reader.fieldnames

    def test_csv_row_content(
        self, db_with_docs: Database, tmp_path: Path
    ) -> None:
        csv_path = tmp_path / "export.csv"
        export_to_csv(db_with_docs._db_path, csv_path)

        with open(csv_path, encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)

        # Find the transformer paper
        transformer_row = next(r for r in rows if "Attention" in r["Title"])
        assert transformer_row["Author"] == "Vaswani, Ashish; Shazeer, Noam"
        assert transformer_row["Tags"] == "transformers; attention"
        assert transformer_row["Language"] == "en"
        assert transformer_row["Num Pages"] == "15"
        assert transformer_row["Item Type"] == "journalArticle"

    def test_csv_collection_filter(
        self, db_with_docs: Database, tmp_path: Path
    ) -> None:
        csv_path = tmp_path / "export.csv"
        count = export_to_csv(
            db_with_docs._db_path, csv_path, collection_id="col-ml"
        )
        assert count == 2

        with open(csv_path, encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)

        titles = {r["Title"] for r in rows}
        assert "Redes Generativas Adversarias" not in titles

    def test_csv_unicode(
        self, db_with_docs: Database, tmp_path: Path
    ) -> None:
        csv_path = tmp_path / "export.csv"
        export_to_csv(db_with_docs._db_path, csv_path)

        content = csv_path.read_text(encoding="utf-8-sig")
        assert "Redes Generativas Adversarias" in content
        assert "Garcia, Maria" in content

    def test_csv_empty_db(self, empty_db: Database, tmp_path: Path) -> None:
        csv_path = tmp_path / "export.csv"
        count = export_to_csv(empty_db._db_path, csv_path)
        assert count == 0

        with open(csv_path, encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
        assert len(rows) == 0

    def test_creates_parent_dirs(self, db_with_docs: Database, tmp_path: Path) -> None:
        csv_path = tmp_path / "sub" / "dir" / "export.csv"
        count = export_to_csv(db_with_docs._db_path, csv_path)
        assert count == 3
        assert csv_path.exists()


# ---------------------------------------------------------------------------
# CSL-JSON export tests
# ---------------------------------------------------------------------------


class TestExportToCslJson:
    """Tests for ``export_to_csl_json``."""

    def test_exports_all_documents(
        self, db_with_docs: Database, tmp_path: Path
    ) -> None:
        json_path = tmp_path / "export.json"
        count = export_to_csl_json(db_with_docs._db_path, json_path)
        assert count == 3
        assert json_path.exists()

    def test_valid_json(
        self, db_with_docs: Database, tmp_path: Path
    ) -> None:
        json_path = tmp_path / "export.json"
        export_to_csl_json(db_with_docs._db_path, json_path)

        with open(json_path, encoding="utf-8") as fh:
            data = json.load(fh)

        assert isinstance(data, list)
        assert len(data) == 3

    def test_csl_structure(
        self, db_with_docs: Database, tmp_path: Path
    ) -> None:
        json_path = tmp_path / "export.json"
        export_to_csl_json(db_with_docs._db_path, json_path)

        with open(json_path, encoding="utf-8") as fh:
            data = json.load(fh)

        # Every item must have required CSL fields
        for item in data:
            assert "type" in item
            assert "id" in item
            assert "title" in item

    def test_csl_authors(
        self, db_with_docs: Database, tmp_path: Path
    ) -> None:
        json_path = tmp_path / "export.json"
        export_to_csl_json(db_with_docs._db_path, json_path)

        with open(json_path, encoding="utf-8") as fh:
            data = json.load(fh)

        transformer = next(i for i in data if "Attention" in i["title"])
        assert "author" in transformer
        assert len(transformer["author"]) == 2
        assert transformer["author"][0]["creatorType"] == "author"
        assert transformer["author"][0]["family"] == "Vaswani"
        assert transformer["author"][0]["given"] == "Ashish"

    def test_csl_year_issued(
        self, db_with_docs: Database, tmp_path: Path
    ) -> None:
        json_path = tmp_path / "export.json"
        export_to_csl_json(db_with_docs._db_path, json_path)

        with open(json_path, encoding="utf-8") as fh:
            data = json.load(fh)

        transformer = next(i for i in data if "Attention" in i["title"])
        assert "issued" in transformer
        assert transformer["issued"]["date-parts"] == [[2017]]

    def test_csl_keywords(
        self, db_with_docs: Database, tmp_path: Path
    ) -> None:
        json_path = tmp_path / "export.json"
        export_to_csl_json(db_with_docs._db_path, json_path)

        with open(json_path, encoding="utf-8") as fh:
            data = json.load(fh)

        neural = next(i for i in data if "Neural Networks" in i["title"])
        assert "keyword" in neural
        assert "neural-networks" in neural["keyword"]
        assert "deep-learning" in neural["keyword"]

    def test_csl_collection_filter(
        self, db_with_docs: Database, tmp_path: Path
    ) -> None:
        json_path = tmp_path / "export.json"
        count = export_to_csl_json(
            db_with_docs._db_path, json_path, collection_id="col-ml"
        )
        assert count == 2

        with open(json_path, encoding="utf-8") as fh:
            data = json.load(fh)

        assert len(data) == 2
        titles = {i["title"] for i in data}
        assert "Redes Generativas Adversarias" not in titles

    def test_csl_unicode(
        self, db_with_docs: Database, tmp_path: Path
    ) -> None:
        json_path = tmp_path / "export.json"
        export_to_csl_json(db_with_docs._db_path, json_path)

        content = json_path.read_text(encoding="utf-8")
        assert "Redes Generativas Adversarias" in content

    def test_csl_empty_db(self, empty_db: Database, tmp_path: Path) -> None:
        json_path = tmp_path / "export.json"
        count = export_to_csl_json(empty_db._db_path, json_path)
        assert count == 0

        with open(json_path, encoding="utf-8") as fh:
            data = json.load(fh)
        assert data == []

    def test_csl_creates_parent_dirs(
        self, db_with_docs: Database, tmp_path: Path
    ) -> None:
        json_path = tmp_path / "deep" / "nested" / "export.json"
        count = export_to_csl_json(db_with_docs._db_path, json_path)
        assert count == 3
        assert json_path.exists()


# ---------------------------------------------------------------------------
# _doc_to_csl_item tests
# ---------------------------------------------------------------------------


class TestDocToCslItem:
    """Tests for the internal ``_doc_to_csl_item`` converter."""

    def test_minimal_document(self) -> None:
        doc = {
            "id": "doc-1",
            "title": "Test Paper",
            "authors": "[]",
            "tags": "[]",
            "summary": "",
            "language": "en",
            "page_count": None,
            "year": None,
            "indexed_at": "2024-01-01T00:00:00",
            "file_path": "/test.pdf",
        }
        item = _doc_to_csl_item(doc)
        assert item["type"] == "article"
        assert item["id"] == "doc-1"
        assert item["title"] == "Test Paper"
        assert item["author"] == []

    def test_document_with_year(self) -> None:
        doc = {
            "id": "doc-1",
            "title": "Test",
            "authors": "[]",
            "tags": "[]",
            "summary": "",
            "language": "",
            "page_count": 100,
            "year": 2024,
            "indexed_at": "",
            "file_path": "",
        }
        item = _doc_to_csl_item(doc)
        assert item["issued"]["date-parts"] == [[2024]]
        assert item["number-of-pages"] == "100"

    def test_strips_empty_values(self) -> None:
        doc = {
            "id": "doc-1",
            "title": "Test",
            "authors": "[]",
            "tags": "[]",
            "summary": "",
            "language": "",
            "page_count": None,
            "year": None,
            "indexed_at": "",
            "file_path": "",
        }
        item = _doc_to_csl_item(doc)
        # language, note, PDF-attachment should be stripped if empty
        assert "language" not in item
        assert "PDF-attachment" not in item

    def test_malformed_authors_handled_gracefully(self) -> None:
        doc = {
            "id": "doc-x",
            "title": "Broken",
            "authors": "not valid json",
            "tags": "also broken",
            "summary": "desc",
            "language": "en",
            "page_count": 10,
            "year": 2020,
            "indexed_at": "2020-01-01T00:00:00",
            "file_path": "/broken.pdf",
        }
        item = _doc_to_csl_item(doc)
        assert item["author"] == []
        assert "keyword" not in item
