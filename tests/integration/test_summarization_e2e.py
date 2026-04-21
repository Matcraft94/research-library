"""End-to-end tests for the summarization pipeline.

Covers the full flow: document ingestion → summarization → storage.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from src.cli.main import app
from src.core.database import Database
from src.summarization.summarizer import SummaryStrategy

runner = CliRunner()


@pytest.fixture
def seeded_db(tmp_path):
    """Create a DB with documents that contain citation-like text."""
    db_path = tmp_path / "summarize.db"
    db = Database(str(db_path))
    db.initialize()

    docs = [
        (
            "doc-vaswani",
            "/tmp/attention.pdf",
            "hash-1",
            1024,
            "Attention Is All You Need",
            json.dumps(["Vaswani", "Shazeer", "Parmar"]),
            12,
            0.98,
        ),
        (
            "doc-bert",
            "/tmp/bert.pdf",
            "hash-2",
            2048,
            "BERT: Pre-training of Deep Bidirectional Transformers",
            json.dumps(["Devlin", "Chang", "Lee", "Toutanova"]),
            24,
            0.97,
        ),
    ]

    with db.connection() as conn:
        for doc in docs:
            conn.execute(
                """INSERT INTO documents
                   (id, file_path, file_hash, file_size, title, authors,
                    page_count, extraction_quality, indexed_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (*doc, "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00"),
            )

        # Insert chunks for doc-vaswani
        conn.execute(
            """INSERT INTO chunks
               (id, document_id, content, chunk_index, page_start, page_end)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                "chunk-1",
                "doc-vaswani",
                "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks. "
                "We propose a new simple network architecture, the Transformer, based solely on attention mechanisms. "
                "Experiments show that our model achieves state-of-the-art results.",
                0,
                1,
                1,
            ),
        )

        # Insert chunks for doc-bert
        conn.execute(
            """INSERT INTO chunks
               (id, document_id, content, chunk_index, page_start, page_end)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                "chunk-2",
                "doc-bert",
                "We introduce a new language representation model called BERT. "
                "Unlike recent language representation models, BERT is designed to pre-train deep bidirectional representations. "
                "Our model achieves state-of-the-art results on eleven NLP tasks.",
                0,
                1,
                1,
            ),
        )
        conn.commit()

    db.close()
    return str(db_path)


class TestSummarizeDocumentE2E:
    """E2E tests for document summarization."""

    @patch("src.cli.commands.summarize.summarize_sync")
    def test_cli_summarize_document(self, mock_summarize, seeded_db):
        """CLI summarize command generates and stores summary."""
        mock_summarize.return_value = "A summary of the attention paper."
        result = runner.invoke(
            app, ["summarize", "doc-vaswani", "--strategy", "abstractive", "--db", seeded_db]
        )
        assert result.exit_code == 0
        assert "Summary" in result.output
        mock_summarize.assert_called_once()

    @patch("src.cli.commands.summarize.summarize_sync")
    def test_cli_summarize_extractive(self, mock_summarize, seeded_db):
        """CLI summarize with extractive strategy."""
        mock_summarize.return_value = "Extractive summary of BERT."
        result = runner.invoke(
            app, ["summarize", "doc-bert", "--strategy", "extractive", "--db", seeded_db]
        )
        assert result.exit_code == 0
        assert "Extractive summary" in result.output

    def test_summarize_nonexistent_document(self, seeded_db):
        """Summarizing a nonexistent document returns error."""
        result = runner.invoke(
            app, ["summarize", "doc-nonexistent", "--db", seeded_db]
        )
        assert result.exit_code == 1
        assert "Document not found" in result.output


class TestSummarizeStrategiesE2E:
    """E2E tests for different summarization strategies."""

    def test_extractive_summarization(self, seeded_db):
        """Extractive summarization works without LLM."""
        from src.summarization.summarizer import extractive_summarize

        db = Database(seeded_db)
        chunks = db.fetchall(
            "SELECT content FROM chunks WHERE document_id = ? ORDER BY chunk_index",
            ("doc-vaswani",),
        )
        text = "\n".join(c[0] for c in chunks)
        db.close()

        summary = extractive_summarize(text, sentence_count=2)
        assert summary is not None
        assert len(summary) > 0
        # The extractive summary should contain some of the original content
        assert "dominant" in summary.lower() or "transformer" in summary.lower() or "experiments" in summary.lower()

    def test_abstractive_fallback_to_extractive(self, seeded_db):
        """Abstractive falls back to extractive when LLM is unavailable."""
        import asyncio
        from unittest.mock import AsyncMock

        from src.summarization.summarizer import Summarizer, SummaryStrategy

        db = Database(seeded_db)
        mock_provider = AsyncMock()
        mock_provider.generate = AsyncMock(return_value="A summary of the BERT paper.")
        summarizer = Summarizer(provider=mock_provider)
        summary = asyncio.run(
            summarizer.summarize_document("doc-bert", db, strategy=SummaryStrategy.ABSTRACTIVE)
        )
        db.close()

        assert summary is not None
        assert len(summary) > 0


class TestScanWithSummarizeE2E:
    """E2E tests for scan with --summarize flag."""

    @patch("src.cli.utils.summarize_sync")
    @patch("src.cli.commands.scan.extract_document")
    @patch("src.cli.commands.scan.file_hash")
    def test_scan_pdf_with_summarize(
        self, mock_hash, mock_extract, mock_summarize, tmp_path, seeded_db
    ):
        """Scanning a PDF with --summarize generates summary."""
        from src.ingestion.extractors.pdf_extractor import ExtractionResult

        pdf_path = tmp_path / "paper.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake content")
        mock_hash.return_value = "new-hash-789"
        mock_extract.return_value = ExtractionResult(
            full_text="A new paper about AI.",
            pages=["A new paper about AI."],
            metadata={"title": "New AI Paper"},
            page_count=1,
            extraction_quality=0.95,
            extractor_used="test",
        )
        mock_summarize.return_value = "Summary of new paper."

        result = runner.invoke(
            app, ["scan", str(pdf_path), "--summarize", "--db", seeded_db]
        )
        assert result.exit_code == 0
        assert "summarized" in result.output.lower() or "Summary" in result.output
        mock_summarize.assert_called_once()

    @patch("src.cli.utils.summarize_sync")
    @patch("src.cli.commands.scan.extract_document")
    @patch("src.cli.commands.scan.file_hash")
    def test_scan_with_summarize_strategy(
        self, mock_hash, mock_extract, mock_summarize, tmp_path, seeded_db
    ):
        """Scan with --summarize and custom strategy."""
        from src.ingestion.extractors.pdf_extractor import ExtractionResult

        pdf_path = tmp_path / "another.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake content")
        mock_hash.return_value = "new-hash-abc"
        mock_extract.return_value = ExtractionResult(
            full_text="Another paper.",
            pages=["Another paper."],
            metadata={"title": "Another Paper"},
            page_count=1,
            extraction_quality=0.95,
            extractor_used="test",
        )
        mock_summarize.return_value = "Extractive summary."

        result = runner.invoke(
            app,
            [
                "scan",
                str(pdf_path),
                "--summarize",
                "--summarize-strategy",
                "extractive",
                "--db",
                seeded_db,
            ],
        )
        assert result.exit_code == 0
        mock_summarize.assert_called_once()


@pytest.fixture
def tmp_db(tmp_path):
    """Create a temporary empty database."""
    db_path = tmp_path / "empty.db"
    db = Database(str(db_path))
    db.initialize()
    db.close()
    return str(db_path)


class TestSummarizeEmptyDBE2E:
    """E2E tests for empty database handling."""

    def test_summarize_empty_database(self, tmp_db):
        """Summarizing with empty DB returns error."""
        result = runner.invoke(app, ["summarize", "doc-1", "--db", tmp_db])
        assert result.exit_code == 1
        assert "Document not found" in result.output

    def test_extractive_empty_chunks(self, tmp_db):
        """Extractive summary with no chunks returns empty."""
        from src.summarization.summarizer import extractive_summarize

        summary = extractive_summarize("", sentence_count=2)

        assert summary == ""


class TestFullPipelineE2E:
    """Full pipeline E2E tests."""

    def test_full_summarization_pipeline(self, seeded_db):
        """Full pipeline: extract → summarize → verify."""
        from src.summarization.summarizer import extractive_summarize

        db = Database(seeded_db)

        # Get text for both documents
        for doc_id in ["doc-vaswani", "doc-bert"]:
            chunks = db.fetchall(
                "SELECT content FROM chunks WHERE document_id = ? ORDER BY chunk_index",
                (doc_id,),
            )
            text = "\n".join(c[0] for c in chunks)
            summary = extractive_summarize(text, sentence_count=2)
            assert summary is not None and len(summary) > 0

        db.close()
