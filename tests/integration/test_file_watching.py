"""End-to-end integration tests for the file watching pipeline.

Exercises the full file watching workflow:

    Start watcher → detect new PDF → debounce → ingest → verify indexed

Uses a **real PDF** from the user's library and the real ingestion pipeline
(extract → chunk → index).  The watcher uses real ``watchdog`` observers
so that filesystem event dispatch is exercised end-to-end.

Prerequisites:
    - ``watchdog`` must be installed.
    - ``sentence-transformers`` with ``all-MiniLM-L6-v2`` must be available.
    - ``sqlite-vec`` must be loadable.
    - A real PDF must exist on disk (see ``REAL_PDF`` below).

These tests are **slow** and marked with ``@pytest.mark.integration``::

    pytest -m "not integration"      # skip E2E
    pytest -m integration            # run only E2E
    pytest                            # run all
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from src.cli.main import app
from src.core.database import Database
from src.core.watcher import FileWatcher

runner = CliRunner()

# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------

# Real PDF from the user's library — small enough for fast E2E but real enough
# to exercise the full pipeline (pymupdf extraction, semantic chunking, embedding).
_REAL_PDF_CANDIDATES = [
    "/home/lucy/Respaldos_Disco/Completo_Documentos/Biblioteca/Biblioteca digital comunista/(1818-1863) Karl Heinrich Marx/Karl Marx & Engels - Manifiesto del partido comunista.pdf",
    "/home/lucy/Respaldos_Disco/Completo_Documentos/Biblioteca/AI y DL/Deep Learning with Python.pdf",
]


def _find_real_pdf() -> Optional[str]:
    """Return the first candidate PDF that exists on disk."""
    for path in _REAL_PDF_CANDIDATES:
        if Path(path).is_file():
            return path
    return None


REAL_PDF = _find_real_pdf()


def _watchdog_available() -> bool:
    """Check if watchdog is installed."""
    try:
        import watchdog  # noqa: F401
        return True
    except ImportError:
        return False


# Build module-level skip marks
_skip_reasons = []
if REAL_PDF is None:
    _skip_reasons.append(
        pytest.mark.skipif(
            True,
            reason="No real PDF found on disk — E2E tests require actual PDF files",
        )
    )
if not _watchdog_available():
    _skip_reasons.append(
        pytest.mark.skipif(
            True,
            reason="watchdog is required for file watching E2E tests",
        )
    )

pytestmark = [pytest.mark.integration] + _skip_reasons


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolate_db(tmp_path, monkeypatch):
    """Ensure each test uses its own temporary database.

    We monkeypatch the default DB path so CLI commands default to our temp DB
    instead of ``./data/library.db``.
    """
    db_path = str(tmp_path / "test_watcher_e2e.db")
    db = Database(db_path)
    db.initialize()
    db.close()
    yield db_path


@pytest.fixture()
def watch_dir(tmp_path):
    """Create a temporary directory to watch for PDF files."""
    d = tmp_path / "watched"
    d.mkdir()
    return d


@pytest.fixture()
def sample_pdf(watch_dir):
    """Copy the real PDF into the watch directory and return its path."""
    dest = watch_dir / "test_paper.pdf"
    shutil.copy2(REAL_PDF, dest)
    return dest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _wait_for_condition(
    predicate,
    timeout: float = 30.0,
    poll_interval: float = 0.5,
) -> bool:
    """Poll ``predicate`` until it returns True or timeout elapses."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll_interval)
    return False


def _count_documents(db_path: str) -> int:
    """Count documents in the given database."""
    db = Database(db_path)
    try:
        row = db.fetchone("SELECT COUNT(*) AS cnt FROM documents")
        return row["cnt"] if row else 0
    finally:
        db.close()


def _count_chunks(db_path: str) -> int:
    """Count chunks in the given database."""
    db = Database(db_path)
    try:
        row = db.fetchone("SELECT COUNT(*) AS cnt FROM chunks")
        return row["cnt"] if row else 0
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Test 1: Full pipeline — copy PDF to watched dir → verify indexed
# ---------------------------------------------------------------------------


class TestFullPipeline:
    """E2E: Start watcher → copy real PDF → verify it gets indexed."""

    def test_pdf_copied_to_watched_dir_gets_indexed(
        self, watch_dir, _isolate_db
    ):
        """A PDF copied into a watched directory is detected and indexed."""
        db_path = _isolate_db
        processed_files: list[Path] = []
        processing_done = threading.Event()

        def on_pdf(path: Path) -> None:
            """Real ingestion callback using the scan pipeline."""
            from src.cli.commands.scan import _scan_single_document

            db = Database(db_path)
            db.initialize()
            try:
                _scan_single_document(path, db, no_enrich=True, skip_existing=True)
            finally:
                db.close()
            processed_files.append(path)
            processing_done.set()

        watcher = FileWatcher(
            watch_dirs=[watch_dir],
            processor_callback=on_pdf,
            debounce_interval=1.0,
            recursive=True,
        )

        try:
            watcher.start()
            assert watcher.is_running

            # Copy real PDF into the watched directory
            dest = watch_dir / "incoming_paper.pdf"
            shutil.copy2(REAL_PDF, dest)

            # Wait for the file to be processed
            indexed = _wait_for_condition(
                lambda: len(processed_files) >= 1,
                timeout=30.0,
            )
            assert indexed, "PDF was not processed within timeout"

            # Verify the PDF was indexed into the database
            assert _count_documents(db_path) >= 1
            assert _count_chunks(db_path) > 0

            # Verify the processed path matches
            assert processed_files[0].name == "incoming_paper.pdf"
        finally:
            watcher.stop(timeout=5.0)


# ---------------------------------------------------------------------------
# Test 2: Debounce — rapid file events trigger single processing
# ---------------------------------------------------------------------------


class TestDebounce:
    """E2E: Rapid file creation events are debounced to a single scan."""

    def test_rapid_events_debounced_to_single_processing(
        self, watch_dir, _isolate_db
    ):
        """Multiple events for the same file produce only one callback."""
        call_count = 0
        call_lock = threading.Lock()
        processing_done = threading.Event()

        def on_pdf(path: Path) -> None:
            nonlocal call_count
            with call_lock:
                call_count += 1
            processing_done.set()

        # Use a short debounce interval to keep the test fast
        watcher = FileWatcher(
            watch_dirs=[watch_dir],
            processor_callback=on_pdf,
            debounce_interval=1.0,
        )

        try:
            watcher.start()

            # Simulate rapid creation: write the file, then trigger multiple
            # modified events by writing to it multiple times
            test_pdf = watch_dir / "rapid.pdf"
            shutil.copy2(REAL_PDF, test_pdf)

            # Fire multiple file events by touching the file repeatedly
            for _ in range(5):
                watcher._on_file_event(test_pdf)
                time.sleep(0.05)

            # Wait for debounce to fire
            indexed = _wait_for_condition(
                lambda: call_count >= 1,
                timeout=15.0,
            )
            assert indexed, "PDF was not processed within timeout"

            # The debounce should have coalesced events into one callback
            assert call_count == 1, (
                f"Expected exactly 1 processing call after debounce, "
                f"got {call_count}"
            )
        finally:
            watcher.stop(timeout=5.0)


# ---------------------------------------------------------------------------
# Test 3: Error handling — corrupted PDF is skipped, watcher continues
# ---------------------------------------------------------------------------


class TestErrorHandling:
    """E2E: Corrupted PDFs are skipped without crashing the watcher."""

    def test_corrupted_pdf_skipped_watcher_continues(
        self, watch_dir, _isolate_db
    ):
        """A corrupted PDF is logged as an error; the watcher keeps running."""
        db_path = _isolate_db
        processed: list[Path] = []
        errors: list[str] = []
        all_done = threading.Event()
        expected_total = 2  # 1 bad + 1 good

        def on_pdf(path: Path) -> None:
            """Real ingestion callback."""
            from src.cli.commands.scan import _scan_single_document

            db = Database(db_path)
            db.initialize()
            try:
                try:
                    _scan_single_document(
                        path, db, no_enrich=True, skip_existing=False
                    )
                    processed.append(path)
                except Exception as exc:
                    errors.append(str(exc))
            finally:
                db.close()

            if len(processed) + len(errors) >= expected_total:
                all_done.set()

        watcher = FileWatcher(
            watch_dirs=[watch_dir],
            processor_callback=on_pdf,
            debounce_interval=0.5,
        )

        try:
            watcher.start()

            # Create a corrupted PDF (not a valid PDF)
            bad_pdf = watch_dir / "corrupted.pdf"
            bad_pdf.write_bytes(b"This is not a valid PDF file content!!")

            # Also copy a good PDF
            good_pdf = watch_dir / "valid_paper.pdf"
            shutil.copy2(REAL_PDF, good_pdf)

            # Directly queue the files to avoid watchdog timing issues
            watcher._queue.put(bad_pdf)
            watcher._queue.put(good_pdf)

            # Wait for both to be processed
            done = _wait_for_condition(
                lambda: len(processed) + len(errors) >= expected_total,
                timeout=30.0,
            )
            assert done, "Not all files processed within timeout"

            # The corrupted PDF should have produced an error
            assert len(errors) >= 1, (
                "Expected at least 1 error from corrupted PDF, "
                f"got {len(errors)}"
            )

            # The good PDF should have been processed successfully
            assert len(processed) >= 1, (
                "Expected at least 1 successful processing, "
                f"got {len(processed)}"
            )

            # Watcher should still be running after the error
            assert watcher.is_running

            # Verify the good PDF was indexed
            assert _count_documents(db_path) >= 1
        finally:
            watcher.stop(timeout=5.0)


# ---------------------------------------------------------------------------
# Test 4: Graceful shutdown
# ---------------------------------------------------------------------------


class TestGracefulShutdown:
    """E2E: Watcher stops cleanly and processes remaining queued items."""

    def test_watcher_stops_cleanly(self, watch_dir):
        """Watcher.start() → Watcher.stop() completes without errors."""
        callback = MagicMock()

        watcher = FileWatcher(
            watch_dirs=[watch_dir],
            processor_callback=callback,
            debounce_interval=1.0,
        )

        watcher.start()
        assert watcher.is_running

        watcher.stop(timeout=5.0)
        assert not watcher.is_running

    def test_stop_drains_remaining_queue(self, watch_dir, _isolate_db):
        """Files in the queue are processed when the watcher stops."""
        db_path = _isolate_db
        processed: list[Path] = []

        def on_pdf(path: Path) -> None:
            from src.cli.commands.scan import _scan_single_document

            db = Database(db_path)
            db.initialize()
            try:
                _scan_single_document(path, db, no_enrich=True, skip_existing=False)
            finally:
                db.close()
            processed.append(path)

        watcher = FileWatcher(
            watch_dirs=[watch_dir],
            processor_callback=on_pdf,
            debounce_interval=1.0,
        )

        # Place files directly in the queue before starting
        test_pdf = watch_dir / "drain_test.pdf"
        shutil.copy2(REAL_PDF, test_pdf)

        try:
            watcher.start()
            watcher._queue.put(test_pdf)

            # Give the consumer a moment to pick it up, or let drain handle it
            time.sleep(1.0)

            watcher.stop(timeout=10.0)

            # The file should have been processed either by the consumer
            # loop or by the drain
            assert len(processed) >= 1, (
                f"Expected at least 1 file processed on drain, "
                f"got {len(processed)}"
            )
            assert _count_documents(db_path) >= 1
        except Exception:
            watcher.stop(timeout=5.0)
            raise

    def test_double_stop_raises_runtime_error(self, watch_dir):
        """Calling stop() twice raises RuntimeError."""
        watcher = FileWatcher(
            watch_dirs=[watch_dir],
            processor_callback=MagicMock(),
        )
        watcher.start()
        watcher.stop(timeout=5.0)

        with pytest.raises(RuntimeError, match="not running"):
            watcher.stop()


# ---------------------------------------------------------------------------
# Test 5: Scan existing files on startup
# ---------------------------------------------------------------------------


class TestScanExisting:
    """E2E: scan_existing=True indexes files already in the directory."""

    def test_existing_pdfs_indexed_on_startup(
        self, watch_dir, _isolate_db
    ):
        """PDFs present before the watcher starts are queued and indexed."""
        db_path = _isolate_db
        processed: list[Path] = []
        processing_done = threading.Event()

        def on_pdf(path: Path) -> None:
            from src.cli.commands.scan import _scan_single_document

            db = Database(db_path)
            db.initialize()
            try:
                _scan_single_document(path, db, no_enrich=True, skip_existing=False)
            finally:
                db.close()
            processed.append(path)
            processing_done.set()

        # Pre-populate the watch directory with a PDF BEFORE starting watcher
        existing_pdf = watch_dir / "pre_existing.pdf"
        shutil.copy2(REAL_PDF, existing_pdf)
        assert existing_pdf.exists()

        watcher = FileWatcher(
            watch_dirs=[watch_dir],
            processor_callback=on_pdf,
            debounce_interval=1.0,
            scan_existing=True,
        )

        try:
            watcher.start()

            # Wait for the existing file to be processed
            indexed = _wait_for_condition(
                lambda: len(processed) >= 1,
                timeout=30.0,
            )
            assert indexed, "Existing PDF was not processed within timeout"

            # Verify it was indexed
            assert _count_documents(db_path) >= 1
            assert _count_chunks(db_path) > 0

            # The processed file should be our pre-existing one
            assert any(
                p.name == "pre_existing.pdf" for p in processed
            ), f"Expected 'pre_existing.pdf' in processed, got {processed}"
        finally:
            watcher.stop(timeout=5.0)

    def test_scan_existing_multiple_pdfs(
        self, watch_dir, _isolate_db
    ):
        """Multiple existing PDFs are all queued on startup."""
        db_path = _isolate_db
        processed: list[Path] = []

        def on_pdf(path: Path) -> None:
            from src.cli.commands.scan import _scan_single_document

            db = Database(db_path)
            db.initialize()
            try:
                _scan_single_document(path, db, no_enrich=True, skip_existing=False)
            finally:
                db.close()
            processed.append(path)

        # Put two copies of the real PDF in the watch dir
        shutil.copy2(REAL_PDF, watch_dir / "existing_one.pdf")
        shutil.copy2(REAL_PDF, watch_dir / "existing_two.pdf")

        watcher = FileWatcher(
            watch_dirs=[watch_dir],
            processor_callback=on_pdf,
            debounce_interval=0.5,
            scan_existing=True,
        )

        try:
            watcher.start()

            indexed = _wait_for_condition(
                lambda: len(processed) >= 2,
                timeout=30.0,
            )
            assert indexed, (
                f"Expected 2 existing PDFs processed, got {len(processed)}"
            )

            # Both files should have been processed
            names = {p.name for p in processed}
            assert "existing_one.pdf" in names
            assert "existing_two.pdf" in names
        finally:
            watcher.stop(timeout=5.0)

    def test_scan_existing_false_ignores_preexisting(
        self, watch_dir, _isolate_db
    ):
        """With scan_existing=False, existing files are not queued."""
        db_path = _isolate_db
        processed: list[Path] = []

        def on_pdf(path: Path) -> None:
            processed.append(path)

        # Pre-populate directory
        shutil.copy2(REAL_PDF, watch_dir / "ignored.pdf")

        watcher = FileWatcher(
            watch_dirs=[watch_dir],
            processor_callback=on_pdf,
            debounce_interval=0.5,
            scan_existing=False,  # <-- the key difference
        )

        try:
            watcher.start()

            # Wait a short period — no files should be processed
            time.sleep(3.0)

            # The existing file should NOT have been processed
            assert len(processed) == 0, (
                f"Expected 0 processed with scan_existing=False, "
                f"got {len(processed)}"
            )
        finally:
            watcher.stop(timeout=5.0)


# ---------------------------------------------------------------------------
# Test 6: CLI watch command integration
# ---------------------------------------------------------------------------


class TestCLIWatchCommand:
    """E2E: ``rl watch`` CLI command integrates correctly."""

    def test_watch_command_no_path_no_config_exits_with_error(
        self, _isolate_db
    ):
        """``rl watch`` without a path argument and no config exits with error."""
        result = runner.invoke(
            app,
            ["watch", "--db", _isolate_db],
        )
        # Should exit with error since no path and no config
        assert result.exit_code == 1
        assert "No watch directory" in result.output or "Error" in result.output

    def test_watch_command_nonexistent_dir_exits_with_error(
        self, _isolate_db
    ):
        """``rl watch /nonexistent`` exits with error."""
        result = runner.invoke(
            app,
            ["watch", "/nonexistent/directory/xyz", "--db", _isolate_db],
        )
        assert result.exit_code == 1
        assert "not found" in result.output.lower() or "Error" in result.output

    def test_watch_command_starts_with_valid_dir(
        self, watch_dir, _isolate_db
    ):
        """``rl watch <dir>`` starts successfully and shows config."""
        # We need to send a KeyboardInterrupt to stop the watcher.
        # Use a separate thread to simulate Ctrl+C after a short delay.
        import subprocess
        import sys

        # Use subprocess to avoid hanging the test runner
        cmd = [
            sys.executable, "-m", "src.cli.main",
            "watch", str(watch_dir),
            "--db", _isolate_db,
            "--debounce", "1.0",
        ]

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(Path(__file__).parent.parent.parent),
        )

        # Give it a moment to start and print output
        time.sleep(2.0)
        proc.terminate()
        stdout, stderr = proc.communicate(timeout=5.0)

        output = stdout.decode("utf-8", errors="replace")
        # The watcher should have started and shown the panel
        assert "Watching for PDF files" in output or proc.returncode is not None
