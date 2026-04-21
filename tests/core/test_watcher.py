"""Tests for src.core.watcher — FileWatcher with watchdog.

Covers:
- Initialization and configuration
- Event handler filtering (PDF vs non-PDF)
- Debounce logic
- Queue processing
- Error handling
- Graceful shutdown
- Existing file scan on startup
- Batch processing

All tests use mocks and temporary directories — no real filesystem
monitoring is required.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from queue import Queue
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.core.watcher import FileWatcher, _PDFEventHandler


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_watch_dir(tmp_path: Path) -> Path:
    """Create a temporary directory for watching."""
    watch_dir = tmp_path / "watch"
    watch_dir.mkdir()
    return watch_dir


@pytest.fixture
def mock_callback() -> MagicMock:
    """A mock processor callback."""
    return MagicMock()


@pytest.fixture
def watcher(tmp_watch_dir: Path, mock_callback: MagicMock) -> FileWatcher:
    """Create a FileWatcher instance (not started) for unit tests."""
    return FileWatcher(
        watch_dirs=[tmp_watch_dir],
        processor_callback=mock_callback,
        debounce_interval=0.1,  # fast for tests
    )


# ===========================================================================
# 1. Initialization tests
# ===========================================================================


class TestFileWatcherInit:
    """Tests for FileWatcher initialization and configuration."""

    def test_single_dir_string(self, mock_callback: MagicMock) -> None:
        """Accept a single directory as a string."""
        w = FileWatcher(watch_dirs="/tmp/pdfs", processor_callback=mock_callback)
        assert w.watch_dirs == [Path("/tmp/pdfs")]

    def test_single_dir_path(self, mock_callback: MagicMock) -> None:
        """Accept a single directory as a Path."""
        w = FileWatcher(watch_dirs=Path("/tmp/pdfs"), processor_callback=mock_callback)
        assert w.watch_dirs == [Path("/tmp/pdfs")]

    def test_multiple_dirs(self, mock_callback: MagicMock) -> None:
        """Accept multiple directories."""
        w = FileWatcher(
            watch_dirs=["/tmp/a", "/tmp/b"],
            processor_callback=mock_callback,
        )
        assert w.watch_dirs == [Path("/tmp/a"), Path("/tmp/b")]

    def test_default_debounce_interval(self, tmp_watch_dir: Path, mock_callback: MagicMock) -> None:
        """Default debounce interval is 5.0 seconds."""
        w = FileWatcher(watch_dirs=tmp_watch_dir, processor_callback=mock_callback)
        assert w.debounce_interval == 5.0

    def test_custom_debounce_interval(self, tmp_watch_dir: Path, mock_callback: MagicMock) -> None:
        """Custom debounce interval is respected."""
        w = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
            debounce_interval=2.0,
        )
        assert w.debounce_interval == 2.0

    def test_negative_debounce_clamped_to_zero(self, tmp_watch_dir: Path, mock_callback: MagicMock) -> None:
        """Negative debounce interval is clamped to 0."""
        w = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
            debounce_interval=-5.0,
        )
        assert w.debounce_interval == 0.0

    def test_default_recursive_true(self, tmp_watch_dir: Path, mock_callback: MagicMock) -> None:
        """Recursive monitoring defaults to True."""
        w = FileWatcher(watch_dirs=tmp_watch_dir, processor_callback=mock_callback)
        assert w.recursive is True

    def test_recursive_false(self, tmp_watch_dir: Path, mock_callback: MagicMock) -> None:
        """Recursive can be set to False."""
        w = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
            recursive=False,
        )
        assert w.recursive is False

    def test_initial_queue_size_zero(self, watcher: FileWatcher) -> None:
        """Queue starts empty."""
        assert watcher.queue_size == 0

    def test_not_running_initially(self, watcher: FileWatcher) -> None:
        """Watcher is not running before start()."""
        assert watcher.is_running is False


# ===========================================================================
# 2. Event handler tests (PDF filtering)
# ===========================================================================


class TestPDFEventHandler:
    """Tests for the internal _PDFEventHandler."""

    def _make_event(self, src_path: str, event_type: str = "created") -> MagicMock:
        """Create a mock watchdog event."""
        event = MagicMock()
        event.src_path = src_path
        event.event_type = event_type
        event.dest_path = None
        return event

    def _make_move_event(self, src_path: str, dest_path: str) -> MagicMock:
        """Create a mock move event."""
        event = MagicMock()
        event.src_path = src_path
        event.dest_path = dest_path
        event.event_type = "moved"
        return event

    def test_created_pdf_detected(self) -> None:
        """PDF creation triggers callback."""
        detected: list[Path] = []
        handler = _PDFEventHandler(on_pdf_detected=lambda p: detected.append(p))

        handler.on_created(self._make_event("/tmp/test.pdf"))
        assert detected == [Path("/tmp/test.pdf")]

    def test_created_non_pdf_ignored(self) -> None:
        """Non-PDF creation is ignored."""
        detected: list[Path] = []
        handler = _PDFEventHandler(on_pdf_detected=lambda p: detected.append(p))

        handler.on_created(self._make_event("/tmp/test.txt"))
        assert detected == []

    def test_created_docx_ignored(self) -> None:
        """Word documents are ignored."""
        detected: list[Path] = []
        handler = _PDFEventHandler(on_pdf_detected=lambda p: detected.append(p))

        handler.on_created(self._make_event("/tmp/paper.docx"))
        assert detected == []

    def test_modified_pdf_detected(self) -> None:
        """PDF modification triggers callback."""
        detected: list[Path] = []
        handler = _PDFEventHandler(on_pdf_detected=lambda p: detected.append(p))

        handler.on_modified(self._make_event("/tmp/test.pdf"))
        assert detected == [Path("/tmp/test.pdf")]

    def test_modified_non_pdf_ignored(self) -> None:
        """Non-PDF modification is ignored."""
        detected: list[Path] = []
        handler = _PDFEventHandler(on_pdf_detected=lambda p: detected.append(p))

        handler.on_modified(self._make_event("/tmp/test.png"))
        assert detected == []

    def test_moved_pdf_detected(self) -> None:
        """PDF move destination triggers callback."""
        detected: list[Path] = []
        handler = _PDFEventHandler(on_pdf_detected=lambda p: detected.append(p))

        handler.on_moved(self._make_move_event("/tmp/a.txt", "/tmp/b.pdf"))
        assert detected == [Path("/tmp/b.pdf")]

    def test_moved_non_pdf_ignored(self) -> None:
        """Move to non-PDF destination is ignored."""
        detected: list[Path] = []
        handler = _PDFEventHandler(on_pdf_detected=lambda p: detected.append(p))

        handler.on_moved(self._make_move_event("/tmp/a.pdf", "/tmp/b.txt"))
        assert detected == []

    def test_uppercase_extension_detected(self) -> None:
        """PDF with uppercase extension is detected."""
        detected: list[Path] = []
        handler = _PDFEventHandler(on_pdf_detected=lambda p: detected.append(p))

        handler.on_created(self._make_event("/tmp/test.PDF"))
        assert detected == [Path("/tmp/test.PDF")]

    def test_mixed_case_extension_detected(self) -> None:
        """PDF with mixed case extension is detected."""
        detected: list[Path] = []
        handler = _PDFEventHandler(on_pdf_detected=lambda p: detected.append(p))

        handler.on_created(self._make_event("/tmp/test.PdF"))
        assert detected == [Path("/tmp/test.PdF")]

    def test_event_without_src_path(self) -> None:
        """Event with no src_path does not crash."""
        detected: list[Path] = []
        handler = _PDFEventHandler(on_pdf_detected=lambda p: detected.append(p))

        event = MagicMock(spec=[])
        handler.on_created(event)
        assert detected == []


# ===========================================================================
# 3. Debounce logic tests
# ===========================================================================


class TestDebounceLogic:
    """Tests for the debounce mechanism."""

    def test_file_queued_after_debounce(
        self, tmp_watch_dir: Path, mock_callback: MagicMock
    ) -> None:
        """File appears in queue after debounce interval elapses."""
        watcher = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
            debounce_interval=0.1,
        )
        watcher.start()
        try:
            # Manually trigger a file event
            test_file = tmp_watch_dir / "test.pdf"
            test_file.touch()
            watcher._on_file_event(test_file)

            # Wait for debounce + processing
            time.sleep(0.6)

            # The file should have been processed
            mock_callback.assert_called_once_with(test_file)
        finally:
            watcher.stop()

    def test_multiple_events_same_file_debounced(
        self, tmp_watch_dir: Path, mock_callback: MagicMock
    ) -> None:
        """Multiple events for the same file result in single processing."""
        watcher = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
            debounce_interval=0.2,
        )
        watcher.start()
        try:
            test_file = tmp_watch_dir / "test.pdf"
            test_file.touch()

            # Fire multiple events rapidly
            for _ in range(5):
                watcher._on_file_event(test_file)
                time.sleep(0.02)

            # Wait for debounce to complete
            time.sleep(0.7)

            # Should only be called once (debounced)
            assert mock_callback.call_count == 1
        finally:
            watcher.stop()

    def test_different_files_both_queued(
        self, tmp_watch_dir: Path, mock_callback: MagicMock
    ) -> None:
        """Two different files both get queued."""
        watcher = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
            debounce_interval=0.1,
        )
        watcher.start()
        try:
            f1 = tmp_watch_dir / "a.pdf"
            f2 = tmp_watch_dir / "b.pdf"
            f1.touch()
            f2.touch()

            watcher._on_file_event(f1)
            watcher._on_file_event(f2)

            time.sleep(0.6)

            calls = {call.args[0] for call in mock_callback.call_args_list}
            assert calls == {f1, f2}
        finally:
            watcher.stop()


# ===========================================================================
# 4. Queue processing tests
# ===========================================================================


class TestQueueProcessing:
    """Tests for the processing queue and consumer thread."""

    def test_queue_accepts_files(
        self, tmp_watch_dir: Path, mock_callback: MagicMock
    ) -> None:
        """Files can be manually added to the queue."""
        watcher = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
            debounce_interval=0.1,
        )

        test_file = tmp_watch_dir / "manual.pdf"
        test_file.touch()
        watcher._queue.put(test_file)

        assert watcher.queue_size == 1

    def test_processor_callback_called(
        self, tmp_watch_dir: Path, mock_callback: MagicMock
    ) -> None:
        """Processor callback is called with file path."""
        watcher = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
            debounce_interval=0.1,
        )
        watcher.start()
        try:
            test_file = tmp_watch_dir / "test.pdf"
            test_file.touch()
            watcher._queue.put(test_file)

            # Wait for consumer to pick it up
            time.sleep(0.5)

            mock_callback.assert_called_with(test_file)
        finally:
            watcher.stop()

    def test_batch_size_respected(
        self, tmp_watch_dir: Path, mock_callback: MagicMock
    ) -> None:
        """Batch size limits processing batch count."""
        watcher = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
            debounce_interval=0.1,
            batch_size=2,
        )

        # Add files directly to the queue
        files = []
        for i in range(5):
            f = tmp_watch_dir / f"file{i}.pdf"
            f.touch()
            files.append(f)

        # Test _drain_queue with batch_size=2
        for f in files:
            watcher._queue.put(f)

        watcher._drain_queue()

        assert mock_callback.call_count == 5
        calls = {call.args[0] for call in mock_callback.call_args_list}
        assert calls == set(files)


# ===========================================================================
# 5. Error handling tests
# ===========================================================================


class TestErrorHandling:
    """Tests for error resilience."""

    @patch("src.core.watcher.FileWatcher._start_observer")
    def test_callback_exception_does_not_crash_watcher(
        self, mock_start: MagicMock, tmp_watch_dir: Path
    ) -> None:
        """Watcher continues after callback raises an exception."""
        failing_callback = MagicMock(side_effect=RuntimeError("Processing failed"))

        watcher = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=failing_callback,
            debounce_interval=0.1,
        )
        watcher.start()
        try:
            test_file = tmp_watch_dir / "bad.pdf"
            test_file.touch()
            watcher._queue.put(test_file)

            time.sleep(0.5)

            # Callback was called (and raised, but watcher survived)
            failing_callback.assert_called_with(test_file)

            # Watcher is still running
            assert watcher.is_running is True
        finally:
            watcher.stop()

    @patch("src.core.watcher.FileWatcher._start_observer")
    def test_nonexistent_file_skipped(
        self, mock_start: MagicMock, tmp_watch_dir: Path, mock_callback: MagicMock
    ) -> None:
        """Files that don't exist on disk are skipped during debounce."""
        watcher = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
            debounce_interval=0.1,
        )
        watcher.start()
        try:
            ghost = tmp_watch_dir / "ghost.pdf"
            # Don't create the file — just register the event
            watcher._on_file_event(ghost)

            time.sleep(0.5)

            # Callback should NOT have been called
            mock_callback.assert_not_called()
        finally:
            watcher.stop()

    @patch("src.core.watcher.FileWatcher._start_observer")
    def test_multiple_errors_continues_processing(
        self, mock_start: MagicMock, tmp_watch_dir: Path
    ) -> None:
        """Watcher processes subsequent files after errors."""
        processed: list[str] = []

        def flaky_callback(path: Path) -> None:
            processed.append(path.name)
            if path.name == "bad.pdf":
                raise ValueError("Bad file")

        watcher = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=flaky_callback,
            debounce_interval=0.1,
        )
        watcher.start()
        try:
            bad = tmp_watch_dir / "bad.pdf"
            good = tmp_watch_dir / "good.pdf"
            bad.touch()
            good.touch()

            watcher._queue.put(bad)
            watcher._queue.put(good)

            time.sleep(0.5)

            # Both files were attempted (order may vary)
            assert "bad.pdf" in processed
            assert "good.pdf" in processed
        finally:
            watcher.stop()


# ===========================================================================
# 6. Shutdown tests
# ===========================================================================


class TestShutdown:
    """Tests for graceful shutdown."""

    def test_stop_sets_not_running(
        self, tmp_watch_dir: Path, mock_callback: MagicMock
    ) -> None:
        """After stop(), is_running returns False."""
        watcher = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
            debounce_interval=0.1,
        )
        watcher.start()
        assert watcher.is_running is True

        watcher.stop()
        assert watcher.is_running is False

    def test_stop_twice_raises(self, tmp_watch_dir: Path, mock_callback: MagicMock) -> None:
        """Calling stop() twice raises RuntimeError."""
        watcher = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
            debounce_interval=0.1,
        )
        watcher.start()
        watcher.stop()

        with pytest.raises(RuntimeError, match="not running"):
            watcher.stop()

    def test_start_twice_raises(self, tmp_watch_dir: Path, mock_callback: MagicMock) -> None:
        """Calling start() twice raises RuntimeError."""
        watcher = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
            debounce_interval=0.1,
        )
        watcher.start()

        try:
            with pytest.raises(RuntimeError, match="already running"):
                watcher.start()
        finally:
            watcher.stop()

    def test_stop_without_start_raises(
        self, tmp_watch_dir: Path, mock_callback: MagicMock
    ) -> None:
        """Calling stop() without start() raises RuntimeError."""
        watcher = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
        )
        with pytest.raises(RuntimeError, match="not running"):
            watcher.stop()

    def test_watcher_as_context_manager_like_usage(
        self, tmp_watch_dir: Path, mock_callback: MagicMock
    ) -> None:
        """start/stop cycle works cleanly."""
        watcher = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
            debounce_interval=0.1,
        )
        watcher.start()
        assert watcher.is_running is True
        watcher.stop()
        assert watcher.is_running is False


# ===========================================================================
# 7. Existing file scan tests
# ===========================================================================


class TestExistingScan:
    """Tests for the scan_existing feature."""

    def test_scan_existing_finds_pdfs(
        self, tmp_watch_dir: Path, mock_callback: MagicMock
    ) -> None:
        """Existing PDFs are queued when scan_existing=True."""
        # Create some PDFs before starting watcher
        (tmp_watch_dir / "existing1.pdf").touch()
        (tmp_watch_dir / "existing2.pdf").touch()
        (tmp_watch_dir / "notes.txt").touch()  # should be ignored

        watcher = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
            debounce_interval=0.1,
            scan_existing=True,
        )
        watcher.start()
        try:
            time.sleep(0.5)

            calls = {call.args[0].name for call in mock_callback.call_args_list}
            assert "existing1.pdf" in calls
            assert "existing2.pdf" in calls
            # notes.txt should NOT appear
            assert all("notes.txt" not in str(call) for call in mock_callback.call_args_list)
        finally:
            watcher.stop()

    def test_scan_existing_recursive(
        self, tmp_watch_dir: Path, mock_callback: MagicMock
    ) -> None:
        """scan_existing finds PDFs in subdirectories."""
        sub = tmp_watch_dir / "subdir"
        sub.mkdir()
        (sub / "nested.pdf").touch()

        watcher = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
            debounce_interval=0.1,
            scan_existing=True,
            recursive=True,
        )
        watcher.start()
        try:
            time.sleep(0.5)

            calls = [call.args[0] for call in mock_callback.call_args_list]
            assert any(p.name == "nested.pdf" for p in calls)
        finally:
            watcher.stop()

    def test_scan_existing_disabled(
        self, tmp_watch_dir: Path, mock_callback: MagicMock
    ) -> None:
        """With scan_existing=False, existing files are not queued."""
        (tmp_watch_dir / "old.pdf").touch()

        watcher = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
            debounce_interval=0.1,
            scan_existing=False,
        )
        watcher.start()
        try:
            time.sleep(0.5)
            mock_callback.assert_not_called()
        finally:
            watcher.stop()

    def test_scan_empty_dir_no_error(
        self, tmp_watch_dir: Path, mock_callback: MagicMock
    ) -> None:
        """Scanning an empty directory doesn't cause errors."""
        watcher = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
            debounce_interval=0.1,
            scan_existing=True,
        )
        watcher.start()
        try:
            time.sleep(0.3)
            mock_callback.assert_not_called()
        finally:
            watcher.stop()


# ===========================================================================
# 8. Watchdog integration (mocked) tests
# ===========================================================================


class TestWatchdogIntegration:
    """Tests that verify watchdog observer setup (mocked)."""

    @patch("src.core.watcher.FileWatcher._start_observer")
    def test_start_creates_observer_threads(
        self, mock_start: MagicMock, tmp_watch_dir: Path, mock_callback: MagicMock
    ) -> None:
        """start() spawns debounce and consumer threads."""
        mock_start.return_value = None

        watcher = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
            debounce_interval=0.1,
        )
        watcher.start()

        try:
            assert watcher._debounce_thread is not None
            assert watcher._debounce_thread.is_alive()
            assert watcher._consumer_thread is not None
            assert watcher._consumer_thread.is_alive()
        finally:
            watcher.stop()

    @patch("src.core.watcher.FileWatcher._start_observer")
    def test_stop_cleans_up_threads(
        self, mock_start: MagicMock, tmp_watch_dir: Path, mock_callback: MagicMock
    ) -> None:
        """After stop(), background threads are cleaned up."""
        mock_start.return_value = None

        watcher = FileWatcher(
            watch_dirs=tmp_watch_dir,
            processor_callback=mock_callback,
            debounce_interval=0.1,
        )
        watcher.start()
        watcher.stop()

        assert watcher._debounce_thread is None
        assert watcher._consumer_thread is None
