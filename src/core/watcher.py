"""File watcher for automatic PDF ingestion.

Monitors one or more directories for new PDF files using watchdog,
debounces rapid filesystem events, and queues files for processing
through the existing ingestion pipeline.

Usage::

    from src.core.watcher import FileWatcher

    watcher = FileWatcher(
        watch_dirs=["/path/to/pdfs"],
        processor_callback=my_ingest_function,
    )
    watcher.start()          # non-blocking (spawns observer thread)
    # ... files are automatically detected and processed ...
    watcher.stop()           # graceful shutdown

Architecture::

    ┌──────────────┐     ┌──────────────┐     ┌──────────────────┐
    │  watchdog    │────>│  debounce    │────>│ processing queue  │
    │  observer    │     │  timer       │     │ (thread-safe)     │
    └──────────────┘     └──────────────┘     └────────┬─────────┘
                                                       │
                                                       v
                                              ┌──────────────────┐
                                              │ processor callback│
                                              │ (user-supplied)  │
                                              └──────────────────┘
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from queue import Empty, Queue
from typing import Callable, Optional, Sequence

logger = logging.getLogger(__name__)


def _get_event_handler_base() -> type:
    """Return watchdog's FileSystemEventHandler base class.

    Returns a plain-object base when watchdog is not installed so that
    ``_PDFEventHandler`` can still be instantiated in tests.
    """
    try:
        from watchdog.events import FileSystemEventHandler  # type: ignore[import-untyped]

        return FileSystemEventHandler
    except ImportError:
        return object


class _PDFEventHandler(_get_event_handler_base()):  # type: ignore[misc]
    """Internal watchdog event handler that filters for PDF files.

    Inherits from ``watchdog.events.FileSystemEventHandler`` when available
    so that ``observer.schedule()`` can dispatch events correctly.
    Falls back to a plain object when watchdog is not installed (useful
    for unit-testing the handler in isolation).

    Parameters
    ----------
    on_pdf_detected:
        Callback invoked with the Path of a newly-detected PDF file.
        Called from the watchdog observer thread, so it should be
        thread-safe (e.g. ``queue.put``).
    """

    def __init__(self, on_pdf_detected: Callable[[Path], None]) -> None:
        # Call super().__init__() when the base is FileSystemEventHandler
        super().__init__()
        self._on_pdf_detected = on_pdf_detected

    # -- watchdog API methods ------------------------------------------------

    def on_created(self, event: object) -> None:
        """Handle file creation events."""
        src_path = getattr(event, "src_path", None)
        if src_path is not None and self._is_pdf(src_path):
            logger.debug("PDF created: %s", src_path)
            self._on_pdf_detected(Path(src_path))

    def on_modified(self, event: object) -> None:
        """Handle file modification events."""
        src_path = getattr(event, "src_path", None)
        if src_path is not None and self._is_pdf(src_path):
            logger.debug("PDF modified: %s", src_path)
            self._on_pdf_detected(Path(src_path))

    def on_moved(self, event: object) -> None:
        """Handle file move events (e.g. downloading into watched dir)."""
        dest_path = getattr(event, "dest_path", None)
        if dest_path is not None and self._is_pdf(dest_path):
            logger.debug("PDF moved to: %s", dest_path)
            self._on_pdf_detected(Path(dest_path))

    # -- helpers -------------------------------------------------------------

    @staticmethod
    def _is_pdf(path: str | Path) -> bool:
        """Check if a path has a ``.pdf`` extension."""
        return Path(path).suffix.lower() == ".pdf"


class FileWatcher:
    """Watches directories for new PDF files and triggers ingestion.

    Uses ``watchdog`` to monitor filesystem events.  Events are debounced
    to avoid processing a file that is still being written.  Debounced files
    are placed on a thread-safe queue and consumed by a background worker
    thread that calls the user-supplied ``processor_callback``.

    Parameters
    ----------
    watch_dirs:
        One or more directory paths to monitor.
    processor_callback:
        Callable invoked with a single ``Path`` argument for each PDF that
        is ready for processing.  This is your ingestion entry point.
    debounce_interval:
        Seconds to wait after the last filesystem event for a file before
        considering it "ready".  Prevents processing partially-written
        files.  Defaults to ``5.0``.
    recursive:
        If ``True``, monitor subdirectories recursively.
    scan_existing:
        If ``True``, scan watched directories for existing PDFs on startup
        and queue them for processing.
    batch_size:
        Maximum number of files to process in a single batch cycle.
        ``0`` means unlimited.

    Example::

        def ingest(pdf_path: Path) -> None:
            result = extract_pdf(pdf_path)
            # ... chunk, embed, index ...

        watcher = FileWatcher(
            watch_dirs=["~/papers"],
            processor_callback=ingest,
        )
        watcher.start()
    """

    def __init__(
        self,
        watch_dirs: str | Path | Sequence[str | Path],
        processor_callback: Callable[[Path], None],
        *,
        debounce_interval: float = 5.0,
        recursive: bool = True,
        scan_existing: bool = False,
        batch_size: int = 0,
    ) -> None:
        # Normalise watch_dirs to a list of Paths
        if isinstance(watch_dirs, (str, Path)):
            self._watch_dirs = [Path(watch_dirs)]
        else:
            self._watch_dirs = [Path(d) for d in watch_dirs]

        self._processor_callback = processor_callback
        self._debounce_interval = max(0.0, debounce_interval)
        self._recursive = recursive
        self._scan_existing = scan_existing
        self._batch_size = max(0, batch_size)

        # Thread-safe queue for debounced files ready for processing
        self._queue: Queue[Path] = Queue()

        # Debounce tracking: {path: last_event_timestamp}
        self._pending: dict[Path, float] = {}
        self._pending_lock = threading.Lock()

        # Internal state
        self._observer: Optional[object] = None
        self._debounce_thread: Optional[threading.Thread] = None
        self._consumer_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._started = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def watch_dirs(self) -> list[Path]:
        """Directories currently being monitored."""
        return list(self._watch_dirs)

    @property
    def debounce_interval(self) -> float:
        """Current debounce interval in seconds."""
        return self._debounce_interval

    @property
    def recursive(self) -> bool:
        """Whether subdirectories are monitored."""
        return self._recursive

    @property
    def queue_size(self) -> int:
        """Number of files currently waiting in the processing queue."""
        return self._queue.qsize()

    @property
    def is_running(self) -> bool:
        """Whether the watcher is currently active."""
        return self._started and not self._stop_event.is_set()

    def start(self) -> None:
        """Start watching directories.

        Spawns the watchdog observer, debounce timer thread, and
        consumer thread.  Returns immediately (non-blocking).

        Raises
        ------
        RuntimeError
            If the watcher is already running.
        """
        if self._started:
            raise RuntimeError("FileWatcher is already running")

        self._stop_event.clear()
        self._started = True

        # Start debounce thread
        self._debounce_thread = threading.Thread(
            target=self._debounce_loop,
            name="filewatcher-debounce",
            daemon=True,
        )
        self._debounce_thread.start()

        # Start consumer thread
        self._consumer_thread = threading.Thread(
            target=self._consumer_loop,
            name="filewatcher-consumer",
            daemon=True,
        )
        self._consumer_thread.start()

        # Start watchdog observer
        self._start_observer()

        # Optionally scan for existing files
        if self._scan_existing:
            self._scan_existing_files()

        logger.info(
            "FileWatcher started: watching %s (debounce=%.1fs, recursive=%s)",
            [str(d) for d in self._watch_dirs],
            self._debounce_interval,
            self._recursive,
        )

    def stop(self, timeout: float = 10.0) -> None:
        """Stop watching directories and wait for threads to finish.

        Parameters
        ----------
        timeout:
            Maximum seconds to wait for each background thread to join.

        Raises
        ------
        RuntimeError
            If the watcher is not running.
        """
        if not self._started:
            raise RuntimeError("FileWatcher is not running")

        logger.info("FileWatcher stopping...")
        self._stop_event.set()

        # Stop watchdog observer
        if self._observer is not None:
            try:
                self._observer.stop()  # type: ignore[union-attr]
                self._observer.join(timeout=timeout)  # type: ignore[union-attr]
            except Exception as exc:
                logger.warning("Error stopping observer: %s", exc)
            self._observer = None

        # Wait for debounce thread
        if self._debounce_thread is not None:
            self._debounce_thread.join(timeout=timeout)
            self._debounce_thread = None

        # Wait for consumer thread
        if self._consumer_thread is not None:
            self._consumer_thread.join(timeout=timeout)
            self._consumer_thread = None

        self._started = False
        logger.info("FileWatcher stopped.")

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _start_observer(self) -> None:
        """Create and start the watchdog Observer."""
        try:
            from watchdog.observers import Observer  # type: ignore[import-untyped]
        except ImportError:
            raise ImportError(
                "watchdog is required for FileWatcher. "
                "Install with: pip install watchdog"
            )

        handler = _PDFEventHandler(on_pdf_detected=self._on_file_event)
        self._observer = Observer()

        for watch_dir in self._watch_dirs:
            if not watch_dir.exists():
                logger.warning("Watch directory does not exist: %s", watch_dir)
                watch_dir.mkdir(parents=True, exist_ok=True)
                logger.info("Created watch directory: %s", watch_dir)

            self._observer.schedule(  # type: ignore[union-attr]
                handler,
                str(watch_dir),
                recursive=self._recursive,
            )

        self._observer.start()  # type: ignore[union-attr]

    def _on_file_event(self, path: Path) -> None:
        """Callback from the event handler — registers a pending file."""
        with self._pending_lock:
            self._pending[path] = time.monotonic()

    def _debounce_loop(self) -> None:
        """Background thread that checks pending files and promotes
        them to the processing queue once the debounce interval elapses."""
        while not self._stop_event.is_set():
            now = time.monotonic()
            ready: list[Path] = []

            with self._pending_lock:
                # Find files whose last event was >= debounce_interval ago
                expired_paths = [
                    p
                    for p, t in self._pending.items()
                    if (now - t) >= self._debounce_interval
                ]
                for p in expired_paths:
                    ready.append(p)
                    del self._pending[p]

            for path in ready:
                if path.exists() and path.is_file():
                    logger.info("File debounced and queued: %s", path)
                    self._queue.put(path)
                else:
                    logger.debug("Skipping non-existent file: %s", path)

            # Sleep in small increments for responsiveness
            self._stop_event.wait(timeout=0.5)

    def _consumer_loop(self) -> None:
        """Background thread that processes queued files."""
        while not self._stop_event.is_set():
            try:
                # Use a timeout so we can check the stop event periodically
                path = self._queue.get(timeout=0.5)
            except Empty:
                continue

            self._process_file(path)
            self._queue.task_done()

        # Drain remaining items on shutdown
        self._drain_queue()

    def _process_file(self, path: Path) -> None:
        """Process a single file through the user-supplied callback.

        Errors are caught and logged — the watcher continues operating.
        """
        try:
            logger.info("Processing file: %s", path)
            self._processor_callback(path)
            logger.info("Successfully processed: %s", path)
        except Exception as exc:
            logger.error("Error processing %s: %s", path, exc, exc_info=True)

    def _drain_queue(self) -> None:
        """Process any remaining items in the queue."""
        batch: list[Path] = []
        while not self._queue.empty():
            try:
                path = self._queue.get_nowait()
                batch.append(path)
            except Empty:
                break

        if not batch:
            return

        # Apply batch size limit
        if self._batch_size > 0:
            for i in range(0, len(batch), self._batch_size):
                self._process_batch(batch[i : i + self._batch_size])
        else:
            self._process_batch(batch)

    def _process_batch(self, batch: list[Path]) -> None:
        """Process a batch of files."""
        for path in batch:
            self._process_file(path)

    def _scan_existing_files(self) -> None:
        """Scan watch directories for existing PDF files and queue them."""
        count = 0
        for watch_dir in self._watch_dirs:
            if not watch_dir.exists():
                continue
            pattern = "**/*.pdf" if self._recursive else "*.pdf"
            for pdf_path in watch_dir.glob(pattern):
                if pdf_path.is_file():
                    self._queue.put(pdf_path)
                    count += 1

        if count > 0:
            logger.info("Queued %d existing PDF(s) for processing.", count)
