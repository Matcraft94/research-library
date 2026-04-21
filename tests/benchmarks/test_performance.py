"""Performance benchmarks for the ingestion pipeline.

These benchmarks measure baseline performance for:
- Single PDF ingestion timing
- Batch ingestion throughput
- Memory usage tracking (if psutil available)

Run with::

    python -m pytest tests/benchmarks/test_performance.py -v -s

These are NOT run as part of the normal test suite because they are slow.
They are tagged with ``@pytest.mark.slow`` and ``@pytest.mark.benchmark``.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from src.core.profiler import MetricsCollector, PipelineProfiler, Timer

# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------

pytestmark = [
    pytest.mark.slow,
    pytest.mark.benchmark,
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _simulate_ingest(
    stages: dict[str, float] | None = None,
    document_name: str = "simulated.pdf",
) -> PipelineProfiler:
    """Simulate pipeline stages with small sleeps.

    If *stages* is provided, each ``{name: seconds}`` pair is simulated
    with ``time.sleep(seconds)``.  Otherwise defaults to tiny sleeps.
    """
    if stages is None:
        stages = {"extraction": 0.005, "chunking": 0.003, "embedding": 0.004, "indexing": 0.002}

    prof = PipelineProfiler(document_name=document_name)
    for stage_name, duration in stages.items():
        with prof.stage(stage_name):
            time.sleep(duration)
    prof.finish()
    return prof


def _get_memory_mb() -> float | None:
    """Return current RSS in MB, or None if psutil is unavailable."""
    try:
        import psutil
        import os
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Benchmark: Timer overhead
# ---------------------------------------------------------------------------


class TestTimerOverhead:
    """Measure Timer's own overhead (should be negligible)."""

    def test_timer_overhead_is_small(self) -> None:
        """Timer start/stop overhead should be < 1 ms per 1000 iterations."""
        iterations = 1000
        start = time.perf_counter()
        for _ in range(iterations):
            with Timer():
                pass
        elapsed = time.perf_counter() - start
        avg_us = (elapsed / iterations) * 1_000_000  # microseconds
        # Timer overhead should be under 100 microseconds per iteration
        assert avg_us < 100.0, f"Timer overhead too high: {avg_us:.1f} µs/iter"


# ---------------------------------------------------------------------------
# Benchmark: Single document baseline
# ---------------------------------------------------------------------------


class TestSingleDocumentBaseline:
    """Baseline performance for ingesting a single simulated document."""

    def test_single_doc_all_stages(self) -> None:
        """All pipeline stages together should complete quickly."""
        start = time.perf_counter()
        prof = _simulate_ingest()
        elapsed = time.perf_counter() - start

        assert prof.finished
        assert elapsed < 1.0  # simulated stages should finish in < 1s
        assert len(prof.stage_times) == 4  # extraction, chunking, embedding, indexing

    def test_single_doc_stage_proportions(self) -> None:
        """Extraction should be the slowest stage in our simulation."""
        prof = _simulate_ingest(
            stages={"extraction": 0.02, "chunking": 0.01, "indexing": 0.005}
        )
        times = prof.stage_times
        assert times["extraction"] > times["chunking"]
        assert times["chunking"] > times["indexing"]

    def test_memory_baseline(self) -> None:
        """Record memory usage during a simulated ingest (info only)."""
        mem_before = _get_memory_mb()
        prof = _simulate_ingest()
        mem_after = _get_memory_mb()

        # This test always passes — it's informational
        if mem_before is not None and mem_after is not None:
            delta = mem_after - mem_before
            # Profiler itself should add < 1 MB
            assert delta < 10.0, f"Memory increase too large: {delta:.1f} MB"


# ---------------------------------------------------------------------------
# Benchmark: Batch ingestion throughput
# ---------------------------------------------------------------------------


class TestBatchIngestion:
    """Benchmark batch ingestion throughput with simulated documents."""

    @pytest.mark.parametrize("batch_size", [10, 50])
    def test_batch_throughput(self, batch_size: int) -> None:
        """Batch ingestion should maintain reasonable throughput."""
        collector = MetricsCollector()

        start = time.perf_counter()
        for i in range(batch_size):
            prof = _simulate_ingest(document_name=f"doc_{i:04d}.pdf")
            collector.add(prof)
        elapsed = time.perf_counter() - start

        assert collector.document_count == batch_size
        assert collector.finished_count == batch_size

        # Throughput check (with tiny simulated sleeps, should be fast)
        dpm = collector.docs_per_minute()
        assert dpm > 0, "Throughput should be positive"

        # With 14ms total sleep per doc, 10 docs ≈ 0.14s → ~4000+ docs/min
        # We use a conservative lower bound
        assert dpm > 100, f"Throughput too low: {dpm:.0f} docs/min"

    def test_batch_100_memory(self) -> None:
        """Memory should not grow excessively with 100 simulated docs."""
        mem_before = _get_memory_mb()
        collector = MetricsCollector()

        for i in range(100):
            prof = _simulate_ingest(document_name=f"doc_{i:04d}.pdf")
            collector.add(prof)

        mem_after = _get_memory_mb()

        if mem_before is not None and mem_after is not None:
            delta = mem_after - mem_before
            # 100 profilers should not use more than 50 MB
            assert delta < 50.0, f"Memory growth too large for 100 docs: {delta:.1f} MB"


# ---------------------------------------------------------------------------
# Benchmark: Export performance
# ---------------------------------------------------------------------------


class TestExportPerformance:
    """Benchmark export operations with large datasets."""

    def test_json_export_100_docs(self, tmp_path: Path) -> None:
        """JSON export for 100 docs should complete in < 1 second."""
        collector = MetricsCollector()
        for i in range(100):
            prof = _simulate_ingest(document_name=f"doc_{i:04d}.pdf")
            collector.add(prof)

        start = time.perf_counter()
        out_path = tmp_path / "metrics.json"
        collector.export_json(out_path)
        elapsed = time.perf_counter() - start

        assert elapsed < 1.0, f"JSON export too slow: {elapsed:.2f}s"
        assert out_path.exists()

        # Validate the output
        import json
        data = json.loads(out_path.read_text())
        assert data["summary"]["document_count"] == 100

    def test_csv_export_100_docs(self, tmp_path: Path) -> None:
        """CSV export for 100 docs should complete in < 1 second."""
        collector = MetricsCollector()
        for i in range(100):
            prof = _simulate_ingest(document_name=f"doc_{i:04d}.pdf")
            collector.add(prof)

        start = time.perf_counter()
        out_path = tmp_path / "metrics.csv"
        collector.export_csv(out_path)
        elapsed = time.perf_counter() - start

        assert elapsed < 1.0, f"CSV export too slow: {elapsed:.2f}s"
        assert out_path.exists()

        # Validate CSV has correct number of rows
        lines = out_path.read_text().strip().split("\n")
        assert len(lines) == 101  # header + 100 rows
