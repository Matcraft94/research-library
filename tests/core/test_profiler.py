"""Tests for src.core.profiler — Timer, PipelineProfiler, MetricsCollector.

Covers:
- Timer accuracy (context manager + manual start/stop)
- PipelineProfiler stage accumulation and serialisation
- MetricsCollector aggregation, throughput, and export (JSON, CSV)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from src.core.profiler import (
    MetricsCollector,
    PipelineProfiler,
    Timer,
    PIPELINE_STAGES,
)


# ---------------------------------------------------------------------------
# Timer tests
# ---------------------------------------------------------------------------


class TestTimer:
    """Unit tests for the Timer context manager."""

    def test_context_manager_measures_elapsed(self) -> None:
        """Timer used as context manager should record positive elapsed time."""
        with Timer() as t:
            time.sleep(0.05)  # 50 ms
        assert t.elapsed >= 0.04  # allow slight scheduling jitter
        assert t.elapsed < 1.0  # sanity upper bound

    def test_elapsed_ms(self) -> None:
        """elapsed_ms should return milliseconds."""
        with Timer() as t:
            time.sleep(0.05)
        assert t.elapsed_ms >= 40.0
        assert t.elapsed_ms < 1000.0

    def test_elapsed_before_start_is_zero(self) -> None:
        """Timer that hasn't started should report 0 elapsed."""
        t = Timer()
        assert t.elapsed == 0.0
        assert t.elapsed_ms == 0.0

    def test_manual_start_stop(self) -> None:
        """Manual start/stop should measure elapsed time."""
        t = Timer()
        t.start()
        time.sleep(0.05)
        t.stop()
        assert t.elapsed >= 0.04
        assert not t.running

    def test_running_property(self) -> None:
        """Timer.running should be True between start and stop."""
        t = Timer()
        assert not t.running
        t.start()
        assert t.running
        t.stop()
        assert not t.running

    def test_stop_is_idempotent(self) -> None:
        """Calling stop() twice should not change the elapsed time."""
        t = Timer()
        t.start()
        time.sleep(0.02)
        t.stop()
        first = t.elapsed
        time.sleep(0.05)
        t.stop()
        second = t.elapsed
        assert second == first  # no change after second stop

    def test_elapsed_while_running(self) -> None:
        """While running, elapsed should return time since start (not 0)."""
        t = Timer()
        t.start()
        time.sleep(0.03)
        current = t.elapsed
        assert current >= 0.02  # should have advanced
        assert t.running
        t.stop()


# ---------------------------------------------------------------------------
# PipelineProfiler tests
# ---------------------------------------------------------------------------


class TestPipelineProfiler:
    """Unit tests for the PipelineProfiler."""

    def test_stage_records_time(self) -> None:
        """stage() context manager should record positive time."""
        prof = PipelineProfiler(document_name="test.pdf")
        with prof.stage("extraction"):
            time.sleep(0.02)
        assert prof.stage_times["extraction"] >= 0.01

    def test_stage_accumulates(self) -> None:
        """Calling stage() for the same name twice should accumulate."""
        prof = PipelineProfiler(document_name="test.pdf")
        with prof.stage("extraction"):
            time.sleep(0.02)
        with prof.stage("extraction"):
            time.sleep(0.02)
        assert prof.stage_times["extraction"] >= 0.03  # accumulated

    def test_multiple_stages(self) -> None:
        """Multiple different stages should be tracked independently."""
        prof = PipelineProfiler(document_name="test.pdf")
        with prof.stage("extraction"):
            time.sleep(0.02)
        with prof.stage("chunking"):
            time.sleep(0.01)
        with prof.stage("indexing"):
            time.sleep(0.01)

        assert "extraction" in prof.stage_times
        assert "chunking" in prof.stage_times
        assert "indexing" in prof.stage_times
        assert prof.stage_times["extraction"] >= prof.stage_times["chunking"]

    def test_record_stage_manual(self) -> None:
        """record_stage() should set time for a stage directly."""
        prof = PipelineProfiler(document_name="test.pdf")
        prof.record_stage("embedding", 1.5)
        assert prof.stage_times["embedding"] == 1.5

    def test_record_stage_accumulates(self) -> None:
        """record_stage() should accumulate on repeated calls."""
        prof = PipelineProfiler(document_name="test.pdf")
        prof.record_stage("embedding", 1.0)
        prof.record_stage("embedding", 0.5)
        assert prof.stage_times["embedding"] == 1.5

    def test_finish_sets_total_time(self) -> None:
        """finish() should set total_time to a positive value."""
        prof = PipelineProfiler(document_name="test.pdf")
        with prof.stage("extraction"):
            time.sleep(0.01)
        prof.finish()
        assert prof.finished
        assert prof.total_time >= 0.01

    def test_total_time_before_finish(self) -> None:
        """total_time before finish() should return time since creation."""
        prof = PipelineProfiler(document_name="test.pdf")
        time.sleep(0.02)
        assert prof.total_time >= 0.01
        assert not prof.finished

    def test_to_dict(self) -> None:
        """to_dict() should return a serialisable dict."""
        prof = PipelineProfiler(document_name="test.pdf")
        with prof.stage("extraction"):
            pass
        prof.finish()
        d = prof.to_dict()
        assert d["document_name"] == "test.pdf"
        assert "extraction" in d["stages"]
        assert d["finished"] is True
        assert d["error"] is None

    def test_error_tracking(self) -> None:
        """set_error() should store an error message."""
        prof = PipelineProfiler(document_name="test.pdf")
        prof.set_error("extraction failed: corrupt PDF")
        assert prof.error == "extraction failed: corrupt PDF"
        d = prof.to_dict()
        assert d["error"] == "extraction failed: corrupt PDF"

    def test_stage_times_returns_copy(self) -> None:
        """Mutating the returned stage_times should not affect the profiler."""
        prof = PipelineProfiler(document_name="test.pdf")
        prof.record_stage("extraction", 1.0)
        times = prof.stage_times
        times["extraction"] = 999.0  # mutate
        assert prof.stage_times["extraction"] == 1.0  # unchanged


# ---------------------------------------------------------------------------
# MetricsCollector tests
# ---------------------------------------------------------------------------


class TestMetricsCollector:
    """Unit tests for the MetricsCollector."""

    @staticmethod
    def _make_profiler(name: str, stages: dict[str, float]) -> PipelineProfiler:
        """Helper: create a finished profiler with given stage times."""
        prof = PipelineProfiler(document_name=name)
        for stage, seconds in stages.items():
            prof.record_stage(stage, seconds)
        prof.finish()
        return prof

    def test_add_and_count(self) -> None:
        """add() should increase document_count."""
        mc = MetricsCollector()
        assert mc.document_count == 0
        mc.add(self._make_profiler("a.pdf", {"extraction": 0.5}))
        assert mc.document_count == 1
        mc.add(self._make_profiler("b.pdf", {"extraction": 0.3}))
        assert mc.document_count == 2

    def test_finished_count(self) -> None:
        """Only finished profilers should be counted."""
        mc = MetricsCollector()
        mc.add(self._make_profiler("a.pdf", {"extraction": 0.5}))
        # Unfinished profiler
        prof = PipelineProfiler(document_name="b.pdf")
        prof.record_stage("extraction", 0.3)
        mc.add(prof)
        assert mc.finished_count == 1

    def test_error_count(self) -> None:
        """Profilers with errors should be counted."""
        mc = MetricsCollector()
        p1 = self._make_profiler("a.pdf", {"extraction": 0.5})
        p2 = self._make_profiler("b.pdf", {"extraction": 0.3})
        p2.set_error("failed")
        mc.add(p1)
        mc.add(p2)
        assert mc.error_count == 1

    def test_stage_times(self) -> None:
        """stage_times() should return per-document times for a stage."""
        mc = MetricsCollector()
        mc.add(self._make_profiler("a.pdf", {"extraction": 0.5}))
        mc.add(self._make_profiler("b.pdf", {"extraction": 0.3}))
        times = mc.stage_times("extraction")
        assert times == [0.5, 0.3]

    def test_stage_stats(self) -> None:
        """stage_stats() should compute min/max/mean/median/total."""
        mc = MetricsCollector()
        mc.add(self._make_profiler("a.pdf", {"extraction": 0.5}))
        mc.add(self._make_profiler("b.pdf", {"extraction": 0.3}))
        mc.add(self._make_profiler("c.pdf", {"extraction": 0.4}))
        stats = mc.stage_stats("extraction")
        assert stats["count"] == 3
        assert stats["total"] == pytest.approx(1.2)
        assert stats["min"] == pytest.approx(0.3)
        assert stats["max"] == pytest.approx(0.5)
        assert stats["mean"] == pytest.approx(0.4)
        assert stats["median"] == pytest.approx(0.4)

    def test_stage_stats_empty(self) -> None:
        """stage_stats() on missing stage should return zeros."""
        mc = MetricsCollector()
        stats = mc.stage_stats("nonexistent")
        assert stats["count"] == 0
        assert stats["total"] == 0.0

    def test_all_stage_stats(self) -> None:
        """all_stage_stats() should cover all recorded stages."""
        mc = MetricsCollector()
        mc.add(self._make_profiler("a.pdf", {"extraction": 0.5, "chunking": 0.2}))
        mc.add(self._make_profiler("b.pdf", {"extraction": 0.3, "chunking": 0.1}))
        all_stats = mc.all_stage_stats()
        assert "chunking" in all_stats
        assert "extraction" in all_stats

    def test_docs_per_minute(self) -> None:
        """docs_per_minute() should return positive throughput."""
        mc = MetricsCollector()
        # Add a profiler, wait a bit, then check throughput
        mc.add(self._make_profiler("a.pdf", {"extraction": 0.5}))
        time.sleep(0.05)
        dpm = mc.docs_per_minute()
        assert dpm > 0

    def test_avg_time_per_doc(self) -> None:
        """avg_time_per_doc() should compute mean of finished profilers."""
        mc = MetricsCollector()
        mc.add(self._make_profiler("a.pdf", {"extraction": 0.5}))
        mc.add(self._make_profiler("b.pdf", {"extraction": 0.3}))
        avg = mc.avg_time_per_doc()
        assert avg > 0

    def test_avg_time_per_doc_no_finished(self) -> None:
        """avg_time_per_doc() with no finished profilers should return 0."""
        mc = MetricsCollector()
        assert mc.avg_time_per_doc() == 0.0

    def test_summary_output(self) -> None:
        """summary() should return a non-empty string with key info."""
        mc = MetricsCollector()
        mc.add(self._make_profiler("a.pdf", {"extraction": 0.5, "chunking": 0.2}))
        mc.add(self._make_profiler("b.pdf", {"extraction": 0.3, "chunking": 0.1}))
        text = mc.summary()
        assert "Pipeline Performance Summary" in text
        assert "extraction" in text
        assert "chunking" in text
        assert "docs/min" in text

    def test_reset(self) -> None:
        """reset() should clear all profilers."""
        mc = MetricsCollector()
        mc.add(self._make_profiler("a.pdf", {"extraction": 0.5}))
        assert mc.document_count == 1
        mc.reset()
        assert mc.document_count == 0


# ---------------------------------------------------------------------------
# Export tests
# ---------------------------------------------------------------------------


class TestMetricsExport:
    """Tests for JSON and CSV export."""

    @staticmethod
    def _make_profiler(name: str, stages: dict[str, float]) -> PipelineProfiler:
        prof = PipelineProfiler(document_name=name)
        for stage, seconds in stages.items():
            prof.record_stage(stage, seconds)
        prof.finish()
        return prof

    def test_export_json_file(self, tmp_path: Path) -> None:
        """export_json() should write valid JSON with expected structure."""
        mc = MetricsCollector()
        mc.add(self._make_profiler("a.pdf", {"extraction": 0.5, "chunking": 0.2}))
        mc.add(self._make_profiler("b.pdf", {"extraction": 0.3, "chunking": 0.1}))

        out_path = tmp_path / "metrics.json"
        mc.export_json(out_path)

        assert out_path.exists()
        data = json.loads(out_path.read_text())
        assert "summary" in data
        assert "stages" in data
        assert "documents" in data
        assert data["summary"]["document_count"] == 2
        assert len(data["documents"]) == 2

    def test_export_json_string(self) -> None:
        """export_json_string() should return valid JSON."""
        mc = MetricsCollector()
        mc.add(self._make_profiler("a.pdf", {"extraction": 0.5}))
        text = mc.export_json_string()
        data = json.loads(text)
        assert data["summary"]["document_count"] == 1

    def test_export_csv_file(self, tmp_path: Path) -> None:
        """export_csv() should write CSV with headers and rows."""
        mc = MetricsCollector()
        mc.add(self._make_profiler("a.pdf", {"extraction": 0.5, "chunking": 0.2}))
        mc.add(self._make_profiler("b.pdf", {"extraction": 0.3, "chunking": 0.1}))

        out_path = tmp_path / "metrics.csv"
        mc.export_csv(out_path)

        assert out_path.exists()
        content = out_path.read_text()
        lines = content.strip().split("\n")
        assert len(lines) == 3  # header + 2 rows
        # Check header
        header = lines[0]
        assert "document_name" in header
        assert "extraction" in header
        assert "chunking" in header

    def test_export_csv_string(self) -> None:
        """export_csv_string() should return valid CSV."""
        mc = MetricsCollector()
        mc.add(self._make_profiler("a.pdf", {"extraction": 0.5}))
        csv_text = mc.export_csv_string()
        lines = csv_text.strip().split("\n")
        assert len(lines) == 2  # header + 1 row
        assert "extraction" in lines[0]

    def test_json_creates_parent_dirs(self, tmp_path: Path) -> None:
        """export_json() should create parent directories."""
        mc = MetricsCollector()
        mc.add(self._make_profiler("a.pdf", {"extraction": 0.1}))
        out_path = tmp_path / "subdir" / "nested" / "metrics.json"
        mc.export_json(out_path)
        assert out_path.exists()

    def test_csv_creates_parent_dirs(self, tmp_path: Path) -> None:
        """export_csv() should create parent directories."""
        mc = MetricsCollector()
        mc.add(self._make_profiler("a.pdf", {"extraction": 0.1}))
        out_path = tmp_path / "subdir" / "metrics.csv"
        mc.export_csv(out_path)
        assert out_path.exists()

    def test_export_json_includes_errors(self, tmp_path: Path) -> None:
        """export_json should include error info in document records."""
        mc = MetricsCollector()
        p = self._make_profiler("bad.pdf", {"extraction": 0.1})
        p.set_error("corrupt PDF")
        mc.add(p)
        data = json.loads(mc.export_json_string())
        assert data["summary"]["error_count"] == 1
        assert data["documents"][0]["error"] == "corrupt PDF"


# ---------------------------------------------------------------------------
# Integration: full pipeline simulation
# ---------------------------------------------------------------------------


class TestProfilerIntegration:
    """End-to-end test simulating a full profiling session."""

    def test_full_pipeline_simulation(self) -> None:
        """Simulate profiling 3 documents through the pipeline."""
        collector = MetricsCollector()

        for i, name in enumerate(["a.pdf", "b.pdf", "c.pdf"]):
            prof = PipelineProfiler(document_name=name)

            with prof.stage("extraction"):
                time.sleep(0.01)
            with prof.stage("chunking"):
                time.sleep(0.01)
            with prof.stage("indexing"):
                time.sleep(0.01)

            prof.finish()
            collector.add(prof)

        assert collector.document_count == 3
        assert collector.finished_count == 3
        assert collector.error_count == 0

        # All 3 stages should have stats
        stats = collector.all_stage_stats()
        assert "extraction" in stats
        assert "chunking" in stats
        assert "indexing" in stats

        # Throughput should be positive
        assert collector.docs_per_minute() > 0
        assert collector.avg_time_per_doc() > 0

        # Summary should be non-empty
        summary = collector.summary()
        assert len(summary) > 50

    def test_pipeline_with_partial_failure(self) -> None:
        """Simulate a pipeline where one document fails."""
        collector = MetricsCollector()

        # Successful doc
        p1 = PipelineProfiler(document_name="good.pdf")
        with p1.stage("extraction"):
            time.sleep(0.01)
        with p1.stage("chunking"):
            time.sleep(0.01)
        p1.finish()
        collector.add(p1)

        # Failed doc
        p2 = PipelineProfiler(document_name="bad.pdf")
        with p2.stage("extraction"):
            time.sleep(0.01)
        p2.set_error("extraction failed: corrupt PDF")
        p2.finish()
        collector.add(p2)

        assert collector.document_count == 2
        assert collector.finished_count == 2
        assert collector.error_count == 1

        # Export should include error info
        data = json.loads(collector.export_json_string())
        bad_doc = [d for d in data["documents"] if d["document_name"] == "bad.pdf"][0]
        assert bad_doc["error"] == "extraction failed: corrupt PDF"
