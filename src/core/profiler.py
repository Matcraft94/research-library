"""Performance profiling and metrics collection for the ingestion pipeline.

Provides:
- :class:`Timer` — context manager for timing arbitrary code blocks.
- :class:`PipelineProfiler` — per-document pipeline stage timing.
- :class:`MetricsCollector` — aggregate stats across many documents, with
  JSON/CSV export and human-readable summaries.

Usage::

    from src.core.profiler import PipelineProfiler, MetricsCollector

    collector = MetricsCollector()

    for pdf_path in pdfs:
        profiler = PipelineProfiler(document_name=pdf_path.name)
        with profiler.stage("extraction"):
            result = extract_pdf(pdf_path)
        with profiler.stage("chunking"):
            chunks = chunk(result)
        with profiler.stage("indexing"):
            index(chunks)
        profiler.finish()
        collector.add(profiler)

    print(collector.summary())
    collector.export_json("metrics.json")
"""

from __future__ import annotations

import csv
import io
import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO


# ---------------------------------------------------------------------------
# Timer
# ---------------------------------------------------------------------------


class Timer:
    """Context manager / manual stopwatch for measuring wall-clock time.

    Examples::

        with Timer() as t:
            do_something()
        print(f"elapsed={t.elapsed:.3f}s")

        # Or manual start/stop:
        t = Timer()
        t.start()
        do_something()
        t.stop()
        print(f"elapsed={t.elapsed:.3f}s")
    """

    def __init__(self) -> None:
        self._start: float | None = None
        self._stop: float | None = None

    # -- context manager -----------------------------------------------------

    def __enter__(self) -> "Timer":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    # -- manual API ----------------------------------------------------------

    def start(self) -> None:
        """Begin timing."""
        self._start = time.perf_counter()
        self._stop = None

    def stop(self) -> None:
        """Stop timing (idempotent)."""
        if self._start is not None and self._stop is None:
            self._stop = time.perf_counter()

    # -- results -------------------------------------------------------------

    @property
    def elapsed(self) -> float:
        """Elapsed time in seconds.  Returns 0.0 if not yet started."""
        if self._start is None:
            return 0.0
        end = self._stop if self._stop is not None else time.perf_counter()
        return end - self._start

    @property
    def elapsed_ms(self) -> float:
        """Elapsed time in milliseconds."""
        return self.elapsed * 1000.0

    @property
    def running(self) -> bool:
        return self._start is not None and self._stop is None


# ---------------------------------------------------------------------------
# PipelineProfiler
# ---------------------------------------------------------------------------

# Canonical pipeline stages in order.
PIPELINE_STAGES: tuple[str, ...] = (
    "extraction",
    "chunking",
    "embedding",
    "indexing",
)


@dataclass
class PipelineProfiler:
    """Tracks per-document timing across pipeline stages.

    Use :meth:`stage` as a context manager to time each stage::

        prof = PipelineProfiler(document_name="my-paper.pdf")
        with prof.stage("extraction"):
            ...
        with prof.stage("chunking"):
            ...
        prof.finish()
    """

    document_name: str = ""
    _stage_times: dict[str, float] = field(default_factory=dict)
    _total_time: float | None = None
    _created_at: float = field(default_factory=time.perf_counter)
    _finished_at: float | None = None
    _error: str | None = None

    # -- public API ----------------------------------------------------------

    def stage(self, name: str) -> Timer:
        """Return a :class:`Timer` bound to the named stage.

        When the timer exits (either via context-manager or manual ``stop()``),
        the elapsed time is recorded under ``name``.  Calling ``stage()`` for
        the same name multiple times *accumulates* time for that stage.
        """
        timer = _StageTimer(self, name)
        return timer

    def record_stage(self, name: str, seconds: float) -> None:
        """Manually record time for a stage (useful for pre-measured values)."""
        self._stage_times[name] = self._stage_times.get(name, 0.0) + seconds

    def finish(self) -> None:
        """Mark the pipeline as finished and record total elapsed time."""
        self._finished_at = time.perf_counter()
        self._total_time = self._finished_at - self._created_at

    def set_error(self, message: str) -> None:
        """Record an error message (does not stop the profiler)."""
        self._error = message

    # -- properties ----------------------------------------------------------

    @property
    def stage_times(self) -> dict[str, float]:
        """Return a *copy* of the accumulated stage timings (seconds)."""
        return dict(self._stage_times)

    @property
    def total_time(self) -> float:
        """Total wall-clock time in seconds (0.0 if not finished)."""
        if self._total_time is not None:
            return self._total_time
        return time.perf_counter() - self._created_at

    @property
    def finished(self) -> bool:
        return self._finished_at is not None

    @property
    def error(self) -> str | None:
        return self._error

    # -- serialisation -------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict suitable for JSON."""
        return {
            "document_name": self.document_name,
            "stages": dict(self._stage_times),
            "total_time": self.total_time,
            "finished": self.finished,
            "error": self._error,
        }


class _StageTimer(Timer):
    """A :class:`Timer` that auto-registers its elapsed time with a
    :class:`PipelineProfiler` on ``stop()``."""

    def __init__(self, profiler: PipelineProfiler, stage_name: str) -> None:
        super().__init__()
        self._profiler = profiler
        self._stage_name = stage_name

    def stop(self) -> None:
        super().stop()
        if self._start is not None and self._stop is not None:
            self._profiler.record_stage(self._stage_name, self.elapsed)


# ---------------------------------------------------------------------------
# MetricsCollector
# ---------------------------------------------------------------------------


@dataclass
class MetricsCollector:
    """Aggregates :class:`PipelineProfiler` results across many documents.

    Provides statistical summaries, throughput calculations, and export to
    JSON/CSV.
    """

    profilers: list[PipelineProfiler] = field(default_factory=list)
    _start_time: float = field(default_factory=time.perf_counter)

    # -- data collection -----------------------------------------------------

    def add(self, profiler: PipelineProfiler) -> None:
        """Register a completed (or in-progress) profiler."""
        self.profilers.append(profiler)

    def reset(self) -> None:
        """Clear all collected profilers and reset the start time."""
        self.profilers.clear()
        self._start_time = time.perf_counter()

    # -- aggregate stats -----------------------------------------------------

    @property
    def document_count(self) -> int:
        return len(self.profilers)

    @property
    def finished_count(self) -> int:
        return sum(1 for p in self.profilers if p.finished)

    @property
    def error_count(self) -> int:
        return sum(1 for p in self.profilers if p.error is not None)

    def total_time(self) -> float:
        """Wall-clock time since the collector was created (or last reset)."""
        return time.perf_counter() - self._start_time

    def stage_times(self, stage: str) -> list[float]:
        """Return list of elapsed times for *stage* across all profilers."""
        return [p.stage_times.get(stage, 0.0) for p in self.profilers]

    def stage_stats(self, stage: str) -> dict[str, float | int]:
        """Compute min/max/mean/median/total for a stage."""
        times = self.stage_times(stage)
        if not times:
            return {"count": 0, "total": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0}
        return {
            "count": len(times),
            "total": sum(times),
            "min": min(times),
            "max": max(times),
            "mean": statistics.mean(times),
            "median": statistics.median(times),
        }

    def all_stage_stats(self) -> dict[str, dict[str, float | int]]:
        """Stats for every stage that has been recorded."""
        all_stages: set[str] = set()
        for p in self.profilers:
            all_stages.update(p.stage_times.keys())
        return {stage: self.stage_stats(stage) for stage in sorted(all_stages)}

    # -- throughput ----------------------------------------------------------

    def docs_per_minute(self) -> float:
        """Average throughput in documents per minute."""
        elapsed = self.total_time()
        if elapsed <= 0:
            return 0.0
        return (self.document_count / elapsed) * 60.0

    def avg_time_per_doc(self) -> float:
        """Average total time per finished document in seconds."""
        finished_times = [p.total_time for p in self.profilers if p.finished]
        if not finished_times:
            return 0.0
        return statistics.mean(finished_times)

    # -- human-readable summary ----------------------------------------------

    def summary(self) -> str:
        """Return a human-readable performance summary."""
        lines: list[str] = []
        lines.append("=" * 60)
        lines.append("  Pipeline Performance Summary")
        lines.append("=" * 60)
        lines.append(f"  Documents:  {self.document_count} "
                     f"({self.finished_count} finished, {self.error_count} errors)")
        lines.append(f"  Wall clock: {self.total_time():.2f}s")
        lines.append(f"  Throughput: {self.docs_per_minute():.1f} docs/min")
        lines.append(f"  Avg/doc:    {self.avg_time_per_doc():.3f}s")
        lines.append("")

        # Per-stage breakdown
        stage_stats = self.all_stage_stats()
        if stage_stats:
            lines.append("  Stage Breakdown:")
            lines.append(f"  {'Stage':<16} {'Total':>8} {'Avg':>8} {'Min':>8} {'Max':>8} {'Median':>8}")
            lines.append("  " + "-" * 56)
            for stage, stats in stage_stats.items():
                lines.append(
                    f"  {stage:<16} "
                    f"{stats['total']:>7.2f}s "
                    f"{stats['mean']:>7.3f}s "
                    f"{stats['min']:>7.3f}s "
                    f"{stats['max']:>7.3f}s "
                    f"{stats['median']:>7.3f}s"
                )
        lines.append("=" * 60)
        return "\n".join(lines)

    # -- export helpers ------------------------------------------------------

    def export_json(self, path: str | Path) -> None:
        """Write aggregated metrics to a JSON file."""
        path = Path(path)
        data = {
            "summary": {
                "document_count": self.document_count,
                "finished_count": self.finished_count,
                "error_count": self.error_count,
                "wall_clock_seconds": self.total_time(),
                "docs_per_minute": self.docs_per_minute(),
                "avg_time_per_doc": self.avg_time_per_doc(),
            },
            "stages": self.all_stage_stats(),
            "documents": [p.to_dict() for p in self.profilers],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False))

    def export_json_string(self) -> str:
        """Return aggregated metrics as a JSON string."""
        data = {
            "summary": {
                "document_count": self.document_count,
                "finished_count": self.finished_count,
                "error_count": self.error_count,
                "wall_clock_seconds": self.total_time(),
                "docs_per_minute": self.docs_per_minute(),
                "avg_time_per_doc": self.avg_time_per_doc(),
            },
            "stages": self.all_stage_stats(),
            "documents": [p.to_dict() for p in self.profilers],
        }
        return json.dumps(data, indent=2, ensure_ascii=False)

    def export_csv(self, path: str | Path) -> None:
        """Write per-document stage timings to a CSV file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Collect all stage names
        all_stages: set[str] = set()
        for p in self.profilers:
            all_stages.update(p.stage_times.keys())
        stage_names = sorted(all_stages)

        fieldnames = ["document_name", "total_time", "finished", "error"] + stage_names

        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for p in self.profilers:
                row: dict[str, Any] = {
                    "document_name": p.document_name,
                    "total_time": f"{p.total_time:.4f}",
                    "finished": p.finished,
                    "error": p.error or "",
                }
                for stage in stage_names:
                    row[stage] = f"{p.stage_times.get(stage, 0.0):.4f}"
                writer.writerow(row)

    def export_csv_string(self) -> str:
        """Return per-document stage timings as a CSV string."""
        all_stages: set[str] = set()
        for p in self.profilers:
            all_stages.update(p.stage_times.keys())
        stage_names = sorted(all_stages)

        fieldnames = ["document_name", "total_time", "finished", "error"] + stage_names
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for p in self.profilers:
            row: dict[str, Any] = {
                "document_name": p.document_name,
                "total_time": f"{p.total_time:.4f}",
                "finished": p.finished,
                "error": p.error or "",
            }
            for stage in stage_names:
                row[stage] = f"{p.stage_times.get(stage, 0.0):.4f}"
            writer.writerow(row)
        return buf.getvalue()
