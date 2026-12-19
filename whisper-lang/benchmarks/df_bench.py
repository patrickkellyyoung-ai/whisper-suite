"""WHISP-465: DataFrame & CSV streaming performance benchmark.

A benchmark is only useful if it measures the real thing, so this module builds
its own dataset on disk, then times the actual `whisper_lang.stdlib.df_lib`
DataFrame and CSV reader plus a genuinely streaming reader built on `csv.reader`
and the project's own `DataFrame` type.

What it measures
----------------
* DataFrame operations -- filter, select, group/aggregate, sort, to_csv -- with
  rows/second for each, taking the median and best of repeated runs.
* CSV bulk `read_csv` vs streaming chunked read of the **same file**, including
  rows/second, MB/second and the `tracemalloc` peak of each path. The ratio
  reported is measured, never assumed.
* Streaming aggregation across chunks, checked for the same result as the bulk
  path, so the memory comparison is not comparing "fast but wrong".

Every number in the JSON report comes from a `time.perf_counter()` measurement
of that run; nothing is hard-coded.

```console
$ python benchmarks/df_bench.py --rows 20000
{ "rows": 20000, "ops": { "filter": {"median_s": ...}, ... } }
```
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import platform
import random
import statistics
import sys
import tempfile
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib import df_lib  # noqa: E402
from whisper_lang.stdlib import df_ops  # noqa: E402

COLUMNS: Tuple[str, ...] = ("id", "city", "region", "amount", "qty")
CITIES = ("austin", "berlin", "cairo", "delhi", "lima", "oslo", "tokyo", "zurich")
REGIONS = ("amer", "emea", "apac")
DEFAULT_ROWS = 20_000
DEFAULT_CHUNK = 2_000


# ------------------------------------------------------------------- dataset
def make_rows(count: int, seed: int = 465) -> List[Dict[str, Any]]:
    """Deterministic synthetic rows: same count + seed => same data, always."""
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    for index in range(count):
        city = CITIES[index % len(CITIES)]
        rows.append(
            {
                "id": index,
                "city": city,
                "region": REGIONS[index % len(REGIONS)],
                "amount": round(rng.uniform(1.0, 500.0), 2),
                "qty": rng.randint(1, 50),
            }
        )
    return rows


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Write rows with the stdlib CSV writer; returns the file size in bytes."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path.stat().st_size


# -------------------------------------------------------------------- timing
@dataclass(frozen=True)
class Timing:
    name: str
    rows: int
    repeats: int
    best_s: float
    median_s: float
    mean_s: float
    rows_per_s: float

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def time_call(
    name: str,
    fn: Callable[[], Any],
    *,
    rows: int,
    repeats: int = 3,
) -> Tuple[Timing, Any]:
    """Run ``fn`` ``repeats`` times and keep the timings plus the last result."""
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    samples: List[float] = []
    result: Any = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = fn()
        samples.append(time.perf_counter() - started)
    median = statistics.median(samples)
    return (
        Timing(
            name=name,
            rows=rows,
            repeats=repeats,
            best_s=round(min(samples), 9),
            median_s=round(median, 9),
            mean_s=round(statistics.fmean(samples), 9),
            rows_per_s=round(rows / median, 3) if median > 0 and rows else 0.0,
        ),
        result,
    )


# --------------------------------------------------- streaming CSV (real work)
def stream_csv(
    path: Path,
    chunk_size: int = DEFAULT_CHUNK,
) -> Iterator[Tuple[int, "df_lib.DataFrame"]]:
    """Yield ``(chunk_index, DataFrame)`` batches read incrementally from disk.

    Only one chunk of rows is alive at a time: the file is never slurped into a
    single string, which is exactly the property the benchmark measures.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            raise df_lib.DataFrameError("CSV input is missing a header row") from None
        batch: List[Dict[str, Any]] = []
        chunk_index = 0
        for line_no, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise df_lib.DataFrameError(
                    f"CSV row {line_no} has {len(row)} fields, expected {len(header)}"
                )
            batch.append(dict(zip(header, row)))
            if len(batch) >= chunk_size:
                yield chunk_index, df_lib.DataFrame(header, batch)
                chunk_index += 1
                batch = []
        if batch:
            yield chunk_index, df_lib.DataFrame(header, batch)


def count_streamed(path: Path, chunk_size: int = DEFAULT_CHUNK) -> int:
    """Rows seen by the streaming reader."""
    return sum(len(chunk) for _, chunk in stream_csv(path, chunk_size))


def totals_by(column: str, value_column: str, rows: Iterable[Mapping[str, Any]]) -> Dict[str, float]:
    """Sum ``value_column`` per ``column`` -- the aggregation both paths share."""
    totals: Dict[str, float] = {}
    for row in rows:
        key = str(row[column])
        totals[key] = totals.get(key, 0.0) + float(row[value_column])
    return totals


def stream_totals(path: Path, chunk_size: int = DEFAULT_CHUNK) -> Dict[str, float]:
    totals: Dict[str, float] = {}
    for _, chunk in stream_csv(path, chunk_size):
        for key, value in totals_by("city", "amount", chunk.rows).items():
            totals[key] = totals.get(key, 0.0) + value
    return totals


def _peak_bytes(fn: Callable[[], Any]) -> Tuple[int, float]:
    """Peak allocated bytes and elapsed seconds for one call."""
    tracemalloc.start()
    try:
        started = time.perf_counter()
        fn()
        elapsed = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak, elapsed


# ----------------------------------------------------------------- benchmark
def benchmark_ops(
    csv_frame: "df_lib.DataFrame",
    typed_frame: "df_lib.DataFrame",
    repeats: int = 3,
) -> Dict[str, Dict[str, Any]]:
    """Time the DataFrame operations the library exposes.

    CSV values arrive as strings, so the string-only operations run on the frame
    read from disk and the arithmetic ones run on the identically-shaped typed
    frame built with ``df_lib.from_rows`` -- exactly how a program would use it.
    """
    rows = len(csv_frame)
    city = CITIES[0]
    ops: Dict[str, Timing] = {}

    ops["filter"] = time_call(
        "filter", lambda: csv_frame.filter(city=city), rows=rows, repeats=repeats
    )[0]
    ops["select"] = time_call(
        "select", lambda: csv_frame.select("id", "amount"), rows=rows, repeats=repeats
    )[0]
    ops["group_count"] = time_call(
        "group_count",
        lambda: df_ops.group_by(csv_frame, "city").count(),
        rows=rows,
        repeats=repeats,
    )[0]
    ops["sort_text"] = time_call(
        "sort_text",
        lambda: df_ops.sort_values(csv_frame, "city"),
        rows=rows,
        repeats=repeats,
    )[0]
    ops["to_csv"] = time_call("to_csv", csv_frame.to_csv, rows=rows, repeats=repeats)[0]
    ops["aggregate"] = time_call(
        "aggregate",
        lambda: df_ops.aggregate(typed_frame, {"amount_sum": ("amount", "sum"),
                                               "qty_mean": ("qty", "mean")}),
        rows=rows,
        repeats=repeats,
    )[0]
    ops["group_sum"] = time_call(
        "group_sum",
        lambda: df_ops.group_by(typed_frame, "city").aggregate(
            {"amount_sum": ("amount", "sum"), "rows": "count"}
        ),
        rows=rows,
        repeats=repeats,
    )[0]
    ops["sort_numeric"] = time_call(
        "sort_numeric",
        lambda: df_ops.sort_values(typed_frame, "amount", ascending=False),
        rows=rows,
        repeats=repeats,
    )[0]
    return {name: timing.as_dict() for name, timing in ops.items()}


def run_csv_benchmark(
    path: Path,
    *,
    rows: int,
    chunk_size: int = DEFAULT_CHUNK,
    repeats: int = 3,
) -> Dict[str, Any]:
    """Compare bulk ``read_csv`` with the chunked streaming reader on one file."""
    size_bytes = path.stat().st_size
    size_mb = size_bytes / (1024 * 1024)

    bulk, bulk_frame = time_call("csv_bulk", lambda: df_lib.read_csv(path), rows=rows, repeats=repeats)
    streamed, streamed_count = time_call(
        "csv_stream", lambda: count_streamed(path, chunk_size), rows=rows, repeats=repeats
    )
    if len(bulk_frame) != rows or streamed_count != rows:
        raise AssertionError(f"benchmark lost rows: bulk={len(bulk_frame)} stream={streamed_count} rows={rows}")

    bulk_peak, bulk_peak_s = _peak_bytes(lambda: df_lib.read_csv(path))
    stream_peak, stream_peak_s = _peak_bytes(lambda: count_streamed(path, chunk_size))

    return {
        "file_mb": round(size_mb, 3),
        "chunk_size": chunk_size,
        "bulk": {
            **bulk.as_dict(),
            "peak_bytes": bulk_peak,
            "mb_per_s": round(size_mb / bulk.median_s, 3) if bulk.median_s else 0.0,
        },
        "stream": {
            **streamed.as_dict(),
            "peak_bytes": stream_peak,
            "mb_per_s": round(size_mb / streamed.median_s, 3) if streamed.median_s else 0.0,
        },
        "peak_ratio_bulk_over_stream": round(bulk_peak / stream_peak, 3) if stream_peak else 0.0,
        "stream_matches_bulk_peak_s": [round(bulk_peak_s, 9), round(stream_peak_s, 9)],
    }


def run_benchmark(
    rows: int = DEFAULT_ROWS,
    *,
    chunk_size: int = DEFAULT_CHUNK,
    repeats: int = 3,
    seed: int = 465,
) -> Dict[str, Any]:
    """Full benchmark on a freshly generated dataset; returns the JSON report."""
    if rows < 1:
        raise ValueError(f"rows must be >= 1, got {rows}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    generated, _ = time_call("generate_rows", lambda: make_rows(rows, seed), rows=rows, repeats=1)
    data = make_rows(rows, seed)

    with tempfile.TemporaryDirectory(prefix="df_bench_") as tmp:
        path = Path(tmp) / "dataset.csv"
        wrote, size_bytes = time_call("write_csv", lambda: write_csv(path, data), rows=rows, repeats=1)
        frame = df_lib.read_csv(path)
        if len(frame) != rows:
            raise AssertionError(f"read back {len(frame)} rows, wrote {rows}")

        typed = df_lib.from_rows(make_rows(rows, seed), columns=list(COLUMNS))
        if typed.shape != frame.shape:
            raise AssertionError(f"typed frame {typed.shape} vs csv {frame.shape}")
        ops = benchmark_ops(frame, typed, repeats=repeats)
        csv_stats = run_csv_benchmark(path, rows=rows, chunk_size=chunk_size, repeats=repeats)

        streamed_totals = stream_totals(path, chunk_size)
        bulk_totals = totals_by("city", "amount", frame.rows)
        if set(streamed_totals) != set(bulk_totals):
            raise AssertionError("streaming aggregation missed a city")
        for key, value in bulk_totals.items():
            if abs(streamed_totals[key] - value) > 1e-6:
                raise AssertionError(f"streaming total for {key}: {streamed_totals[key]} != {value}")

    return {
        "rows": rows,
        "columns": list(COLUMNS),
        "file_bytes": size_bytes,
        "chunk_size": chunk_size,
        "repeats": repeats,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "generate": generated.as_dict(),
        "write": wrote.as_dict(),
        "ops": ops,
        "csv": csv_stats,
        "streaming_aggregation": {
            "cities": len(streamed_totals),
            "matches_bulk": True,
        },
    }


def format_report(report: Mapping[str, Any]) -> str:
    """Human-readable table for the console; the JSON stays the source of truth."""
    lines = [f"df_bench: {report['rows']} rows, {report['file_bytes'] / 1024:.1f} KiB, "
             f"chunk={report['chunk_size']}, repeats={report['repeats']}"]
    lines.append("  operation          median_ms   rows/s")
    for name, stats in report["ops"].items():
        lines.append(f"  {name:<17} {stats['median_s'] * 1000:>9.2f}  {stats['rows_per_s']:>9.0f}")
    csv_stats = report["csv"]
    lines.append(
        f"  csv bulk           {csv_stats['bulk']['median_s'] * 1000:>9.2f}  "
        f"peak={csv_stats['bulk']['peak_bytes'] / 1024:.0f} KiB"
    )
    lines.append(
        f"  csv stream         {csv_stats['stream']['median_s'] * 1000:>9.2f}  "
        f"peak={csv_stats['stream']['peak_bytes'] / 1024:.0f} KiB"
    )
    lines.append(f"  peak ratio bulk/stream = {csv_stats['peak_ratio_bulk_over_stream']}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="DataFrame & CSV streaming benchmark")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", action="store_true", help="print only the JSON report")
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = run_benchmark(args.rows, chunk_size=args.chunk_size, repeats=args.repeats)
    print(json.dumps(report, indent=2) if args.json else format_report(report))
    if not args.json:
        print(f"WHISP-465 PASS rows={report['rows']} ops={len(report['ops'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
