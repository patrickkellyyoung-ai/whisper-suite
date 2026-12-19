"""WHISP-465 acceptance tests: DataFrame & CSV streaming benchmark.

The benchmark is exercised on real (small) datasets: files are written to disk,
read back with the project's own readers, and every reported number is checked
against the measurement it came from. No timing threshold is asserted, because
a speed claim must come from the run, not from a test constant.
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("df_bench", ROOT / "benchmarks" / "df_bench.py")
df_bench = importlib.util.module_from_spec(_spec)
sys.modules["df_bench"] = df_bench  # dataclasses resolve their module from sys.modules
_spec.loader.exec_module(df_bench)  # type: ignore[union-attr]

from whisper_lang.stdlib import df_lib  # noqa: E402


# ------------------------------------------------------------------- dataset
def test_make_rows_is_deterministic_and_typed():
    first = df_bench.make_rows(50)
    second = df_bench.make_rows(50)

    assert first == second
    assert len(first) == 50
    assert list(first[0]) == list(df_bench.COLUMNS)
    assert [row["id"] for row in first] == list(range(50))
    assert all(isinstance(row["amount"], float) and isinstance(row["qty"], int) for row in first)


def test_make_rows_seed_changes_the_values():
    assert df_bench.make_rows(20, seed=1) != df_bench.make_rows(20, seed=2)


def test_make_rows_rejects_negative_counts():
    with pytest.raises(ValueError, match="count must be"):
        df_bench.make_rows(-1)


def test_write_csv_round_trips_through_read_csv(tmp_path):
    rows = df_bench.make_rows(30)
    path = tmp_path / "data.csv"

    size = df_bench.write_csv(path, rows)

    assert size == path.stat().st_size and size > 0
    text = path.read_text(encoding="utf-8")
    assert text.splitlines()[0] == ",".join(df_bench.COLUMNS)
    assert len(text.splitlines()) == 31
    back = df_lib.read_csv(path)
    assert back.shape == (30, 5)
    assert back.rows[0]["city"] == rows[0]["city"]
    assert float(back.rows[0]["amount"]) == rows[0]["amount"]


# ------------------------------------------------------------------ streaming
def test_stream_csv_chunks_really_come_from_disk(tmp_path):
    path = tmp_path / "data.csv"
    df_bench.write_csv(path, df_bench.make_rows(25))

    chunks = list(df_bench.stream_csv(path, chunk_size=10))

    assert [index for index, _ in chunks] == [0, 1, 2]
    assert [len(chunk) for _, chunk in chunks] == [10, 10, 5]
    assert all(isinstance(chunk, df_lib.DataFrame) for _, chunk in chunks)
    assert sum(len(chunk) for _, chunk in chunks) == 25
    assert chunks[0][1].columns == df_bench.COLUMNS


def test_stream_csv_rejects_malformed_rows(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n3\n", encoding="utf-8")
    with pytest.raises(df_lib.DataFrameError, match="CSV row 3"):
        list(df_bench.stream_csv(path))


def test_stream_csv_rejects_a_bad_chunk_size(tmp_path):
    path = tmp_path / "data.csv"
    df_bench.write_csv(path, df_bench.make_rows(3))
    with pytest.raises(ValueError, match="chunk_size"):
        list(df_bench.stream_csv(path, chunk_size=0))


def test_streaming_totals_match_the_bulk_totals(tmp_path):
    rows = df_bench.make_rows(40)
    path = tmp_path / "data.csv"
    df_bench.write_csv(path, rows)
    frame = df_lib.read_csv(path)

    streamed = df_bench.stream_totals(path, chunk_size=7)
    bulk = df_bench.totals_by("city", "amount", frame.rows)

    assert set(streamed) == set(bulk) == set(df_bench.CITIES)
    for city, total in bulk.items():
        assert streamed[city] == pytest.approx(total)
    assert df_bench.count_streamed(path, chunk_size=7) == 40


# -------------------------------------------------------------------- timing
def test_time_call_keeps_the_measurement_it_made():
    calls = []

    def work():
        calls.append(1)
        time.sleep(0.002)  # measurable, so timing noise cannot fake the result
        return "result"

    timing, result = df_bench.time_call("work", work, rows=100, repeats=3)

    assert result == "result" and len(calls) == 3
    assert timing.repeats == 3 and timing.rows == 100
    assert timing.median_s > 0
    assert timing.best_s <= timing.median_s and timing.best_s <= timing.mean_s
    assert timing.median_s >= 0.001, "the measured work really took its sleep"
    assert timing.rows_per_s == pytest.approx(100 / timing.median_s, rel=1e-2)


def test_time_call_rejects_zero_repeats():
    with pytest.raises(ValueError, match="repeats"):
        df_bench.time_call("noop", lambda: None, rows=1, repeats=0)


# ---------------------------------------------------------------- full report
@pytest.fixture(scope="module")
def report():
    return df_bench.run_benchmark(400, chunk_size=64, repeats=2)


def test_report_has_every_section(report):
    assert report["rows"] == 400
    assert report["columns"] == list(df_bench.COLUMNS)
    assert report["file_bytes"] > 0
    assert report["chunk_size"] == 64 and report["repeats"] == 2
    assert report["generate"]["rows"] == 400 and report["write"]["rows"] == 400


def test_every_operation_was_really_timed(report):
    expected = {"filter", "select", "group_count", "sort_text", "to_csv",
                "aggregate", "group_sum", "sort_numeric"}
    assert set(report["ops"]) == expected
    for name, stats in report["ops"].items():
        assert stats["median_s"] > 0, name
        assert stats["rows"] == 400, name
        assert stats["rows_per_s"] == pytest.approx(400 / stats["median_s"], rel=1e-2), name


def test_csv_paths_read_every_row(report):
    csv_stats = report["csv"]
    assert csv_stats["bulk"]["rows"] == 400 and csv_stats["stream"]["rows"] == 400
    assert csv_stats["file_mb"] > 0
    assert csv_stats["bulk"]["mb_per_s"] > 0 and csv_stats["stream"]["mb_per_s"] > 0


def test_peak_memory_ratio_is_derived_from_measurements(report):
    csv_stats = report["csv"]
    bulk_peak = csv_stats["bulk"]["peak_bytes"]
    stream_peak = csv_stats["stream"]["peak_bytes"]

    assert bulk_peak > 0 and stream_peak > 0
    assert csv_stats["peak_ratio_bulk_over_stream"] == pytest.approx(bulk_peak / stream_peak, rel=1e-2)


def test_streaming_aggregation_agrees_with_bulk(report):
    assert report["streaming_aggregation"] == {"cities": len(df_bench.CITIES), "matches_bulk": True}


def test_report_is_json_serialisable(report):
    payload = json.loads(json.dumps(report))
    assert payload["csv"]["chunk_size"] == 64
    assert "median_s" in payload["ops"]["filter"]


def test_format_report_names_the_operations(report):
    text = df_bench.format_report(report)
    assert "df_bench: 400 rows" in text
    assert "sort_numeric" in text and "csv bulk" in text and "csv stream" in text
    assert "peak ratio" in text


# --------------------------------------------------------------------- CLI
def test_main_prints_the_pass_token(capsys):
    assert df_bench.main(["--rows", "200", "--chunk-size", "50", "--repeats", "2"]) == 0
    out = capsys.readouterr().out
    assert "WHISP-465 PASS rows=200" in out
    assert "operation" in out


def test_main_json_mode_is_machine_readable(capsys):
    assert df_bench.main(["--rows", "150", "--chunk-size", "40", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rows"] == 150
    assert payload["ops"]["select"]["rows"] == 150


def test_benchmark_validates_its_inputs():
    with pytest.raises(ValueError, match="rows must be"):
        df_bench.run_benchmark(0)
    with pytest.raises(ValueError, match="chunk_size"):
        df_bench.run_benchmark(10, chunk_size=0)


if __name__ == "__main__":
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-465 PASS")
    raise SystemExit(code)
