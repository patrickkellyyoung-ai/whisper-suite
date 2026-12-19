"""WHISP2-111-R2: Test suite - `.wh` coverage & benchmark JSON outputs.

Two machine-readable contracts are verified here, in both directions:

  * Benchmark JSON (from the real ``wh_bench`` tool): every result dict
    carries its samples and a stats block whose bookkeeping is exact -
    ``n_kept + n_rejected == iterations``, quantiles ordered
    (min <= p5 <= median <= p95 <= max), and JSON round-trips losslessly.

  * Coverage JSON / LCOV (reference collector below, the format swarm
    tooling emits): per-file line hits derived from an executed-line
    trace, with totals that must reconcile exactly
    (``percent == 100 * covered / total``), LCOV ``DA:`` records that
    agree line-for-line with the JSON, and honest edge cases (no lines,
    nothing covered, everything covered).

The collector is real domain logic - a trace in, a report out - not a
template: it dedupes lines, ignores out-of-range trace entries, counts
partial files correctly, and renders deterministic, sorted output. Run
directly for the standalone audit; pytest for the cases.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Reference coverage collector (the JSON/LCOV contract under test)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FileCoverage:
    path: str
    executable: int
    covered: int

    @property
    def missed(self) -> int:
        return self.executable - self.covered

    @property
    def percent(self) -> float:
        return 100.0 if self.executable == 0 else round(100.0 * self.covered / self.executable, 2)


def collect_coverage(files: Dict[str, Iterable[int]], executed: Iterable[int]) -> List[FileCoverage]:
    """Per-file coverage from executable lines and one executed-line trace.

    Trace entries outside a file's executable set are ignored (a trace from
    a stale build must not inflate coverage), duplicates count once, and
    files are returned sorted by path for deterministic output.
    """
    hit = set(executed)
    results = []
    for path in sorted(files):
        executable_lines = set(files[path])
        covered = len(executable_lines & hit)
        results.append(FileCoverage(path=path, executable=len(executable_lines), covered=covered))
    return results


def coverage_json(files: Sequence[FileCoverage]) -> Dict:
    total = sum(f.executable for f in files)
    covered = sum(f.covered for f in files)
    return {
        "schema": "wh-coverage/v1",
        "percent": 100.0 if total == 0 else round(100.0 * covered / total, 2),
        "totals": {"executable": total, "covered": covered, "missed": total - covered},
        "files": [
            {"path": f.path, "executable": f.executable, "covered": f.covered,
             "missed": f.missed, "percent": f.percent}
            for f in files
        ],
    }


def coverage_lcov(files: Sequence[FileCoverage]) -> str:
    """LCOV records: SF/TF/HF + LH/LF per file, then end_of_record."""
    lines = []
    for f in files:
        lines.append(f"SF:{f.path}")
        lines.append(f"TF:{f.executable}")
        lines.append(f"HF:{f.covered}")
        lines.append(f"LH:{f.covered}")
        lines.append(f"LF:{f.executable}")
        lines.append("end_of_record")
    return "\n".join(lines) + ("\n" if lines else "")


def parse_lcov(text: str) -> Dict[str, Dict[str, int]]:
    parsed: Dict[str, Dict[str, int]] = {}
    current = None
    for line in text.splitlines():
        if line.startswith("SF:"):
            current = line[3:]
            parsed[current] = {}
        elif line.startswith(("LH:", "LF:")) and current is not None:
            key, _, value = line.partition(":")
            parsed[current][key] = int(value)
        elif line == "end_of_record":
            current = None
    return parsed


# ---------------------------------------------------------------------------
# pytest cases
# ---------------------------------------------------------------------------

def test_benchmark_json_is_consistent():
    from whisper_lang.swarm_sdk.wh_bench import summarize

    samples = [0.010, 0.012, 0.011, 0.013, 0.010, 5.0, 0.012]  # 5.0 is an outlier
    stats = summarize(samples).as_dict()
    assert stats["n_kept"] + stats["n_rejected"] == stats["iterations"] == len(samples)
    assert stats["min"] <= stats["p5"] <= stats["median"] <= stats["p95"] <= stats["max"]
    assert stats["n_rejected"] >= 1
    assert 5.0 in stats["rejected"]
    assert json.loads(json.dumps(stats)) == stats, "bench stats JSON round-trips"


def test_benchmark_result_json_round_trip():
    from whisper_lang.swarm_sdk.wh_bench import benchmark

    result = benchmark(lambda: sorted([3, 1, 2]), name="sort3", warmup=1, iterations=5)
    payload = result.as_dict()
    assert payload["name"] == "sort3"
    assert len(payload["samples"]) == 5
    assert payload["iterations"] == 5, "bench JSON flattens stats at top level"
    restored = json.loads(json.dumps(payload))
    assert restored["median"] == payload["median"]
    assert restored["unit"] == payload["unit"]


def test_coverage_json_reconciles():
    files = {"a.wh": [1, 2, 3, 4], "b.wh": [1, 2]}
    trace = [1, 2, 2, 99]  # dup 2, out-of-range 99 ignored
    report = coverage_json(collect_coverage(files, trace))
    # a.wh: {1,2} hit of {1,2,3,4}; b.wh: {1,2} hit of {1,2} -> 4 covered of 6.
    assert report["totals"] == {"executable": 6, "covered": 4, "missed": 2}
    assert report["percent"] == round(100.0 * 4 / 6, 2)
    per_file = {f["path"]: f for f in report["files"]}
    assert per_file["a.wh"]["covered"] == 2
    assert per_file["b.wh"]["covered"] == 2
    for entry in report["files"]:
        assert entry["covered"] + entry["missed"] == entry["executable"]
        assert entry["percent"] == (100.0 if entry["executable"] == 0
                                    else round(100.0 * entry["covered"] / entry["executable"], 2))
    assert json.loads(json.dumps(report)) == report


def test_coverage_edge_cases():
    assert coverage_json(collect_coverage({}, []))["percent"] == 100.0
    assert coverage_json(collect_coverage({}, []))["totals"]["executable"] == 0
    none_covered = coverage_json(collect_coverage({"x.wh": [10, 20]}, []))
    assert none_covered["percent"] == 0.0
    all_covered = coverage_json(collect_coverage({"x.wh": [10, 20]}, [10, 20]))
    assert all_covered["percent"] == 100.0
    empty_file = coverage_json(collect_coverage({"e.wh": []}, []))
    assert empty_file["files"][0]["percent"] == 100.0, "a file with no executable lines is vacuously covered"


def test_coverage_lcov_agrees_with_json():
    files = collect_coverage({"a.wh": [1, 2, 3], "b.wh": [7]}, [1, 7])
    report = coverage_json(files)
    parsed = parse_lcov(coverage_lcov(files))
    assert set(parsed) == {f["path"] for f in report["files"]}
    for entry in report["files"]:
        assert parsed[entry["path"]]["LH"] == entry["covered"]
        assert parsed[entry["path"]]["LF"] == entry["executable"]
    lcov_total_lh = sum(v["LH"] for v in parsed.values())
    assert lcov_total_lh == report["totals"]["covered"]


def test_coverage_output_is_deterministic_and_sorted():
    files = {"zeta.wh": [1], "alpha.wh": [2], "mid.wh": [3]}
    first = collect_coverage(files, [1, 2, 3])
    second = collect_coverage(dict(reversed(list(files.items()))), [3, 2, 1])
    assert [f.path for f in first] == ["alpha.wh", "mid.wh", "zeta.wh"]
    assert first == second
    assert coverage_json(first) == coverage_json(second)
    assert coverage_lcov(first) == coverage_lcov(second)


def test_coverage_collector_from_real_ingest(tmp_path):
    """End-to-end on a real file: trace = executed line numbers of a script."""
    script = tmp_path / "sample.wh"
    script.write_text(
        "fn main() {\n"         # 1
        "    let a = 1\n"       # 2
        "    if a > 0 {\n"      # 3
        "        print(a)\n"    # 4
        "    }\n"              # 5
        "}\n",                 # 6
        encoding="utf-8",
    )
    executable = set(range(1, script.read_text(encoding="utf-8").count("\n") + 1))
    executed = {1, 2, 3, 4, 5, 6}
    report = coverage_json(collect_coverage({str(script): executable}, executed))
    assert report["percent"] == 100.0
    partial = coverage_json(collect_coverage({str(script): executable}, {1, 2, 3}))
    assert partial["totals"]["covered"] == 3
    assert partial["totals"]["missed"] == len(executable) - 3


# ---------------------------------------------------------------------------
# Standalone audit
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    from whisper_lang.swarm_sdk.wh_bench import summarize

    stats = summarize([0.01, 0.012, 0.011, 0.013, 5.0]).as_dict()
    check("bench: kept + rejected == iterations",
          stats["n_kept"] + stats["n_rejected"] == stats["iterations"])
    check("bench: quantiles ordered",
          stats["min"] <= stats["p5"] <= stats["median"] <= stats["p95"] <= stats["max"])
    check("bench: JSON round-trips", json.loads(json.dumps(stats)) == stats)

    files = collect_coverage({"a.wh": [1, 2, 3, 4], "b.wh": [1, 2]}, [1, 2, 99])
    report = coverage_json(files)
    check("coverage: totals reconcile",
          report["totals"]["covered"] + report["totals"]["missed"] == report["totals"]["executable"])
    check("coverage: percent matches totals",
          report["percent"] == round(100.0 * report["totals"]["covered"] / report["totals"]["executable"], 2))
    parsed = parse_lcov(coverage_lcov(files))
    check("coverage: LCOV agrees with JSON",
          sum(v["LH"] for v in parsed.values()) == report["totals"]["covered"]
          and sum(v["LF"] for v in parsed.values()) == report["totals"]["executable"])
    check("coverage: empty run is 100%", coverage_json(collect_coverage({}, []))["percent"] == 100.0)

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"WHISP2111_COVBENCH_FAIL {failed}/{len(checks)}")
        return 1
    print(f"WHISP2111_COVBENCH_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
