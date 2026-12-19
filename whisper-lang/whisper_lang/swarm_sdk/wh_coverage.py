"""Line coverage for `.wh` programs with LCOV and JSON reports (WHISP2-097-R2).

How it works:
  1. `instrument` finds the executable lines of a .wh file (statement lines at
     bracket depth zero; fn headers, imports, else/elif/except/finally and
     continuation lines are not executable) and writes a copy in which each of
     them is preceded by `cov.hit("<file id>", <original line>)`.
  2. `run_instrumented` runs that copy through the real Whisper CLI. The probe
     module wh_cover_rt counts hits and writes them as JSON at exit, including
     when the program exits through a failed assertion.
  3. `to_lcov` and `to_json` report executable lines against hit lines.

Limits, stated rather than hidden: triple-quoted strings are refused; a block
header with an inline body (`if x: return y`) counts as one executable line;
coverage is per statement line, not per branch.

Usage:
  python -I wh_coverage.py                       self-check, prints WHISP2_097_OK
  python -I wh_coverage.py run FILE.wh [--lcov OUT] [--json OUT]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

PASS_TOKEN = "WHISP2_097_OK"
PROJECT_ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang")
RUNTIME_IMPORT = "pyimport whisper_lang.swarm_sdk.wh_cover_rt as cov"
_DECLARATION_WORDS = {"fn", "pyimport", "import", "from"}
_CONTINUATION_WORDS = {"else", "elif", "except", "finally"}


class CoverageError(ValueError):
    """Raised for sources the instrumenter cannot handle safely."""


@dataclass
class CoverageReport:
    path: str
    executable: list[int]
    hits: dict[int, int] = field(default_factory=dict)

    @property
    def hit_lines(self) -> list[int]:
        return [n for n in self.executable if self.hits.get(n, 0) > 0]

    @property
    def uncovered(self) -> list[int]:
        return [n for n in self.executable if self.hits.get(n, 0) == 0]

    @property
    def percent(self) -> float:
        if not self.executable:
            return 100.0
        return round(100.0 * len(self.hit_lines) / len(self.executable), 2)


def _blank_code(raw: str) -> str:
    """Return the line's code with comments removed and string contents blanked."""
    out = []
    in_string = False
    quote = ""
    i = 0
    while i < len(raw):
        ch = raw[i]
        if in_string:
            if ch == "\\":
                out.append("  ")
                i += 2
                continue
            if ch == quote:
                in_string = False
                out.append(ch)
            else:
                out.append(" ")
        elif ch in ("\"", "'"):
            in_string = True
            quote = ch
            out.append(ch)
        elif ch == "#":
            break
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def scan(source: str) -> list[tuple[int, str, bool]]:
    """Per line: (1-based number, indentation, executable?)."""
    if '"""' in source or "'''" in source:
        raise CoverageError("triple-quoted strings are not supported by the instrumenter")
    result = []
    depth = 0
    for number, raw in enumerate(source.splitlines(), start=1):
        code = _blank_code(raw)
        stripped = code.strip()
        indent = raw[: len(raw) - len(raw.lstrip())]
        first = stripped.split()[0].rstrip(":") if stripped else ""
        executable = (
            depth == 0
            and stripped != ""
            and not stripped.startswith("@")
            and first not in _DECLARATION_WORDS
            and first not in _CONTINUATION_WORDS
        )
        result.append((number, indent, executable))
        depth += sum(code.count(c) for c in "([{") - sum(code.count(c) for c in ")]}")
        if depth < 0:
            raise CoverageError(f"line {number}: unbalanced brackets")
    return result


def executable_lines(source: str) -> list[int]:
    return [number for number, _indent, executable in scan(source) if executable]


def instrument(source: str, file_id: str = "f0") -> str:
    """Return the instrumented source: runtime import first, then probes before each executable line."""
    if not file_id.isalnum():
        raise CoverageError("file id must be alphanumeric")
    out = [RUNTIME_IMPORT]
    original = source.splitlines()
    for number, indent, executable in scan(source):
        if executable:
            out.append(f'{indent}cov.hit("{file_id}", {number})')
        out.append(original[number - 1])
    return "\n".join(out) + "\n"


def run_instrumented(wh_path: str | Path, project_root: str | Path = PROJECT_ROOT,
                     extra_env: Optional[dict] = None) -> tuple[int, str, dict[int, int], list[int]]:
    """Run an instrumented copy of `wh_path`. Returns (exit code, output, hits, executable lines)."""
    source = Path(wh_path).read_text(encoding="utf-8")
    executable = executable_lines(source)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        copy = Path(tmp) / "instrumented.wh"
        copy.write_text(instrument(source), encoding="utf-8")
        hits_path = Path(tmp) / "hits.json"
        env = dict(os.environ)
        env["WH_COVER_OUT"] = str(hits_path)
        env.update(extra_env or {})
        run = subprocess.run(
            [sys.executable, "-m", "whisper_lang.cli.main", "run", str(copy)],
            cwd=str(project_root), env=env, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, check=False, timeout=300,
        )
        raw_hits = json.loads(hits_path.read_text(encoding="utf-8")) if hits_path.exists() else {}
    hits = {}
    for key, count in raw_hits.items():
        file_id, line = key.split(":")
        if file_id == "f0":
            hits[int(line)] = count
    return run.returncode, run.stdout, hits, executable


def collect(wh_path: str | Path, project_root: str | Path = PROJECT_ROOT) -> CoverageReport:
    _code, _out, hits, executable = run_instrumented(wh_path, project_root)
    return CoverageReport(path=str(Path(wh_path).resolve()), executable=executable, hits=hits)


def to_lcov(report: CoverageReport) -> str:
    lines = ["TN:", f"SF:{report.path}"]
    for number in report.executable:
        lines.append(f"DA:{number},{report.hits.get(number, 0)}")
    lines.append(f"LF:{len(report.executable)}")
    lines.append(f"LH:{len(report.hit_lines)}")
    lines.append("end_of_record")
    return "\n".join(lines) + "\n"


def to_json(report: CoverageReport) -> dict:
    return {
        "file": report.path,
        "executable_lines": len(report.executable),
        "hit_lines": len(report.hit_lines),
        "percent": report.percent,
        "uncovered": report.uncovered,
        "lines": {str(n): report.hits.get(n, 0) for n in report.executable},
    }


_SAMPLE = """\
fn classify(n) -> str:
    if n > 10:
        return "big"
    return "small"

fn main() -> i32:
    let label = classify(3)
    assert label == "small"
    let table = [
        1,
        2,
    ]
    return 0
"""


def _self_check() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        sample = Path(tmp) / "sample.wh"
        sample.write_text(_SAMPLE, encoding="utf-8")
        report = collect(sample)
        # Lines 10-12 are continuation lines of the list literal, so not executable.
        assert report.executable == [2, 3, 4, 7, 8, 9, 13], report.executable
        assert report.uncovered == [3], report.uncovered
        assert report.percent == 85.71, report.percent
        lcov = to_lcov(report)
        assert "DA:3,0" in lcov and "DA:4,1" in lcov and "LF:7" in lcov and "LH:6" in lcov
        code, out, _hits, _exe = run_instrumented(sample)
        assert code == 0, out
    print(PASS_TOKEN + ": .wh line coverage with LCOV and JSON reports verified")


def main(argv: Optional[list[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        _self_check()
        return 0
    if args[0] != "run" or len(args) < 2:
        raise SystemExit("usage: wh_coverage.py [run FILE.wh [--lcov OUT] [--json OUT]]")
    wh_file = args[1]
    report = collect(wh_file)
    if "--lcov" in args:
        Path(args[args.index("--lcov") + 1]).write_text(to_lcov(report), encoding="utf-8")
    if "--json" in args:
        Path(args[args.index("--json") + 1]).write_text(json.dumps(to_json(report), indent=2), encoding="utf-8")
    print(f"covered {len(report.hit_lines)}/{len(report.executable)} lines ({report.percent}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
