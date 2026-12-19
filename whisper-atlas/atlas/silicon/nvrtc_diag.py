"""NVRTC compile diagnostics with original CUDA source line context."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

_LOCATION = re.compile(r"(?:^|\s)(?:[A-Za-z]:)?[^\s:()]*?(?:\.cu|\.cuh|\.c)\((\d+)(?:,\d+)?\)")
_COLON_LOCATION = re.compile(r"(?:^|\s)(?:[A-Za-z]:)?[^\s:()]*?(?:\.cu|\.cuh|\.c):(\d+)(?::\d+)?")


@dataclass(frozen=True)
class SourceLocation:
    line: int
    column: int | None = None


def parse_source_location(diagnostic: str) -> SourceLocation | None:
    """Extract the first ``file.cu(line[,column])`` or ``file.cu:line:col``."""
    if not isinstance(diagnostic, str):
        raise TypeError("diagnostic must be text")
    match = _LOCATION.search(diagnostic)
    if match:
        line = int(match.group(1))
        col_match = re.search(r"\.cu(?:h)?\(" + re.escape(str(line)) + r",(\d+)\)", diagnostic)
        return SourceLocation(line, int(col_match.group(1)) if col_match else None)
    match = _COLON_LOCATION.search(diagnostic)
    if match:
        line = int(match.group(1))
        suffix = re.search(r"\.(?:cu|cuh|c):" + re.escape(str(line)) + r":(\d+)", diagnostic)
        return SourceLocation(line, int(suffix.group(1)) if suffix else None)
    return None


def format_nvrtc_diagnostics(source: str, log: str, *, context: int = 2,
                             source_name: str = "kernel.cu") -> str:
    """Append numbered source windows around each compiler-referenced line.

    Compiler log lines are preserved verbatim. Repeated references to a source
    line are de-duplicated; missing/out-of-range line references remain visible
    in the original log and do not crash formatting.
    """
    if not isinstance(source, str) or not isinstance(log, str):
        raise TypeError("source and log must be text")
    if isinstance(context, bool) or not isinstance(context, int) or context < 0:
        raise ValueError("context must be a nonnegative integer")
    if not isinstance(source_name, str) or not source_name.strip():
        raise ValueError("source_name must be nonempty")
    lines = source.splitlines()
    entries: list[tuple[str, SourceLocation | None]] = [
        (line, parse_source_location(line)) for line in log.splitlines()
    ]
    referenced = sorted({loc.line for _line, loc in entries if loc is not None and 1 <= loc.line <= len(lines)})
    output = [f"NVRTC diagnostics for {source_name}:", log.rstrip() or "(no compiler diagnostics)"]
    for line_number in referenced:
        start = max(1, line_number - context)
        end = min(len(lines), line_number + context)
        output.extend(["", f"Source context at {source_name}:{line_number}:"])
        width = len(str(end))
        for current in range(start, end + 1):
            marker = ">" if current == line_number else " "
            output.append(f"{marker} {current:>{width}} | {lines[current - 1]}")
    return "\n".join(output)


def compile_with_diagnostics(source: str, *, arch: str | None = None,
                             name: str = "atlas_kernel.cu") -> bytes:
    """Compile using the shared NVRTC bridge and enrich compiler errors."""
    from atlas.silicon.nvrtc_driver import NvrtcError, get_driver
    try:
        return get_driver().compile_to_ptx(source, arch=arch, name=name)
    except NvrtcError as exc:
        detail = format_nvrtc_diagnostics(source, str(exc), source_name=name)
        raise NvrtcError(detail) from exc


def main() -> int:
    source = "extern \"C\" __global__ void demo() {\\n  int value = 1;\\n}"
    log = "demo.cu(2,5): error: invalid declaration"
    report = format_nvrtc_diagnostics(source, log, source_name="demo.cu")
    if "2 |   int value = 1;" not in report or "^" in report:
        raise RuntimeError("source diagnostic context self-check failed")
    print("SILICON-015 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
