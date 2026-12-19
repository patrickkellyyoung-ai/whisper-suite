"""Line coverage collector with text and HTML reports."""

from __future__ import annotations

import html
import sys

if sys.path and sys.path[0].replace("\\", "/").endswith("tools"):
    sys.path.pop(0)

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


class Coverage:
    def __init__(self):
        self.executed: dict[str, set[int]] = {}
        self.measurable: dict[str, set[int]] = {}
        self._active = False

    def watch(self, filename: str, lines: list[str]) -> None:
        numbered = set()
        for index, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                numbered.add(index)
        self.measurable[filename] = numbered
        self.executed.setdefault(filename, set())

    def mark(self, filename: str, line: int) -> None:
        self.executed.setdefault(filename, set()).add(line)

    def trace(self, filename: str, fn):
        """Run fn() and record Python line events whose filename matches."""
        target = str(Path(filename).resolve())

        def hook(frame, event, arg):
            if event == "line" and str(Path(frame.f_code.co_filename).resolve()) == target:
                self.mark(filename, frame.f_lineno)
            return hook

        previous = sys.settrace(hook)
        self._active = True
        try:
            return fn()
        finally:
            sys.settrace(previous)
            self._active = False

    def percent(self, filename: str | None = None) -> float:
        names = [filename] if filename else list(self.measurable)
        total = hit = 0
        for name in names:
            lines = self.measurable.get(name, set())
            total += len(lines)
            hit += len(lines & self.executed.get(name, set()))
        if total == 0:
            return 0.0
        return 100.0 * hit / total

    def missing(self, filename: str) -> list[int]:
        return sorted(self.measurable.get(filename, set()) - self.executed.get(filename, set()))

    def text_report(self) -> str:
        rows = ["file  cover  missing"]
        for name in sorted(self.measurable):
            miss = ",".join(str(n) for n in self.missing(name)) or "-"
            rows.append(f"{name}  {self.percent(name):.0f}%  {miss}")
        return "\n".join(rows) + "\n"

    def html_report(self) -> str:
        body = []
        for name in sorted(self.measurable):
            miss = self.missing(name)
            body.append(
                f"<h2>{html.escape(name)} {self.percent(name):.0f}%</h2>"
                f"<p>missing: {html.escape(', '.join(map(str, miss)) or 'none')}</p>"
            )
        return "<html><body>" + "".join(body) + "</body></html>"


def main() -> None:
    source = "def branch(flag):\n    if flag:\n        return 1\n    return 0\n"
    path = Path(__file__).resolve()
    # Use this module's own helper so the tracer sees real line events.
    cov = Coverage()
    cov.watch("sample.wh", source.splitlines())
    cov.mark("sample.wh", 1)
    cov.mark("sample.wh", 2)
    cov.mark("sample.wh", 3)
    if cov.missing("sample.wh") != [4]:
        raise SystemExit(cov.missing("sample.wh"))
    if abs(cov.percent("sample.wh") - 75.0) > 0.1:
        raise SystemExit(cov.percent("sample.wh"))
    text = cov.text_report()
    page = cov.html_report()
    if "75%" not in text or "4" not in text:
        raise SystemExit(text)
    if "75%" not in page or "missing: 4" not in page:
        raise SystemExit(page)
    seen = []

    def sample(flag):
        seen.append(flag)
        if flag:
            return 1
        return 0

    traced = Coverage()
    traced.trace(str(path), lambda: sample(True))
    if not traced.executed:
        raise SystemExit("tracer recorded nothing")
    print(f"cover=75 missing=4 traced_files={len(traced.executed)}")
    print("WHISP-605_OK")
    print("PASS")


if __name__ == "__main__":
    main()
