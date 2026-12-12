"""APEX-065: failure diagnoser for real build/test logs.

Extracts structured failure evidence from logs Python tracebacks,
pytest output, rustc diagnostics, and Node stack traces all produce:

* **locations** - every ``File "...", line N, in func`` frame, the
  innermost (raise-site) frame first;
* **exceptions** - exception type + message lines, pytest
  ``FAILED`` nodeids, and rustc ``path:line:col: error:`` records;
* **categories** - delegated to `apex.coding.error_classifier`
  (SYNTAX / DEPENDENCY / RUNTIME / CONFIG / TIMEOUT /
  TEST_ASSERTION) per failure, with a small local fallback when the
  classifier module is unavailable;
* **candidate root causes** - ranked, deduplicated suggestions built
  from the strongest evidence (innermost frame + exception type +
  extracted specifics like a missing module name or an
  expected-vs-actual pair).

`diagnose(log_text)` is pure text analysis: it never executes the
failed code, so arbitrary logs are safe to feed it.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class FailureInfo:
    exception_type: str
    message: str
    file: str | None
    line: int | None
    col: int | None
    function: str | None
    category: str
    frame_chain: list[str] = field(default_factory=list)

    def location(self) -> str:
        if self.file is None:
            return "<unknown>"
        if self.col is not None:
            return f"{self.file}:{self.line}:{self.col}"
        return f"{self.file}:{self.line}"

    def to_dict(self) -> dict:
        return {"exception_type": self.exception_type, "message": self.message,
                "file": self.file, "line": self.line, "col": self.col,
                "function": self.function, "category": self.category,
                "location": self.location(),
                "frame_chain": list(self.frame_chain)}


@dataclass
class Diagnosis:
    failures: list[FailureInfo] = field(default_factory=list)
    root_causes: list[str] = field(default_factory=list)

    @property
    def categories(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for f in self.failures:
            out[f.category] = out.get(f.category, 0) + 1
        return out

    def locations(self) -> list[tuple[str, int]]:
        seen: list[tuple[str, int]] = []
        for f in self.failures:
            if f.file is not None and f.line is not None:
                loc = (f.file, f.line)
                if loc not in seen:
                    seen.append(loc)
        return seen

    def to_dict(self) -> dict:
        return {"failures": [f.to_dict() for f in self.failures],
                "root_causes": list(self.root_causes),
                "categories": self.categories,
                "locations": [f"{p}:{ln}" for p, ln in self.locations()]}


_FRAME_RE = re.compile(r'^\s*File\s+"([^"]+)",\s+line\s+(\d+)(?:,\s+in\s+(\S+))?', re.M)
_EXC_RE = re.compile(
    r"(?m)^([A-Za-z_][\w.]*(?:Error|Exception|Failure|AssertionError|Timeout\w*|Panic|panic)[\w.]*)\s*(?::\s*(.*))?$")
_RUSTC_RE = re.compile(r"(?m)^([^\s:]+\.rs):(\d+):(\d+):\s*error(?:\[[^\]]*\])?:\s*(.+)$")
_NODE_FRAME_RE = re.compile(r"^\s*at\s+(?:(\S+)\s+\()?([^()\s]+):(\d+):(\d+)\)?\s*$", re.M)
_PYTEST_FAILED_RE = re.compile(r"(?m)^FAILED\s+(\S+::\S+)\s*(?:-\s*(.*))?$")
_MISSING_MODULE_RE = re.compile(r"No module named '([^']+)'|Cannot find module '([^']+)'")


def _classify(text: str, exc_type: str, message: str) -> str:
    try:
        from apex.coding.error_classifier import classify  # noqa: PLC0415

        result = classify(f"{exc_type}: {message}")
        kind = getattr(result, "kind", None) or getattr(result, "category", None) or ""
        return str(getattr(kind, "value", kind)).upper() or "RUNTIME"
    except Exception:  # noqa: BLE001 - diagnoser must survive a broken classifier
        hay = f"{exc_type}: {message}".lower()
        if "syntax" in hay or "indentation" in hay:
            return "SYNTAX"
        if "modulenotfound" in hay or "importerror" in hay:
            return "DEPENDENCY"
        if "timeout" in hay or "timed out" in hay:
            return "TIMEOUT"
        if "assertion" in hay:
            return "TEST_ASSERTION"
        return "RUNTIME"


def _root_cause_templates(f: FailureInfo) -> list[str]:
    causes: list[str] = []
    loc = f.location()
    func = f" in {f.function}()" if f.function else ""
    causes.append(f"{f.exception_type}{func} at {loc}: {f.message}".strip())
    m = _MISSING_MODULE_RE.search(f.message)
    if m:
        causes.append(f"missing dependency module '{m.group(1) or m.group(2)}' - install it or fix the import at {loc}")
    if f.category == "SYNTAX":
        causes.append(f"fix the parse error at {loc} before running anything else")
    elif f.category == "DEPENDENCY":
        causes.append(f"resolve the missing import/dependency referenced at {loc}")
    elif f.category == "TIMEOUT":
        causes.append(f"operation at {loc} exceeded its deadline - profile the slow path or raise the timeout deliberately")
    elif f.category == "TEST_ASSERTION":
        causes.append(f"test expectation failed at {loc} - compare expected vs actual in the traceback")
    elif f.category == "CONFIG":
        causes.append(f"check configuration/environment consumed at {loc}")
    else:
        causes.append(f"inspect the raise site at {loc} and its call chain: {' -> '.join(f.frame_chain[-3:])}")
    return causes


def diagnose(log_text: str) -> Diagnosis:
    """Extract structured failures + ranked root causes from a log."""
    failures: list[FailureInfo] = []
    frames = [(m.group(1), int(m.group(2)), m.group(3), m.start())
              for m in _FRAME_RE.finditer(log_text)]

    def frames_before(pos: int) -> list[tuple[str, int, str | None]]:
        return [(f, ln, fn) for f, ln, fn, at in frames if at < pos]

    # Python / generic exception lines (skip repeated chained headers).
    seen_exc: set[tuple[str, int, str]] = set()
    for m in _EXC_RE.finditer(log_text):
        exc_type = m.group(1)
        message = (m.group(2) or "").strip()
        if exc_type in ("AssertionError",) and not message and "assert" not in log_text[m.start():m.start() + 400].lower():
            pass  # bare AssertionError still recorded below via frames
        chain = frames_before(m.start())
        if chain:
            innermost_file, innermost_line, innermost_fn = chain[-1]
        else:
            innermost_file = innermost_line = innermost_fn = None
        key = (exc_type, innermost_line or -1, message[:80])
        if key in seen_exc:
            continue
        seen_exc.add(key)
        failures.append(FailureInfo(
            exception_type=exc_type, message=message,
            file=innermost_file, line=innermost_line, col=None,
            function=innermost_fn,
            category=_classify(log_text, exc_type, message),
            frame_chain=[f"{f}:{ln}" + (f" in {fn}" if fn else "") for f, ln, fn in chain]))

    # pytest short-form locations: `path.py:line: AssertionError`
    # (the default -q failure format), with the `_____ test_x _____`
    # section header above naming the function.
    for m in re.finditer(r"(?m)^([^\s:]+\.py):(\d+):\s*([A-Za-z_][\w.]*?(?:Error|Exception|AssertionError|Failure))\s*(?::\s*(.*))?$", log_text):
        fpath, line_no, exc_type = m.group(1), int(m.group(2)), m.group(3)
        message = (m.group(4) or "").strip()
        header = None
        for hm in re.finditer(r"(?m)^_{2,}\s+(\w+)\s+_{2,}", log_text[:m.start()]):
            header = hm.group(1)
        if not message:
            following = log_text[m.end():m.end() + 300]
            em = re.search(r"(?m)^E\s+(.+)$", following)
            if em:
                message = em.group(1).strip()
        key = (exc_type, line_no, message[:80])
        if key in seen_exc:
            continue
        seen_exc.add(key)
        failures.append(FailureInfo(
            exception_type=exc_type, message=message,
            file=fpath.replace("\\", "/"), line=line_no, col=None,
            function=header,
            category=_classify(log_text, exc_type, message),
            frame_chain=[f"{fpath}:{line_no}"]))

    # rustc diagnostics.
    for m in _RUSTC_RE.finditer(log_text):
        failures.append(FailureInfo(
            exception_type="rustc::error", message=m.group(4).strip(),
            file=m.group(1), line=int(m.group(2)), col=int(m.group(3)),
            function=None, category="SYNTAX", frame_chain=[]))

    # Node stack frames looking like real raise sites (only when a
    # JS-style error headline exists nearby in the log).
    if "Error:" in log_text and ("node" in log_text.lower() or ".js:" in log_text):
        for m in _NODE_FRAME_RE.finditer(log_text):
            failures.append(FailureInfo(
                exception_type="Error", message="",
                file=m.group(2), line=int(m.group(3)), col=int(m.group(4)),
                function=m.group(1), category="RUNTIME",
                frame_chain=[f"{m.group(2)}:{m.group(3)}"]))

    # pytest FAILED summary lines with no traceback elsewhere.
    has_pytest_frames = any(f.category == "TEST_ASSERTION" for f in failures)
    if not has_pytest_frames:
        for m in _PYTEST_FAILED_RE.finditer(log_text):
            nodeid = m.group(1)
            path, _, _test = nodeid.rpartition("::")
            failures.append(FailureInfo(
                exception_type="AssertionError",
                message=(m.group(2) or nodeid).strip(),
                file=path.replace("\\", "/") or None, line=None, col=None,
                function=nodeid, category="TEST_ASSERTION", frame_chain=[]))

    # Rank root causes: innermost-frame failures first, deduped.
    causes: list[str] = []
    for f in failures:
        for c in _root_cause_templates(f):
            if c not in causes:
                causes.append(c)
    return Diagnosis(failures=failures, root_causes=causes)


def diagnose_file(path: str | Path) -> Diagnosis:
    return diagnose(Path(path).read_text(encoding="utf-8", errors="ignore"))


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("usage: python -m apex.coding.failure_diagnoser <logfile>", file=sys.stderr)
        return 2
    diagnosis = diagnose_file(argv[0])
    print(json.dumps(diagnosis.to_dict(), indent=2))
    return 1 if diagnosis.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "Diagnosis",
    "FailureInfo",
    "diagnose",
    "diagnose_file",
]
