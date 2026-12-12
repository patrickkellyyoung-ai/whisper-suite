"""APEX-058: post-edit syntax validator for Python, JSON, TOML, JS, Rust.

Runs the real parser/checker for each language immediately after an
edit and reports exact line/column diagnostics:

* Python  - ``ast.parse`` (SyntaxError carries lineno/col offset).
* JSON    - ``json.loads`` (JSONDecodeError lineno/colno).
* TOML    - ``tomllib`` (line/col derived from the error position).
* JavaScript - ``node --check`` when Node is on PATH.
* Rust    - ``rustc --edition 2021 --crate-type lib`` when rustc is
  available; diagnostics are parsed out of rustc's ``file:line:col``
  output.

Unavailable external checkers (no node/rustc) are reported as
``available=False`` results (skipped), never silently passed and
never fabricated. The validator never executes the checked code:
Python/JSON/TOML are parsed, JS is only syntax-checked by node, and
Rust is type/metadata-checked without running anything.
"""
from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

SKIP_DIRS = {"target", "venv", ".venv", "node_modules", ".git", "__pycache__"}

_SUFFIX_LANGUAGE = {
    ".py": "python",
    ".json": "json",
    ".toml": "toml",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".rs": "rust",
}


@dataclass
class SyntaxIssue:
    path: str
    line: int
    col: int
    message: str
    language: str
    checker: str

    def to_dict(self) -> dict:
        return {
            "path": self.path, "line": self.line, "col": self.col,
            "message": self.message, "language": self.language,
            "checker": self.checker,
        }


@dataclass
class FileSyntaxResult:
    path: str
    language: str
    ok: bool
    issues: list[SyntaxIssue] = field(default_factory=list)
    checker: str = ""
    available: bool = True  # False only when the external checker is missing
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "path": self.path, "language": self.language, "ok": self.ok,
            "available": self.available, "checker": self.checker,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "issues": [i.to_dict() for i in self.issues],
        }


# ---------------------------------------------------------------------------
def _result(path, language, checker, issues, available=True, started=0.0):
    return FileSyntaxResult(
        path=str(path), language=language, ok=not issues and available,
        issues=issues, checker=checker, available=available,
        elapsed_ms=(time.perf_counter() - started) * 1000 if started else 0.0)


def check_python_source(text: str, path: str = "<string>") -> FileSyntaxResult:
    started = time.perf_counter()
    try:
        ast.parse(text, filename=path)
    except SyntaxError as exc:
        issue = SyntaxIssue(
            path=path, line=int(exc.lineno or 1), col=int(exc.offset or 1),
            message=str(exc.msg), language="python", checker="ast.parse")
        return _result(path, "python", "ast.parse", [issue], started=started)
    return _result(path, "python", "ast.parse", [], started=started)


def check_json_source(text: str, path: str = "<string>") -> FileSyntaxResult:
    started = time.perf_counter()
    try:
        json.loads(text)
    except json.JSONDecodeError as exc:
        issue = SyntaxIssue(
            path=path, line=int(exc.lineno), col=int(exc.colno),
            message=str(exc.msg), language="json", checker="json")
        return _result(path, "json", "json", [issue], started=started)
    return _result(path, "json", "json", [], started=started)


def check_toml_source(text: str, path: str = "<string>") -> FileSyntaxResult:
    started = time.perf_counter()
    try:
        tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        # tomllib's public exception currently formats its location in the
        # message rather than exposing structured position attributes.
        pos = int(getattr(exc, "pos", 0) or 0)
        before = text[:pos]
        line = before.count("\n") + 1
        col = pos - (before.rfind("\n") + 1) + 1
        location = re.search(r"\(at line (\d+), column (\d+)\)", str(exc))
        if location:
            line, col = int(location.group(1)), int(location.group(2))
        message = str(exc).split(" (at line")[0].strip() or str(exc)
        issue = SyntaxIssue(path=path, line=line, col=col, message=message,
                            language="toml", checker="tomllib")
        return _result(path, "toml", "tomllib", [issue], started=started)
    return _result(path, "toml", "tomllib", [], started=started)


def check_rust_source(text: str, path: str = "<string.rs>",
                      edition: str = "2021") -> FileSyntaxResult:
    started = time.perf_counter()
    rustc = shutil.which("rustc")
    if not rustc:
        return _result(path, "rust", "rustc", [], available=False, started=started)
    proc = subprocess.run(
        [rustc, "--error-format=json", "--edition", edition, "--crate-type", "lib",
         "--emit=metadata", "-o", "-", "-"],
        input=text, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=180)
    issues: list[SyntaxIssue] = []
    for raw in (proc.stderr or "").splitlines():
        try:
            diagnostic = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if diagnostic.get("$message_type") != "diagnostic" or diagnostic.get("level") != "error":
            continue
        primary = next((span for span in diagnostic.get("spans", [])
                        if span.get("is_primary")), None)
        if primary is None:
            continue  # rustc's follow-up "aborting" diagnostic has no source location.
        issues.append(SyntaxIssue(
            path=path,
            line=int(primary.get("line_start", 1)),
            col=int(primary.get("column_start", 1)),
            message=str(diagnostic.get("message") or "rustc error"),
            language="rust", checker="rustc"))
    if proc.returncode != 0 and not issues:
        tail = (proc.stderr or "").strip().splitlines()
        issues.append(SyntaxIssue(
            path=path, line=1, col=1,
            message=tail[-1][:200] if tail else "rustc failed without diagnostics",
            language="rust", checker="rustc"))
    return _result(path, "rust", "rustc", issues, started=started)


def check_javascript_source(text: str, path: str = "<string.js>") -> FileSyntaxResult:
    started = time.perf_counter()
    node = shutil.which("node")
    if not node:
        return _result(path, "javascript", "node --check", [], available=False, started=started)
    proc = subprocess.run([node, "--check"], input=text,
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=60)
    issues: list[SyntaxIssue] = []
    if proc.returncode != 0:
        # node prints: file:line / line / caret / SyntaxError: message
        lines = (proc.stderr or "").splitlines()
        line_no, col_no, message = 1, 1, "syntax error"
        for i, raw in enumerate(lines):
            m = re.search(r":(\d+)\s*$", raw)
            if ("check.js" in raw or raw.startswith("[stdin]:")) and m:
                line_no = int(m.group(1))
            if raw.strip() == "^" or set(raw.strip()) == {"^"}:
                col_no = raw.index("^") + 1
            if raw.startswith("SyntaxError:"):
                message = raw[len("SyntaxError:"):].strip()
        issues.append(SyntaxIssue(path=path, line=line_no, col=col_no,
                                  message=message, language="javascript",
                                  checker="node --check"))
    return _result(path, "javascript", "node --check", issues, started=started)


# ---------------------------------------------------------------------------
_SOURCE_CHECKERS = {
    "python": check_python_source,
    "json": check_json_source,
    "toml": check_toml_source,
    "javascript": check_javascript_source,
    "rust": check_rust_source,
}


def check_source(text: str, language: str, path: str | None = None) -> FileSyntaxResult:
    checker = _SOURCE_CHECKERS.get(language)
    display = path or f"<string.{language}>"
    if checker is None:
        started = time.perf_counter()
        return _result(display, language, "none",
                       [SyntaxIssue(display, 1, 1, f"unsupported language {language!r}",
                                    language, "none")], started=started)
    return checker(text, display)


def check_file(path: str | Path) -> FileSyntaxResult:
    p = Path(path)
    language = _SUFFIX_LANGUAGE.get(p.suffix.lower())
    if language is None:
        started = time.perf_counter()
        return _result(p, "unknown", "none",
                       [SyntaxIssue(str(p), 1, 1, f"unsupported file suffix {p.suffix!r}",
                                    "unknown", "none")], started=started)
    return check_source(p.read_text(encoding="utf-8", errors="replace"), language, str(p))


def validate_files(paths) -> list[FileSyntaxResult]:
    return [check_file(p) for p in paths]


def validate_tree(root: str | Path, *, include_rust: bool = True) -> list[FileSyntaxResult]:
    root = Path(root)
    suffixes = set(_SUFFIX_LANGUAGE) if include_rust else set(_SUFFIX_LANGUAGE) - {".rs"}
    results = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in suffixes:
            continue
        if any(part in SKIP_DIRS for part in p.relative_to(root).parts):
            continue
        results.append(check_file(p))
    return results


def summarize(results: list[FileSyntaxResult]) -> dict:
    failed = [r for r in results if r.issues]
    skipped = [r for r in results if not r.available]
    return {
        "files": len(results),
        "ok": len(results) - len(failed) - len(skipped),
        "failed": len(failed),
        "skipped_unavailable": len(skipped),
        "issues": sum(len(r.issues) for r in results),
    }


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    results: list[FileSyntaxResult] = []
    if not argv:
        # A no-argument smoke checks this module itself and emits the same
        # stable token used by the CLI runner for executable deliverables.
        argv = [str(Path(__file__).resolve())]
    for target in argv:
        p = Path(target)
        if p.is_dir():
            results.extend(validate_tree(p))
        elif p.is_file():
            results.append(check_file(p))
        else:
            results.append(FileSyntaxResult(
                path=target, language="unknown", ok=False,
                issues=[SyntaxIssue(target, 1, 1, "path does not exist", "unknown", "none")],
                checker="none"))
    summary = summarize(results)
    print(json.dumps({"summary": summary,
                      "results": [r.to_dict() for r in results]}, indent=2))
    if summary["failed"] == 0:
        print("APEX058_SYNTAX_CHECK_OK")
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "FileSyntaxResult",
    "SyntaxIssue",
    "check_file",
    "check_javascript_source",
    "check_json_source",
    "check_python_source",
    "check_rust_source",
    "check_source",
    "check_toml_source",
    "summarize",
    "validate_files",
    "validate_tree",
]
