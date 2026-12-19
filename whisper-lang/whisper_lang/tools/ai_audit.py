"""WHISP-390: ``whisper audit`` - static security scanner for .wh scripts.

Rule-based static analysis (line regexes plus a unified-parser pass
for .wh files) reporting :class:`Finding` records with exact line/col:

* ``hardcoded-secret`` (high) - credential-looking assignments
* ``shell-exec`` (high) - ``os.system``, ``subprocess``, ``shell=True``
* ``eval-exec`` (high) - ``eval(`` / ``exec(``
* ``unsafe-deserialize`` (high) - ``pickle``/``marshal`` loads, raw ``yaml.load``
* ``weak-crypto`` (medium) - ``md5`` / ``sha1``
* ``plain-http`` (medium) - ``http://`` URLs
* ``powerful-pyimport`` (medium) - ``pyimport`` of os/sys/subprocess/shutil/socket
* ``dangerous-fs`` (medium) - ``rmtree``, ``os.remove``, ``unlink``
* ``parse-error`` (high) - .wh file the unified parser rejects

Suppression: append ``# audit-ignore RULE_ID`` (or bare
``# audit-ignore`` for all rules) to a line, or ``# audit-ignore-next-line``
on the preceding line.

CLI: ``python -m whisper_lang.tools.ai_audit <path> [--json]
[--fail-on high|medium|low|never]`` - exit 1 when a finding at or
above the fail-on severity exists, 0 when clean, 2 on usage errors.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

__all__ = [
    "Finding", "AuditReport", "scan_source", "scan_file", "scan_directory",
    "SEVERITIES", "main",
]

SEVERITIES = ("low", "medium", "high")
_SEV_RANK = {s: i for i, s in enumerate(SEVERITIES)}


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: str
    line: int
    col: int
    snippet: str
    message: str
    filename: str = ""

    def to_dict(self) -> dict:
        return {"rule": self.rule, "severity": self.severity, "line": self.line,
                "col": self.col, "snippet": self.snippet,
                "message": self.message, "file": self.filename}


@dataclass
class AuditReport:
    findings: list = field(default_factory=list)
    files_scanned: int = 0
    errors: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.findings

    def counts(self) -> dict:
        out = {s: 0 for s in SEVERITIES}
        for f in self.findings:
            out[f.severity] = out.get(f.severity, 0) + 1
        return out

    def at_or_above(self, severity: str) -> list:
        return [f for f in self.findings if _SEV_RANK[f.severity] >= _SEV_RANK[severity]]

    def to_dict(self) -> dict:
        return {"files_scanned": self.files_scanned,
                "counts": self.counts(),
                "errors": list(self.errors),
                "findings": [f.to_dict() for f in self.findings]}


_RULES = [
    ("hardcoded-secret", "high",
     re.compile(r"(?i)\b(api[_-]?key|access[_-]?token|client[_-]?secret|password|passwd|secret)\b"
                r"\s*[:=]\s*[\"'][^\"']{4,}[\"']"),
     "hardcoded credential literal in source"),
    ("shell-exec", "high",
     re.compile(r"\b(os\.system|subprocess\.|popen|shell\s*=\s*True)"),
     "shell command execution"),
    ("eval-exec", "high",
     re.compile(r"\b(eval|exec)\s*\("),
     "dynamic code evaluation"),
    ("unsafe-deserialize", "high",
     re.compile(r"\b(pickle\.loads?|marshal\.loads?|yaml\.load\s*\()"),
     "unsafe deserialization of untrusted data"),
    ("weak-crypto", "medium",
     re.compile(r"\b(hashlib\.)?(md5|sha1)\s*\("),
     "weak hash (md5/sha1); use sha256+"),
    ("plain-http", "medium",
     re.compile(r"http://"),
     "plaintext HTTP URL; use HTTPS"),
    ("powerful-pyimport", "medium",
     re.compile(r"pyimport\s+\"?(os|sys|subprocess|shutil|socket|pathlib)\"?\b"),
     "pyimport of a powerful host module"),
    ("dangerous-fs", "medium",
     re.compile(r"\b(rmtree|os\.remove|os\.unlink|\.unlink\s*\()"),
     "destructive filesystem operation"),
]

_NEXT_IGNORE_RE = re.compile(r"#\s*audit-ignore-next-line\b(.*)$")
_SAME_IGNORE_RE = re.compile(r"#\s*audit-ignore\b\s*([A-Za-z0-9_\-]*)")


def _suppressed(line: str, prev_line: str, rule: str) -> bool:
    m_same = _SAME_IGNORE_RE.search(line)
    if m_same and (not m_same.group(1) or m_same.group(1) == rule):
        return True
    m_next = _NEXT_IGNORE_RE.search(prev_line)
    if m_next and (not m_next.group(1).strip() or m_next.group(1).strip() == rule):
        return True
    return False


def scan_source(text: str, filename: str = "<source>") -> list:
    findings: list = []
    lines = text.splitlines()
    for idx, line in enumerate(lines, start=1):
        prev = lines[idx - 2] if idx > 1 else ""
        snippet = line.strip()[:120]
        for rule, severity, pattern, message in _RULES:
            m = pattern.search(line)
            if m and not _suppressed(line, prev, rule):
                findings.append(Finding(rule, severity, idx, m.start() + 1,
                                        snippet, message, filename))
    if filename.endswith(".wh"):
        findings.extend(_parse_findings(text, filename))
    findings.sort(key=lambda f: (f.line, f.col, f.rule))
    return findings


def _parse_findings(text: str, filename: str) -> list:
    from whisper_lang.frontend.unified_parser import ParseError, parse_module
    try:
        parse_module(text)
    except ParseError as exc:
        span = exc.span
        line_no = span.line if span else 1
        col = span.col if span else 1
        lines = text.splitlines()
        snippet = lines[line_no - 1].strip()[:120] if 0 < line_no <= len(lines) else ""
        return [Finding("parse-error", "high", line_no, col, snippet,
                        f"unified parser rejected file: {exc}", filename)]
    except Exception as exc:  # lexer errors are SyntaxError subclasses too
        return [Finding("parse-error", "high", 1, 1, "",
                        f"unified parser rejected file: {exc}", filename)]
    return []


def scan_file(path) -> AuditReport:
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    report = AuditReport(files_scanned=1)
    report.findings = scan_source(text, filename=str(p))
    return report


def scan_directory(root) -> AuditReport:
    root = Path(root)
    report = AuditReport()
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix in (".wh", ".py"):
            try:
                sub = scan_file(p)
            except OSError as exc:
                report.errors.append(f"{p}: {exc}")
                continue
            report.files_scanned += 1
            report.findings.extend(sub.findings)
    report.findings.sort(key=lambda f: (f.filename, f.line, f.col, f.rule))
    return report


def _scan_target(path: Path) -> AuditReport:
    if path.is_dir():
        return scan_directory(path)
    return scan_file(path)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    as_json = False
    fail_on = "high"
    targets: list = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--json":
            as_json = True
        elif arg == "--fail-on":
            i += 1
            if i >= len(argv) or argv[i] not in (*SEVERITIES, "never"):
                print("audit: --fail-on needs high|medium|low|never", file=sys.stderr)
                return 2
            fail_on = argv[i]
        elif arg.startswith("--fail-on="):
            fail_on = arg.split("=", 1)[1]
            if fail_on not in (*SEVERITIES, "never"):
                print("audit: --fail-on needs high|medium|low|never", file=sys.stderr)
                return 2
        elif arg in ("-h", "--help"):
            print("usage: whisper audit <path...> [--json] [--fail-on high|medium|low|never]")
            return 0
        elif arg.startswith("-"):
            print(f"audit: unknown option {arg}", file=sys.stderr)
            return 2
        else:
            targets.append(Path(arg))
        i += 1
    if not targets:
        print("usage: whisper audit <path...> [--json] [--fail-on ...]", file=sys.stderr)
        return 2

    report = AuditReport()
    for target in targets:
        if not target.exists():
            print(f"audit: no such path: {target}", file=sys.stderr)
            return 2
        sub = _scan_target(target)
        report.files_scanned += sub.files_scanned
        report.findings.extend(sub.findings)
        report.errors.extend(sub.errors)

    if as_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        for f in report.findings:
            loc = f"{f.filename}:{f.line}:{f.col}" if f.filename else f"{f.line}:{f.col}"
            print(f"[{f.severity.upper()}] {f.rule} at {loc}: {f.message}")
            if f.snippet:
                print(f"    {f.snippet}")
        counts = report.counts()
        print(f"audit: {report.files_scanned} file(s), {len(report.findings)} finding(s) "
              f"(high={counts['high']} medium={counts['medium']} low={counts['low']})")
        if report.errors:
            print(f"audit: {len(report.errors)} file(s) skipped (read errors)")
    if fail_on == "never":
        return 0
    return 1 if report.at_or_above(fail_on) else 0


if __name__ == "__main__":
    raise SystemExit(main())
