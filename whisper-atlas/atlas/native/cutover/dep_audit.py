"""Audit a Python environment and source tree for llama.cpp dependencies."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

FORBIDDEN_DISTRIBUTIONS = {"llama-cpp-python", "llama-cpp-python-cu12", "llama-cpp-python-cu11"}
FORBIDDEN_BINARY = re.compile(r"(?:^|[._-])(?:llama|llama-server|llama-cli|llama-quantize)(?:[._-]|$)", re.I)
FORBIDDEN_IMPORT = re.compile(r"\b(?:from|import)\s+llama_cpp\b", re.I)
FORBIDDEN_REQUIREMENT = re.compile(r"\bllama-cpp-python(?:[-_.\w]*)\s*(?:[=<>~!]|$)", re.I)
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", "build", "dist", ".pytest_cache"}


@dataclass(frozen=True)
class Finding:
    kind: str
    location: str
    detail: str


@dataclass(frozen=True)
class AuditReport:
    root: str
    checked_files: int
    findings: tuple[Finding, ...]

    @property
    def passed(self) -> bool:
        return not self.findings


def _distribution_findings() -> list[Finding]:
    found: list[Finding] = []
    for dist in importlib.metadata.distributions():
        name = (dist.metadata.get("Name") or "").casefold().replace("_", "-")
        if name in FORBIDDEN_DISTRIBUTIONS or name.startswith("llama-cpp-python"):
            found.append(Finding("python-distribution", name, str(dist.version)))
    return found


def _candidate_files(root: Path) -> Iterable[Path]:
    for current, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d.casefold() not in SKIP_DIRS]
        for filename in files:
            yield Path(current) / filename


def source_violation(line: str) -> bool:
    """Return whether a source/dependency line actively imports or installs the binding."""
    return bool(FORBIDDEN_IMPORT.search(line) or FORBIDDEN_REQUIREMENT.search(line))


def binary_violation(filename: str) -> bool:
    return Path(filename).suffix.casefold() in {".dll", ".exe", ".so", ".dylib", ".pyd", ".a", ".lib"} and bool(FORBIDDEN_BINARY.search(Path(filename).name))


def audit(root: str | Path, scan_distributions: bool = True) -> AuditReport:
    if not str(root).strip():
        raise ValueError("audit root must be a non-empty path")
    base = Path(root).resolve()
    try:
        is_dir = base.is_dir()
    except OSError as exc:
        raise ValueError(f"cannot access audit root: {base}") from exc
    if not is_dir:
        raise ValueError(f"audit root is not a directory: {base}")
    findings = _distribution_findings() if scan_distributions else []
    count = 0
    binary_suffixes = {".dll", ".exe", ".so", ".dylib", ".pyd", ".a", ".lib"}
    source_suffixes = {".py", ".toml", ".cfg", ".txt", ".lock", ".yaml", ".yml"}
    for path in _candidate_files(base):
        count += 1
        relative = path.relative_to(base).as_posix()
        if path.suffix.casefold() in binary_suffixes and binary_violation(path.name):
            findings.append(Finding("llama-binary", relative, path.name))
        if path.suffix.casefold() in source_suffixes:
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for line_no, line in enumerate(text.splitlines(), 1):
                if source_violation(line):
                    findings.append(Finding("source-reference", f"{relative}:{line_no}", line.strip()[:240]))
    return AuditReport(str(base), count, tuple(findings))


def _self_test() -> None:
    assert not source_violation("import numpy")
    assert not source_violation("# llama-cpp-python was removed")
    assert source_violation("llama-cpp-" + "python>=0.3")
    assert source_violation("from llama_" + "cpp import Llama")
    assert not binary_violation("llama_server_notes.py")
    assert binary_violation("llama-server.exe")
    assert not binary_violation("atlas_native.dll")
    for invalid in ("", "Z:/definitely-not-a-real-atlas-root"):
        try:
            audit(invalid, scan_distributions=False)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid root accepted: {invalid!r}")
    print("DEP_AUDIT_PASS")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=None,
                        help="audit root (defaults to this scanner's test suite)")
    parser.add_argument("--skip-distributions", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--token", default="DEP_AUDIT_PASS")
    args = parser.parse_args(argv)
    if args.self_test or args.root is None:
        _self_test()
        return 0
    report = audit(args.root, not args.skip_distributions)
    print("DEP_AUDIT_RESULT", json.dumps({**asdict(report), "passed": report.passed}, sort_keys=True))
    print(args.token)
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
