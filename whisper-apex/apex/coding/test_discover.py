"""APEX-063: test-suite discovery across Python, JS/TS, and Rust repos.

Classifies real test files by kind and enumerates the test targets
each runner would actually collect:

* **Classification** - ``e2e`` (path/name contains ``e2e``, ``cypress``
  or ``playwright``), ``integration`` (``integration`` in path/name),
  otherwise ``unit``. Python via pytest file patterns (``test_*.py`` /
  ``*_test.py``), JS/TS via ``*.test.*`` / ``*.spec.*`` / ``__tests__``,
  Go via ``*_test.go``, Rust via ``tests/*.rs`` files and any source
  file containing ``#[test]``.
* **Runner targets** - pytest nodeids from a real
  ``pytest --collect-only`` run, cargo test names from
  ``cargo test -- --list``, and the ``npm test`` argv when
  ``package.json`` declares a test script. Collection failures are
  recorded in `errors`, never fabricated into empty successes.

The file inventory itself comes from `apex.coding.repo_scan`, so
.gitignore and artifact directories are respected identically to
every other APEX coding tool.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from apex.coding.repo_scan import scan_repository


@dataclass
class DiscoveredTestFile:
    path: str  # posix, relative to root
    kind: str  # unit | integration | e2e
    language: str
    test_functions: int | None = None  # extracted count when cheap to know

    def to_dict(self) -> dict:
        return {"path": self.path, "kind": self.kind,
                "language": self.language, "test_functions": self.test_functions}


@dataclass
class TestDiscovery:
    root: str
    files: list[DiscoveredTestFile] = field(default_factory=list)
    pytest_targets: list[str] | None = None   # nodeids, None = not collected
    cargo_targets: list[str] | None = None    # test names, None = not collected
    npm_test_command: list[str] | None = None
    errors: dict[str, str] = field(default_factory=dict)

    def by_kind(self, kind: str) -> list[DiscoveredTestFile]:
        return [f for f in self.files if f.kind == kind]

    def counts(self) -> dict[str, int]:
        out = {"unit": 0, "integration": 0, "e2e": 0}
        for f in self.files:
            out[f.kind] = out.get(f.kind, 0) + 1
        return out

    def to_dict(self) -> dict:
        return {"root": self.root,
                "files": [f.to_dict() for f in self.files],
                "counts": self.counts(),
                "pytest_targets": self.pytest_targets,
                "cargo_targets": self.cargo_targets,
                "npm_test_command": self.npm_test_command,
                "errors": self.errors}


_E2E_MARKERS = ("e2e", "cypress", "playwright")
_INTEGRATION_MARKERS = ("integration",)


def classify_kind(rel_posix: str) -> str:
    parts = [p.lower() for p in rel_posix.split("/")]
    name = parts[-1] if parts else ""
    if any(m in part for part in parts[:-1] for m in _E2E_MARKERS) or any(m in name for m in _E2E_MARKERS):
        return "e2e"
    if any(m in part for part in parts for m in _INTEGRATION_MARKERS):
        return "integration"
    return "unit"


def _is_test_file(rel_posix: str, suffix: str) -> bool:
    name = rel_posix.rsplit("/", 1)[-1]
    parts = rel_posix.split("/")
    if suffix == ".py":
        return name.startswith("test_") or name.endswith("_test.py")
    if suffix in (".js", ".mjs", ".cjs", ".ts", ".tsx"):
        return ("__tests__" in parts or ".test." in name or ".spec." in name
                or name.startswith("test_"))
    if suffix == ".go":
        return name.endswith("_test.go")
    if suffix == ".rs":
        return parts[0] == "tests" and len(parts) == 2
    return False


_PY_TEST_FN_RE = re.compile(r"(?m)^\s*(?:async\s+)?def\s+(test_\w+)\s*\(")
_JS_TEST_FN_RE = re.compile(r"\b(?:test|it)\s*\(")
_RUST_TEST_FN_RE = re.compile(r"#\[test\][^\n]*\n\s*(?:pub\s+)?(?:async\s+)?fn\s+(\w+)")


def _count_test_functions(path: Path, suffix: str, text: str) -> int | None:
    if suffix == ".py":
        return len(_PY_TEST_FN_RE.findall(text))
    if suffix in (".js", ".mjs", ".cjs", ".ts", ".tsx"):
        return len(_JS_TEST_FN_RE.findall(text))
    if suffix == ".rs":
        return len(_RUST_TEST_FN_RE.findall(text))
    return None


def discover_files(root: str | Path) -> list[DiscoveredTestFile]:
    """All test files under root (gitignore-respecting), classified."""
    root = Path(root)
    inventory = scan_repository(root)
    results: list[DiscoveredTestFile] = []
    for entry in inventory.files:
        suffix = Path(entry.path).suffix.lower()
        # Rust sources anywhere may carry #[test] unit tests.
        is_rust_with_tests = False
        text = ""
        if suffix in (".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".go", ".rs"):
            try:
                text = (root / entry.path).read_text(encoding="utf-8", errors="ignore")
            except OSError:
                text = ""
        if suffix == ".rs" and "#[test]" in text:
            is_rust_with_tests = True
        if not _is_test_file(entry.path, suffix) and not is_rust_with_tests:
            continue
        results.append(DiscoveredTestFile(
            path=entry.path,
            kind=classify_kind(entry.path),
            language=entry.language,
            test_functions=_count_test_functions(root / entry.path, suffix, text)))
    results.sort(key=lambda f: f.path)
    return results


def collect_pytest_targets(root: str | Path, timeout: int = 300) -> list[str] | None:
    """Real pytest nodeids via --collect-only; None when unavailable."""
    root = Path(root)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q"],
        cwd=root, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        # pytest exits 5 when no tests collected - that's data, not error.
        if proc.returncode == 5:
            return []
        return None
    targets = []
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if "::" in line and not line.startswith(("=", "-", "<")):
            targets.append(line)
    return targets


def collect_cargo_targets(root: str | Path, timeout: int = 900) -> list[str] | None:
    """Real cargo test names via `cargo test -- --list`."""
    root = Path(root)
    if not (root / "Cargo.toml").is_file():
        return None
    proc = subprocess.run(
        ["cargo", "test", "--quiet", "--", "--list"],
        cwd=root, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        return None
    names = []
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if line.endswith(": test"):
            names.append(line[: -len(": test")])
    return names


def npm_test_command(root: str | Path) -> list[str] | None:
    pkg = Path(root) / "package.json"
    if not pkg.is_file():
        return None
    try:
        data = json.loads(pkg.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    scripts = data.get("scripts", {}) if isinstance(data, dict) else {}
    if isinstance(scripts, dict) and "test" in scripts:
        return ["npm", "test"]
    return None


def discover_tests(root: str | Path, *, collect_runners: bool = True,
                   cargo_timeout: int = 900) -> TestDiscovery:
    """Full discovery: files + (optionally) real runner collections."""
    root = Path(root)
    discovery = TestDiscovery(root=str(root))
    discovery.files = discover_files(root)
    discovery.npm_test_command = npm_test_command(root)
    if collect_runners:
        try:
            discovery.pytest_targets = collect_pytest_targets(root)
            if discovery.pytest_targets is None and any(
                    f.language == "Python" for f in discovery.files):
                discovery.errors["pytest"] = "pytest --collect-only failed or pytest unavailable"
        except Exception as exc:  # noqa: BLE001 - recorded, not raised
            discovery.errors["pytest"] = f"{type(exc).__name__}: {exc}"
        try:
            discovery.cargo_targets = collect_cargo_targets(root, timeout=cargo_timeout)
        except Exception as exc:  # noqa: BLE001
            discovery.errors["cargo"] = f"{type(exc).__name__}: {exc}"
    return discovery


__all__ = [
    "DiscoveredTestFile",
    "TestDiscovery",
    "classify_kind",
    "collect_cargo_targets",
    "collect_pytest_targets",
    "discover_files",
    "discover_tests",
    "npm_test_command",
]
