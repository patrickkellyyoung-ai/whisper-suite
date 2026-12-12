"""APEX-051: repository scanner and inventory.

Discovers source files, languages, and build manifests in a tree
while respecting ``.gitignore`` (root and per-directory files, with
negation support), and produces a structured inventory an agent can
reason over before touching code:

* every discovered file with language, size, and line count;
* per-language file/byte totals;
* parsed manifests - ``pyproject.toml`` (project name + dependency
  count), ``package.json`` (name + dependency count), ``Cargo.toml``
  (package name + dependency count), ``requirements.txt`` (lines);
  manifest parse errors are recorded, never raised;
* a human-readable indented tree.

Always-skipped artifact directories (``.git``, ``target``, ``venv``,
``node_modules``, ``__pycache__``, ``.pytest_cache``) are excluded
before .gitignore rules apply; a user ``.gitignore`` can only exclude
more (or re-include via ``!`` patterns within scanned content).
"""
from __future__ import annotations

import fnmatch
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_SKIP_DIRS = frozenset({
    ".git", "target", "venv", ".venv", "node_modules", "__pycache__", ".pytest_cache",
})

LANGUAGE_BY_SUFFIX = {
    ".py": "Python",
    ".rs": "Rust",
    ".js": "JavaScript", ".mjs": "JavaScript", ".cjs": "JavaScript",
    ".ts": "TypeScript", ".tsx": "TypeScript",
    ".json": "JSON",
    ".toml": "TOML",
    ".md": "Markdown",
    ".html": "HTML", ".htm": "HTML",
    ".css": "CSS",
    ".sh": "Shell",
    ".yaml": "YAML", ".yml": "YAML",
    ".txt": "Text",
    ".c": "C", ".h": "C", ".cpp": "C++", ".cc": "C++", ".hpp": "C++",
    ".go": "Go",
    ".java": "Java",
    ".rb": "Ruby",
}

MANIFEST_NAMES = {"pyproject.toml", "package.json", "Cargo.toml", "requirements.txt", "setup.py"}


@dataclass
class FileEntry:
    path: str  # posix, relative to scan root
    language: str
    size_bytes: int
    lines: int | None

    def to_dict(self) -> dict:
        return {"path": self.path, "language": self.language,
                "size_bytes": self.size_bytes, "lines": self.lines}


@dataclass
class RepoInventory:
    root: str
    files: list[FileEntry] = field(default_factory=list)
    languages: dict[str, dict] = field(default_factory=dict)
    manifests: dict[str, dict] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    ignored_count: int = 0

    def files_by_language(self, language: str) -> list[FileEntry]:
        return [f for f in self.files if f.language == language]

    def total_bytes(self) -> int:
        return sum(f.size_bytes for f in self.files)

    def tree(self) -> str:
        """Indented directory listing with per-directory file counts."""
        # Build a nested view from relative paths.
        dirs: dict[str, dict] = {}

        def bucket(rel: str) -> dict:
            parts = rel.split("/")[:-1]
            node = dirs
            for part in parts:
                node = node.setdefault(part, {})
            return node

        file_names: dict[str, list[str]] = {}
        for entry in self.files:
            bucket(entry.path)[entry.path.split("/")[-1]] = {}
            file_names.setdefault(entry.path.rsplit("/", 1)[0] if "/" in entry.path else "", []).append(entry.path)

        lines: list[str] = [Path(self.root).name + "/"]

        def render(directory: str, prefix: str) -> None:
            prefix_path = Path(directory)
            children = sorted(
                (p for p in self.files if (p.path.rsplit("/", 1)[0] if "/" in p.path else "") == directory),
                key=lambda f: f.path)
            subdirs = sorted({p.path.split("/")[len(directory.split("/"))] if directory else p.path.split("/")[0]
                              for p in self.files
                              if "/" in p.path and (not directory or p.path.startswith(directory + "/"))
                              and (p.path.count("/") > (directory.count("/") if directory else -1))})
            # Directories first (with counts), then files.
            for sd in subdirs:
                sub = f"{directory}/{sd}" if directory else sd
                count = sum(1 for p in self.files if p.path.startswith(sub + "/"))
                lines.append(f"{prefix}{sd}/ ({count} files)")
                render(sub, prefix + "  ")
            for f in children:
                lines.append(f"{prefix}{f.path.split('/')[-1]}")

        render("", "")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "root": self.root,
            "files": [f.to_dict() for f in self.files],
            "file_count": len(self.files),
            "total_bytes": self.total_bytes(),
            "languages": self.languages,
            "manifests": self.manifests,
            "errors": self.errors,
            "ignored_count": self.ignored_count,
        }


@dataclass(frozen=True)
class _IgnoreRule:
    pattern: str
    negated: bool
    dir_only: bool
    base: str  # posix dir (relative to root) the .gitignore lives in; "" = root


def _parse_gitignore(path: Path, base: str) -> list[_IgnoreRule]:
    rules: list[_IgnoreRule] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return rules
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if negated:
            line = line[1:].strip()
        dir_only = line.endswith("/")
        line = line.rstrip("/")
        if line:
            rules.append(_IgnoreRule(pattern=line, negated=negated,
                                     dir_only=dir_only, base=base))
    return rules


def _is_ignored(rel_posix: str, is_dir: bool, rules: list[_IgnoreRule]) -> bool:
    ignored = False
    for rule in rules:
        base = rule.base
        if base:
            if rel_posix != base and not rel_posix.startswith(base + "/"):
                continue
            rel = rel_posix[len(base) + 1:]
        else:
            rel = rel_posix
        pat = rule.pattern
        matched = False
        if "/" in pat:
            matched = fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(rel, pat.lstrip("/"))
        else:
            matched = any(fnmatch.fnmatch(part, pat) for part in rel.split("/"))
        if matched and rule.dir_only and not is_dir:
            # A directory pattern also ignores everything beneath it.
            matched = any(fnmatch.fnmatch(part, pat) for part in rel.split("/")[:-1]) if "/" not in pat else matched
        if matched:
            ignored = not rule.negated
    return ignored


def _count_lines(path: Path) -> int | None:
    try:
        return len(path.read_text(encoding="utf-8", errors="strict").splitlines())
    except (OSError, UnicodeDecodeError):
        return None


def _manifest_info(path: Path, rel: str, errors: dict[str, str]) -> dict:
    name = path.name
    info: dict = {"path": rel}
    try:
        if name == "pyproject.toml":
            data = tomllib.loads(path.read_text(encoding="utf-8"))
            project = data.get("project", {}) if isinstance(data, dict) else {}
            info["name"] = project.get("name")
            info["dependencies"] = len(project.get("dependencies", []) or [])
        elif name == "package.json":
            data = json.loads(path.read_text(encoding="utf-8"))
            info["name"] = data.get("name")
            deps = {}
            for key in ("dependencies", "devDependencies"):
                if isinstance(data.get(key), dict):
                    deps.update(data[key])
            info["dependencies"] = len(deps)
        elif name == "Cargo.toml":
            data = tomllib.loads(path.read_text(encoding="utf-8"))
            package = data.get("package", {}) if isinstance(data, dict) else {}
            info["name"] = package.get("name")
            deps = data.get("dependencies", {}) if isinstance(data, dict) else {}
            info["dependencies"] = len(deps) if isinstance(deps, dict) else 0
        elif name == "requirements.txt":
            lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines()
                     if ln.strip() and not ln.strip().startswith("#")]
            info["dependencies"] = len(lines)
        elif name == "setup.py":
            info["dependencies"] = None
    except Exception as exc:  # noqa: BLE001 - recorded, never raised
        errors[rel] = f"{type(exc).__name__}: {exc}"
    return info


def scan_repository(root: str | Path) -> RepoInventory:
    """Scan `root` into a RepoInventory respecting .gitignore rules."""
    root = Path(root)
    inventory = RepoInventory(root=str(root))
    if not root.is_dir():
        inventory.errors[str(root)] = "scan root is not a directory"
        return inventory

    def walk(dir_path: Path, rel_dir: str, inherited: list[_IgnoreRule]) -> None:
        local_rules = list(inherited)
        gitignore = dir_path / ".gitignore"
        if gitignore.is_file():
            local_rules.extend(_parse_gitignore(gitignore, rel_dir))
        for child in sorted(dir_path.iterdir(), key=lambda p: p.name):
            rel = child.relative_to(root).as_posix()
            if child.is_dir():
                if child.name in DEFAULT_SKIP_DIRS:
                    inventory.ignored_count += 1
                    continue
                if _is_ignored(rel, True, local_rules):
                    inventory.ignored_count += 1
                    continue
                walk(child, rel, local_rules)
            elif child.is_file():
                if child.name == ".gitignore" and rel_dir == "" or child.name == ".gitignore":
                    # .gitignore itself is inventoried like any text file.
                    pass
                if _is_ignored(rel, False, local_rules):
                    inventory.ignored_count += 1
                    continue
                language = LANGUAGE_BY_SUFFIX.get(child.suffix.lower(), "Other")
                entry = FileEntry(
                    path=rel, language=language,
                    size_bytes=child.stat().st_size,
                    lines=_count_lines(child) if language != "Other" else None)
                inventory.files.append(entry)
                agg = inventory.languages.setdefault(language, {"files": 0, "bytes": 0})
                agg["files"] += 1
                agg["bytes"] += entry.size_bytes
                if child.name in MANIFEST_NAMES:
                    inventory.manifests[rel] = _manifest_info(child, rel, inventory.errors)

    walk(root, "", [])
    inventory.files.sort(key=lambda f: f.path)
    return inventory


__all__ = [
    "DEFAULT_SKIP_DIRS",
    "LANGUAGE_BY_SUFFIX",
    "FileEntry",
    "RepoInventory",
    "scan_repository",
]
