"""APEX-055: grounded repository architecture summary.

Produces a deterministic architecture report for a repository that is
built **only** from facts observed on disk:

* the inventory (files, languages, byte/line totals) comes from the
  real repository scan (``repo_scan.scan_repository``), which respects
  ``.gitignore`` and skips build artifacts;
* every symbol mention is a real AST/regex symbol extracted by
  ``symbol_index.SymbolIndex`` with its exact 1-based definition line;
* manifests are parsed from their actual contents;
* dependency edges come from ``dep_graph.DependencyGraph`` import
  resolution and only name files that exist in the scan.

Nothing is guessed or generated from a language model: every claim in
the report is a :class:`Citation` of the form ``path`` or
``path:line symbol``, and :meth:`ArchitectureSummary.verify` re-opens
the source files to prove each cited file exists and each cited symbol
literally appears on its cited line. A summary whose citations do not
resolve is reported as ungrounded instead of silently trusted.

The report is byte-for-byte deterministic (sorted keys, no timestamps,
no absolute paths) so it can be diffed across runs.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .dep_graph import DependencyGraph
from .repo_scan import scan_repository
from .symbol_index import SymbolIndex

#: Symbol kinds a key-symbol citation may reference (top-level names only).
KEY_SYMBOL_KINDS = ("class", "function")

#: Upper bound on dependency edges printed, keeps reports readable.
MAX_DEPENDENCY_EDGES = 200


class SummaryError(ValueError):
    """Invalid summary request (bad root, unreadable citation)."""


@dataclass(frozen=True)
class Citation:
    """A single grounded claim: a file, or a symbol at an exact line."""

    path: str
    line: int | None = None
    symbol: str | None = None
    kind: str = "file"

    def render(self) -> str:
        if self.line is None:
            return self.path
        base = f"{self.path}:{self.line}"
        return f"{base} {self.symbol}" if self.symbol else base

    def to_dict(self) -> dict:
        return {"path": self.path, "line": self.line,
                "symbol": self.symbol, "kind": self.kind}


@dataclass
class ArchitectureSummary:
    """Deterministic, fully grounded architecture report."""

    root_name: str
    project_name: str | None
    file_count: int
    total_bytes: int
    languages: dict[str, dict]
    packages: list[dict]
    entrypoints: list[Citation]
    manifests: list[dict]
    dependencies: list[dict]
    citations: list[Citation] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)

    # -- rendering -------------------------------------------------------------
    def to_markdown(self) -> str:
        """Markdown report; identical inputs always yield identical text."""
        lines: list[str] = []
        title = self.project_name or self.root_name
        lines.append(f"# Architecture Summary - {title}")
        lines.append("")
        lines.append(
            f"Grounded in {self.file_count} scanned files "
            f"({self.total_bytes} bytes) under `{self.root_name}`."
        )
        lines.append("")

        lines.append("## Languages")
        lines.append("")
        if self.languages:
            lines.append("| Language | Files | Bytes |")
            lines.append("| --- | ---: | ---: |")
            for name in sorted(self.languages):
                agg = self.languages[name]
                lines.append(f"| {name} | {agg['files']} | {agg['bytes']} |")
        else:
            lines.append("_No source files discovered._")
        lines.append("")

        lines.append("## Packages")
        lines.append("")
        if self.packages:
            for pkg in self.packages:
                lines.append(
                    f"### `{pkg['path']}` - {pkg['modules']} modules, "
                    f"{pkg['lines']} lines"
                )
                lines.append("")
                for sym in pkg["symbols"]:
                    cite = Citation(pkg["path"] + "/" + sym["file"],
                                    sym["line"], sym["name"], sym["kind"])
                    lines.append(f"- `{cite.render()}` ({sym['kind']})")
                if not pkg["symbols"]:
                    lines.append("- _no top-level symbols_")
                lines.append("")
        else:
            lines.append("_No packages discovered._")
            lines.append("")

        lines.append("## Entry points")
        lines.append("")
        if self.entrypoints:
            for cite in self.entrypoints:
                lines.append(f"- `{cite.render()}`")
        else:
            lines.append("_No `main` entry points found._")
        lines.append("")

        lines.append("## Manifests")
        lines.append("")
        if self.manifests:
            for man in self.manifests:
                bits = [f"`{man['path']}`"]
                if man.get("name") is not None:
                    bits.append(f"name={man['name']}")
                if man.get("dependencies") is not None:
                    bits.append(f"dependencies={man['dependencies']}")
                lines.append("- " + ", ".join(bits))
        else:
            lines.append("_No manifests found._")
        lines.append("")

        lines.append("## Internal dependencies")
        lines.append("")
        if self.dependencies:
            for edge in self.dependencies:
                lines.append(f"- `{edge['src']}` -> `{edge['dst']}`")
            if len(self.dependencies) >= MAX_DEPENDENCY_EDGES:
                lines.append("")
                lines.append(f"_Capped at {MAX_DEPENDENCY_EDGES} edges._")
        else:
            lines.append("_No internal import edges resolved._")
        lines.append("")

        if self.errors:
            lines.append("## Scan errors (recorded, not raised)")
            lines.append("")
            for path in sorted(self.errors):
                lines.append(f"- `{path}`: {self.errors[path]}")
            lines.append("")

        return "\n".join(lines).rstrip() + "\n"

    def to_dict(self) -> dict:
        return {
            "root_name": self.root_name,
            "project_name": self.project_name,
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "languages": {k: dict(self.languages[k]) for k in sorted(self.languages)},
            "packages": self.packages,
            "entrypoints": [c.to_dict() for c in self.entrypoints],
            "manifests": self.manifests,
            "dependencies": self.dependencies,
            "citations": [c.to_dict() for c in self.citations],
            "errors": dict(sorted(self.errors.items())),
        }

    # -- grounding -------------------------------------------------------------
    def all_citations(self) -> list[Citation]:
        """Every claim the report makes, deduplicated, in report order."""
        seen: set[tuple] = set()
        out: list[Citation] = []

        def add(cite: Citation) -> None:
            key = (cite.path, cite.line, cite.symbol)
            if key in seen:
                return
            seen.add(key)
            out.append(cite)

        for man in self.manifests:
            add(Citation(man["path"], kind="manifest"))
        for pkg in self.packages:
            for sym in pkg["symbols"]:
                add(Citation(pkg["path"] + "/" + sym["file"], sym["line"],
                             sym["name"], sym["kind"]))
        for cite in self.entrypoints:
            add(cite)
        return out

    def verify(self, root: str | Path) -> dict:
        """Re-open source files and prove every citation is real.

        For file citations the path must exist inside ``root``. For
        symbol citations the file must have that line and the cited
        symbol must literally occur on that exact line (so a stale or
        invented line number fails verification instead of passing).
        """
        root = Path(root).resolve()
        problems: list[str] = []
        checked = 0
        # Verify the report's own claim list; fall back to rebuilding it
        # for summaries assembled by hand from packages/entrypoints.
        cites = list(self.citations) if self.citations else self.all_citations()
        for cite in cites:
            checked += 1
            rel = cite.path.replace("\\", "/")
            if rel.startswith("/") or ".." in rel.split("/"):
                problems.append(f"{cite.render()}: path escapes repository root")
                continue
            target = root / rel
            try:
                resolved = target.resolve()
            except OSError as exc:  # pragma: no cover - defensive
                problems.append(f"{cite.render()}: unreadable ({exc})")
                continue
            if root not in resolved.parents and resolved != root:
                problems.append(f"{cite.render()}: path escapes repository root")
                continue
            if not target.is_file():
                problems.append(f"{cite.render()}: cited file does not exist")
                continue
            if cite.line is None:
                continue
            if cite.line < 1:
                problems.append(f"{cite.render()}: invalid line number")
                continue
            try:
                text_lines = target.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError as exc:  # pragma: no cover - defensive
                problems.append(f"{cite.render()}: unreadable ({exc})")
                continue
            if cite.line > len(text_lines):
                problems.append(
                    f"{cite.render()}: file has only {len(text_lines)} lines")
                continue
            if cite.symbol is not None and cite.symbol not in text_lines[cite.line - 1]:
                problems.append(
                    f"{cite.render()}: symbol not found on cited line: "
                    f"{text_lines[cite.line - 1].strip()!r}")
        return {
            "ok": not problems,
            "checked": checked,
            "problems": problems,
        }


def summarize_repository(
    root: str | Path,
    *,
    symbols_per_package: int = 3,
    max_files: int | None = None,
) -> ArchitectureSummary:
    """Build a grounded architecture summary for the tree at `root`."""
    root = Path(root)
    if not root.is_dir():
        raise SummaryError(f"summary root is not a directory: {root}")

    inventory = scan_repository(root)
    summary = ArchitectureSummary(
        root_name=root.resolve().name,
        project_name=None,
        file_count=0,
        total_bytes=0,
        languages={},
        packages=[],
        entrypoints=[],
        manifests=[],
        dependencies=[],
        errors=dict(inventory.errors),
    )

    files = inventory.files
    if max_files is not None:
        files = files[:max_files]
    summary.file_count = len(files)
    summary.total_bytes = sum(f.size_bytes for f in files)
    for entry in files:
        agg = summary.languages.setdefault(
            entry.language, {"files": 0, "bytes": 0})
        agg["files"] += 1
        agg["bytes"] += entry.size_bytes

    # -- manifests, straight from their parsed contents -----------------------
    for rel in sorted(inventory.manifests):
        info = dict(inventory.manifests[rel])
        info["path"] = rel
        summary.manifests.append(info)
    for man in summary.manifests:
        if summary.project_name is None and man.get("name"):
            summary.project_name = man["name"]

    # -- symbols, straight from the real index --------------------------------
    index = SymbolIndex.build(root)
    summary.errors.update(index.errors)
    by_file: dict[str, list] = {}
    for sym in index.all_symbols():
        by_file.setdefault(sym.file, []).append(sym)

    package_files: dict[str, list] = {}
    for entry in files:
        if entry.language not in ("Python", "Rust", "JavaScript", "TypeScript"):
            continue
        parent = entry.path.rsplit("/", 1)[0] if "/" in entry.path else ""
        package_files.setdefault(parent, []).append(entry)

    for pkg_path in sorted(package_files):
        entries = sorted(package_files[pkg_path], key=lambda e: e.path)
        key_symbols: list[dict] = []
        for entry in entries:
            for sym in sorted(by_file.get(entry.path, []), key=lambda s: s.line):
                if sym.parent is not None or sym.kind not in KEY_SYMBOL_KINDS:
                    continue
                if len(key_symbols) >= symbols_per_package:
                    break
                key_symbols.append({
                    "name": sym.name,
                    "kind": sym.kind,
                    "line": sym.line,
                    "file": entry.path.rsplit("/", 1)[-1],
                })
            if len(key_symbols) >= symbols_per_package:
                break
        summary.packages.append({
            "path": pkg_path or ".",
            "modules": len(entries),
            "lines": sum(e.lines or 0 for e in entries),
            "symbols": key_symbols,
        })

    # -- entry points: an actual `def main` at module level -------------------
    seen_entry: set[tuple[str, int]] = set()
    for sym in index.all_symbols():
        if sym.kind == "function" and sym.name == "main" and sym.parent is None:
            key = (sym.file, sym.line)
            if key in seen_entry:
                continue
            seen_entry.add(key)
            summary.entrypoints.append(
                Citation(sym.file, sym.line, "main", "entrypoint"))
    summary.entrypoints.sort(key=lambda c: (c.path, c.line or 0))

    # -- dependencies, only edges whose endpoints are scanned files -----------
    graph = DependencyGraph.build(root)
    summary.errors.update(graph.parse_errors)
    edges: list[dict] = []
    for src in sorted(graph.edges):
        for dst in sorted(graph.edges[src]):
            edges.append({"src": src, "dst": dst})
    summary.dependencies = edges[:MAX_DEPENDENCY_EDGES]
    index.close()

    summary.citations = summary.all_citations()
    return summary


def verify_summary(summary: ArchitectureSummary, root: str | Path) -> dict:
    """Convenience wrapper around :meth:`ArchitectureSummary.verify`."""
    return summary.verify(root)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    root = Path(argv[0] if argv else ".")
    summary = summarize_repository(root)
    print(summary.to_markdown())
    report = summary.verify(root)
    print(f"citations checked: {report['checked']}")
    if not report["ok"]:
        for problem in report["problems"]:
            print(f"UNGROUNDED: {problem}", file=sys.stderr)
        return 1
    print("APEX055_REPO_SUMMARY_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "KEY_SYMBOL_KINDS",
    "MAX_DEPENDENCY_EDGES",
    "ArchitectureSummary",
    "Citation",
    "SummaryError",
    "summarize_repository",
    "verify_summary",
]
