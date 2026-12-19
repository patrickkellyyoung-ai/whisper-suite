"""WHISP-514: JS bundler — multi-file `.wh` imports into one `.js` file.

Walks the import graph from an entry ``.wh`` file (``import foo`` /
``from foo import bar`` statements resolved to sibling ``.wh`` files,
dotted names to subdirectories), detects cycles, strips import
lines, compiles each module with the WHISP-506 JS compiler
(``auto_main`` off except for the entry), and concatenates them in
dependency order (post-order DFS, entry last) under a header listing
the module order. Duplicate top-level function names across modules
are a typed error rather than a silent JS collision, as are missing
files, missing ``from``-imported names, and import cycles.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from whisper_lang.codegen.js_compiler import JsCompileError, compile_source
from whisper_lang.frontend.parser import ImportStmt, parse_program
from whisper_lang.frontend.stmt_parser import VarDeclStmt

_IMPORT_LINE_RE = re.compile(
    r"^\s*(import\s+[A-Za-z_][\w.]*(\s+as\s+\w+)?|from\s+[A-Za-z_][\w.]*\s+import\s+.+)\s*$")


class JsBundleError(ValueError):
    pass


@dataclass
class BundleResult:
    path: Path
    entry: Path
    modules: list = field(default_factory=list)  # relative paths, dep order
    js: str = ""


def _resolve_import(importer: Path, module_name: str) -> Path:
    parts = module_name.split(".")
    candidate = importer.parent.joinpath(*parts[:-1], parts[-1] + ".wh") \
        if len(parts) > 1 else importer.parent / (parts[0] + ".wh")
    if not candidate.is_file():
        alt = importer.parent.joinpath(*parts) / "__init__.wh"
        if alt.is_file():
            return alt
        raise JsBundleError(
            f"{importer.name}: cannot resolve import {module_name!r} "
            f"(looked for {candidate})")
    return candidate.resolve()


def _imports_of(source: str) -> list[ImportStmt]:
    try:
        ast = parse_program(source)
    except SyntaxError as exc:
        raise JsBundleError(f"syntax error while scanning imports: {exc}") from exc
    found = [s for s in ast.statements if isinstance(s, ImportStmt)]
    for fn in ast.functions:
        found.extend(s for s in fn.body if isinstance(s, ImportStmt))
    return found


def _top_level_names(source: str) -> set[str]:
    ast = parse_program(source)
    names = {fn.name for fn in ast.functions}
    names.update(s.name for s in ast.statements if isinstance(s, VarDeclStmt))
    return names


def _strip_import_lines(source: str) -> str:
    kept = [line for line in source.splitlines()
            if not _IMPORT_LINE_RE.match(line)]
    return "\n".join(kept) + "\n"


@dataclass
class _Module:
    path: Path
    source: str
    imports: list


def _collect(entry: Path) -> list[_Module]:
    order: list[_Module] = []
    seen: dict[Path, _Module] = {}
    visiting: list[Path] = []

    def visit(path: Path):
        path = path.resolve()
        if path in visiting:
            cycle = " -> ".join(p.name for p in visiting + [path])
            raise JsBundleError(f"import cycle detected: {cycle}")
        if path in seen:
            return
        if not path.is_file():
            raise JsBundleError(f"module file not found: {path}")
        visiting.append(path)
        try:
            source = path.read_text(encoding="utf-8")
            imports = _imports_of(source)
            module = _Module(path, source, imports)
            seen[path] = module
            for imp in imports:
                visit(_resolve_import(path, imp.module))
            for imp in imports:
                if getattr(imp, "alias", None):
                    raise JsBundleError(
                        f"{path.name}: aliased imports (as {imp.alias}) are not "
                        f"supported by the bundler; import the module by its own name")
            # Validate from-imports name real top-level symbols.
            for imp in imports:
                wanted = getattr(imp, "names", ()) or ()
                if wanted:
                    dep_path = _resolve_import(path, imp.module)
                    dep_names = _top_level_names(seen[dep_path].source)
                    missing = [n for n in wanted if n not in dep_names]
                    if missing:
                        raise JsBundleError(
                            f"{path.name}: cannot import {missing} from "
                            f"{imp.module!r} (available: {sorted(dep_names)})")
            order.append(module)
        finally:
            visiting.remove(path)

    visit(entry)
    return order


def _check_collisions(modules: list[_Module]) -> None:
    owners: dict[str, Path] = {}
    for module in modules:
        for name in _top_level_names(module.source):
            if name in owners and owners[name] != module.path:
                raise JsBundleError(
                    f"duplicate top-level name {name!r} in {owners[name].name} "
                    f"and {module.path.name}; rename one before bundling")
            owners[name] = module.path


def bundle(entry_path, out_path=None) -> BundleResult:
    """Bundle ``entry_path`` and its local imports into one .js file."""
    entry = Path(entry_path)
    if not entry.is_file():
        raise JsBundleError(f"entry file not found: {entry}")
    modules = _collect(entry)
    _check_collisions(modules)
    base = entry.resolve().parent
    rel_names = []
    parts = []
    for module in modules:
        try:
            rel = str(module.path.relative_to(base))
        except ValueError:
            rel = module.path.name
        rel_names.append(rel)
    parts.append("// Bundle generated by Whisper JS bundler (WHISP-514).")
    parts.append(f"// Entry: {entry.resolve().name}")
    parts.append("// Modules (dependency order): " + ", ".join(rel_names))
    parts.append("")
    for module in modules:
        is_entry = module.path == entry.resolve()
        stripped = _strip_import_lines(module.source)
        try:
            js = compile_source(stripped, source_name=module.path.name,
                                auto_main=is_entry)
        except JsCompileError as exc:
            raise JsBundleError(f"{module.path.name}: {exc}") from exc
        body_lines = [line for line in js.splitlines()
                      if not line.startswith("// Generated by")
                      and not line.startswith("// Whisper ->")]
        label = str(module.path.relative_to(base)) \
            if module.path.is_relative_to(base) else module.path.name
        parts.append(f"// ---- module: {label} ----")
        parts.extend(body_lines)
        parts.append("")
    bundled = "\n".join(parts).rstrip() + "\n"
    dest = Path(out_path) if out_path else entry.with_suffix(".js")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(bundled, encoding="utf-8")
    return BundleResult(path=dest, entry=entry.resolve(),
                        modules=rel_names, js=bundled)


__all__ = ["JsBundleError", "BundleResult", "bundle"]
