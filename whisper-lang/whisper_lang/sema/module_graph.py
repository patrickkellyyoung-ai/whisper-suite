"""Filesystem module graph with package-relative imports and explicit visibility."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)

from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.frontend.lexer import tokenize
from whisper_lang.sema.module_resolver import CircularImportError, ModuleResolver
from whisper_lang.sema.visibility import VisibilityChecker


class ModuleGraphError(ImportError):
    pass


@dataclass(frozen=True)
class ImportSpec:
    module: str
    names: tuple[str, ...] = ()
    line: int = 1


@dataclass(frozen=True)
class ModuleInfo:
    name: str
    path: Path
    dependencies: tuple[str, ...]
    exports: frozenset[str]


def _identifier(text: str) -> bool:
    return text.isidentifier()


def _module_name(text: str, *, relative: bool = False) -> bool:
    name = text.lstrip(".") if relative else text
    return (bool(name) and all(_identifier(part) for part in name.split("."))) or (
        relative and bool(text) and not name
    )


def _import_path(parts: list[str]) -> str:
    position = 0
    while position < len(parts) and parts[position] == ".":
        position += 1
    if position < len(parts):
        if not _identifier(parts[position]):
            raise ValueError("invalid module name")
        position += 1
        while position < len(parts):
            if (parts[position] != "." or position + 1 >= len(parts)
                    or not _identifier(parts[position + 1])):
                raise ValueError("expected dotted module name")
            position += 2
    module = "".join(parts)
    if not _module_name(module, relative=True):
        raise ValueError("invalid module name")
    return module


def _scan(source: str) -> tuple[list[ImportSpec], dict[str, bool]]:
    """Read dependency/declaration headers using the shared lexer, not source regexes."""
    imports: list[ImportSpec] = []
    declarations: dict[str, bool] = {}
    statement = []
    depth = 0

    def consume():
        if not statement:
            return
        words = [token.lexeme for token in statement]
        line = statement[0].span.line
        public = words[0] == "pub"
        head = words[1:] if public else words
        if not head:
            raise ModuleGraphError(f"line {line}: incomplete pub declaration")
        if head[0] in ("import", "from"):
            if public:
                raise ModuleGraphError(f"line {line}: pub re-exports are not supported")
            try:
                if head[0] == "import":
                    alias_at = head.index("as") if "as" in head else len(head)
                    module = _import_path(head[1:alias_at])
                    if alias_at != len(head) and (
                        len(head) != alias_at + 2 or not _identifier(head[-1])
                    ):
                        raise ValueError("invalid module alias")
                    names = ()
                else:
                    import_at = head.index("import", 1)
                    module = _import_path(head[1:import_at])
                    names_list = []
                    rest = head[import_at + 1:]
                    while rest:
                        if not _identifier(rest[0]):
                            raise ValueError("expected imported name")
                        names_list.append(rest.pop(0))
                        if rest and rest[0] == "as":
                            rest.pop(0)
                            if not rest or not _identifier(rest.pop(0)):
                                raise ValueError("expected symbol alias")
                        if rest and rest.pop(0) != ",":
                            raise ValueError("expected comma between imported names")
                        if not rest and head[-1] == ",":
                            raise ValueError("trailing comma is unsupported")
                    if not names_list:
                        raise ValueError("empty named import")
                    names = tuple(names_list)
                if not _module_name(module, relative=True):
                    raise ValueError("invalid module name")
            except ValueError as exc:
                raise ModuleGraphError(f"line {line}: malformed import: {exc}") from exc
            imports.append(ImportSpec(module, names, line))
        elif depth == 0:
            if head[0] == "async":
                head = head[1:]
            if len(head) >= 2 and head[0] in (
                "fn", "struct", "type", "enum", "trait", "let", "var", "mut", "const"
            ):
                if not _identifier(head[1]):
                    raise ModuleGraphError(f"line {line}: invalid declaration name")
                if head[1] in declarations:
                    raise ModuleGraphError(f"line {line}: duplicate declaration {head[1]}")
                declarations[head[1]] = public

    for token in tokenize(source):
        if token.kind in ("NEWLINE", "EOF", "INDENT", "DEDENT") or token.lexeme in (";", "{", "}"):
            consume()
            statement.clear()
            if token.kind == "INDENT" or token.lexeme == "{":
                depth += 1
            elif token.kind == "DEDENT" or token.lexeme == "}":
                depth -= 1
        else:
            statement.append(token)
    return imports, declarations


class ModuleGraph(ModuleResolver):
    """Resolve modules from ordered roots; return dependencies before importers.

    ``pkg.wh`` and ``pkg\\__init__.wh`` are both supported, but not together
    within one root. Roots are searched in order, and local files precede stdlib.
    Named imports must be explicit ``pub`` declarations or child modules.
    """

    def __init__(self, roots: list[Path]):
        super().__init__(roots)
        if not self.roots or any(not root.is_dir() for root in self.roots):
            raise ValueError("At least one existing package root is required")
        self.modules: dict[str, ModuleInfo] = {}
        self.visibility = VisibilityChecker()

    def resolve_module_path(self, module_name: str) -> Path:
        if not isinstance(module_name, str) or not _module_name(module_name):
            raise ModuleGraphError(f"Invalid absolute module name: {module_name!r}")
        relative = Path(*module_name.split("."))
        for root in self.roots:
            candidates = [root / relative.with_suffix(".wh"), root / relative / "__init__.wh"]
            matches = []
            for candidate in candidates:
                if candidate.is_file():
                    resolved = candidate.resolve()
                    if not resolved.is_relative_to(root):
                        raise ModuleGraphError(f"Module {module_name} escapes package root {root}")
                    matches.append(resolved)
            if len(matches) > 1:
                raise ModuleGraphError(f"Ambiguous module {module_name}: {matches}")
            if matches:
                return matches[0]
        raise FileNotFoundError(f"Whisper module not found: {module_name}")

    def _exists(self, name: str) -> bool:
        try:
            self.resolve_module_path(name)
        except FileNotFoundError:
            return False
        return True

    @staticmethod
    def _absolute(spec: str, current: str, path: Path) -> str:
        if not spec.startswith("."):
            return spec
        levels = len(spec) - len(spec.lstrip("."))
        package = current.split(".") if path.name == "__init__.wh" else current.split(".")[:-1]
        if levels > len(package):
            raise ModuleGraphError(f"{current}: relative import {spec!r} escapes its package")
        prefix = package[:len(package) - levels + 1]
        tail = spec[levels:]
        return ".".join(prefix + ([tail] if tail else []))

    def build_dependency_order(self, entry_module: str) -> list[str]:
        self.modules = {}
        self.visibility = VisibilityChecker()
        visited: set[str] = set()
        active: list[str] = []
        order: list[str] = []

        def visit(name: str):
            if name in active:
                cycle = active[active.index(name):] + [name]
                raise CircularImportError("Circular import detected: " + " -> ".join(cycle))
            if name in visited:
                return
            try:
                path = self.resolve_module_path(name)
            except FileNotFoundError:
                if self.is_stdlib_module(name):
                    visited.add(name)
                    order.append(name)
                    return
                raise
            active.append(name)
            imports, declarations = _scan(path.read_text(encoding="utf-8"))
            for symbol, public in declarations.items():
                self.visibility.register(name, symbol, public)
            dependencies = []
            for spec in imports:
                target = self._absolute(spec.module, name, path)
                # "from . import sibling" does not require __init__.wh.
                package_only = bool(spec.names) and not spec.module.lstrip(".")
                base_exists = self._exists(target)
                if not package_only or (base_exists and target != name):
                    visit(target)
                    dependencies.append(target)
                for symbol in spec.names:
                    child = target + "." + symbol
                    if base_exists and symbol in self._declarations(target):
                        self.visibility.check_access(name, target, symbol)
                    elif self._exists(child):
                        visit(child)
                        dependencies.append(child)
                    elif self.is_stdlib_module(target) and not base_exists:
                        from whisper_lang.stdlib.registry import DEFAULT_STDLIB
                        if symbol not in DEFAULT_STDLIB.exports(target):
                            raise ModuleGraphError(f"{name}:{spec.line}: {target} does not export {symbol}")
                    else:
                        raise ModuleGraphError(f"{name}:{spec.line}: {target} has no symbol or module {symbol}")
            active.pop()
            visited.add(name)
            self.modules[name] = ModuleInfo(name, path, tuple(dict.fromkeys(dependencies)),
                                            frozenset(k for k, v in declarations.items() if v))
            order.append(name)

        visit(entry_module)
        return order

    def _declarations(self, name: str) -> dict[str, bool]:
        path = self.resolve_module_path(name)
        return _scan(path.read_text(encoding="utf-8"))[1]


def main() -> int:
    import pytest

    result = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" / "v02" /
                              "test_whisp_221_module_graph.py"), "-q", "-s"])
    if result == 0:
        print("WHISP-221 PASS: real nested and relative modules, visibility and cycle errors")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
