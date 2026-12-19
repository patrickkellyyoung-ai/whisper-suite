"""Cross-file module & package import resolver for Whisper (.wh)."""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

from whisper_lang.stdlib.registry import DEFAULT_STDLIB


class CircularImportError(ImportError):
    """Raised when a circular .wh module import is detected."""


_IMPORT_RE = re.compile(r"^\s*(?:import|from)\s+([A-Za-z_][A-Za-z0-9_.]*)", re.MULTILINE)


class ModuleResolver:
    """Resolve cross-file .wh imports from source roots and detect cycles."""

    def __init__(self, roots: list[Path]) -> None:
        self.roots = [Path(r).resolve() for r in roots]

    def resolve_module_path(self, module_name: str) -> Path:
        rel = Path(*module_name.split(".")).with_suffix(".wh")
        for root in self.roots:
            cand = root / rel
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"Whisper module not found: {module_name}")

    def is_stdlib_module(self, module_name: str) -> bool:
        """Whether an import is supplied by the built-in stdlib, not a .wh file."""
        return DEFAULT_STDLIB.is_stdlib_module(module_name)

    def extract_imports(self, source: str) -> list[str]:
        return _IMPORT_RE.findall(source)

    def build_dependency_order(self, entry_module: str) -> list[str]:
        """Return topological load order for entry_module, raising CircularImportError on cycles."""
        visited: set[str] = set()
        visiting: list[str] = []
        order: list[str] = []

        def _dfs(mod: str) -> None:
            if mod in visited:
                return
            if mod in visiting:
                cycle = " -> ".join(visiting[visiting.index(mod) :] + [mod])
                raise CircularImportError(f"Circular import detected: {cycle}")
            visiting.append(mod)
            if self.is_stdlib_module(mod):
                visiting.pop()
                visited.add(mod)
                order.append(mod)
                return
            path = self.resolve_module_path(mod)
            src = path.read_text(encoding="utf-8")
            for dep in self.extract_imports(src):
                _dfs(dep)
            visiting.pop()
            visited.add(mod)
            order.append(mod)

        _dfs(entry_module)
        return order


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "main.wh").write_text("import util.math\nlet x = 1\n", encoding="utf-8")
        (root / "util").mkdir()
        (root / "util" / "math.wh").write_text("fun add(a, b): return a + b\n", encoding="utf-8")

        res = ModuleResolver([root])
        assert res.build_dependency_order("main") == ["util.math", "main"]

        (root / "a.wh").write_text("import b\n", encoding="utf-8")
        (root / "b.wh").write_text("import a\n", encoding="utf-8")
        try:
            res.build_dependency_order("a")
            raise AssertionError("Expected CircularImportError")
        except CircularImportError:
            pass

    print("WHISP_028_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
