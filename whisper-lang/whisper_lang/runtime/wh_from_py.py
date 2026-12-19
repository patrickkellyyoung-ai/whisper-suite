"""Import Whisper ``.wh`` modules from Python's normal import system.

Install with :func:`install` before importing a module. Search follows Python's
``sys.path`` (or a package's ``__path__``), and each source file is evaluated
once by ``importlib`` then exposes its public top-level functions, structs, and
values as ordinary Python module attributes.
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Iterator

from whisper_lang.vm.full_runtime import run_whisper_program

__all__ = ["WhisperFinder", "WhisperLoader", "WhisperImportError", "install", "uninstall", "installed"]

_BUILTINS = {
    "__name__", "__builtins__", "Ok", "Err", "Some", "WhisperList", "_make_struct_class",
    "_wh_pyimport", "_wh_import", "_wh_from_import", "json", "json_dumps", "json_loads", "input",
}
_METADATA = {"__file__", "__loader__", "__package__", "__spec__", "__cached__", "__path__"}


class WhisperImportError(ImportError):
    """A `.wh` source file failed during import or runtime initialization."""


class WhisperLoader(importlib.abc.Loader):
    def __init__(self, path: Path):
        self.path = path.resolve()

    def create_module(self, spec):
        return None  # use importlib's standard module object

    def exec_module(self, module: ModuleType) -> None:
        try:
            source = self.path.read_text(encoding="utf-8")
            _value, _printed, env = run_whisper_program(
                source, source_path=self.path, call_main=False, capture_stdout=False,
            )
        except Exception as exc:
            raise WhisperImportError(f"cannot import Whisper module {self.path}: {type(exc).__name__}: {exc}") from exc

        for key in tuple(module.__dict__):
            if not key.startswith("_") and key not in _METADATA:
                del module.__dict__[key]
        for name, value in env.items():
            if name not in _BUILTINS and not name.startswith("_"):
                module.__dict__[name] = value
        module.__dict__["__file__"] = str(self.path)


class WhisperFinder(importlib.abc.MetaPathFinder):
    """Find a module ``name`` as ``name.wh`` on Python's search path."""

    def find_spec(self, fullname: str, path=None, target=None):
        if not fullname or any(not part.isidentifier() for part in fullname.split(".")):
            return None
        search = path if path is not None else sys.path
        leaf = fullname.rsplit(".", 1)[-1]
        for entry in search:
            try:
                candidate = Path(entry or Path.cwd()) / f"{leaf}.wh"
                if candidate.is_file():
                    loader = WhisperLoader(candidate)
                    return importlib.util.spec_from_file_location(fullname, candidate, loader=loader)
            except (OSError, TypeError, ValueError):
                continue
        return None


_finder = WhisperFinder()


def install() -> WhisperFinder:
    """Enable Python imports from ``.wh`` files; safe to call repeatedly."""
    if _finder not in sys.meta_path:
        # Let Python's built-in/frozen and ordinary filesystem importers win.
        # We only claim a module when the standard finders did not locate it.
        path_finder = importlib.machinery.PathFinder
        index = sys.meta_path.index(path_finder) + 1 if path_finder in sys.meta_path else len(sys.meta_path)
        sys.meta_path.insert(index, _finder)
    return _finder


def uninstall() -> None:
    """Remove this importer without affecting other import hooks."""
    while _finder in sys.meta_path:
        sys.meta_path.remove(_finder)


@contextmanager
def installed() -> Iterator[WhisperFinder]:
    """Temporarily enable `.wh` imports and restore the previous hook state."""
    was_installed = _finder in sys.meta_path
    finder = install()
    try:
        yield finder
    finally:
        if not was_installed:
            uninstall()
