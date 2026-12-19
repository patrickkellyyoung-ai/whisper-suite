"""WHISP-408: actionable missing-package diagnostics for `pyimport`.

When a Whisper program does ``pyimport requests`` and the package is
not installed, the raw ``ModuleNotFoundError: No module named
'requests'`` tells the user nothing about what to do. This module
turns that failure into an actionable diagnostic naming the PyPI
package to install (import name and distribution name differ for the
usual suspects — ``sklearn`` vs ``scikit-learn``, ``PIL`` vs
``Pillow``) and the exact remedy:

    Run: whisper pkg py-add requests

``PyImportBridge.pyimport`` raises :class:`MissingPackageError` (a
``ModuleNotFoundError`` subclass, so existing handlers keep working)
carrying the formatted diagnostic; ``import_or_diagnose`` offers the
same behaviour to any bridge code.
"""
from __future__ import annotations

import difflib
import importlib
import importlib.util
import sys

# import-name -> PyPI distribution name, for the mismatches that bite.
PYPI_NAMES = {
    "sklearn": "scikit-learn",
    "PIL": "Pillow",
    "cv2": "opencv-python",
    "bs4": "beautifulsoup4",
    "yaml": "PyYAML",
    "dotenv": "python-dotenv",
    "git": "GitPython",
    "attr": "attrs",
    "dateutil": "python-dateutil",
    "docx": "python-docx",
    "pptx": "python-pptx",
    "Crypto": "pycryptodome",
    "jwt": "PyJWT",
    "serial": "pyserial",
    "wx": "wxPython",
    "OpenGL": "PyOpenGL",
    "igv": "pyigv",
}


def top_level(module_name: str) -> str:
    if not isinstance(module_name, str) or not module_name.strip():
        raise ValueError(f"module name must be a non-empty string, got {module_name!r}")
    return module_name.strip().split(".")[0]


def pypi_name(module_name: str) -> str:
    top = top_level(module_name)
    return PYPI_NAMES.get(top, top)


def py_add_command(module_name: str) -> str:
    return f"whisper pkg py-add {pypi_name(module_name)}"


def _is_stdlib(top: str) -> bool:
    return top in getattr(sys, "stdlib_module_names", set())


def format_diagnostic(module_name: str, *, context: str = "pyimport",
                      exc: BaseException | None = None) -> str:
    top = top_level(module_name)
    dist = pypi_name(module_name)
    lines = [
        f"whisper: cannot {context} '{module_name}': No module named '{top}'",
    ]
    if exc is not None and str(exc) not in lines[0]:
        lines.append(f"  ({type(exc).__name__}: {exc})")
    if _is_stdlib(top):
        lines.append(
            f"  '{top}' is a standard-library module — it should ship with "
            f"Python {sys.version_info.major}.{sys.version_info.minor}; "
            f"check that the project interpreter is a full CPython install.")
    elif dist != top:
        lines.append(
            f"  the import name '{top}' is provided by the PyPI package '{dist}'")
    lines += [
        "  The package is not installed in the project environment.",
        f"  Run: {py_add_command(module_name)}",
    ]
    return "\n".join(lines)


class MissingPackageError(ModuleNotFoundError):
    """ModuleNotFoundError carrying an actionable install diagnostic."""

    def __init__(self, module_name: str, *, context: str = "pyimport",
                 exc: BaseException | None = None):
        self.module_name = module_name
        self.top_level = top_level(module_name)
        self.pypi_name = pypi_name(module_name)
        self.command = py_add_command(module_name)
        self.diagnostic = format_diagnostic(module_name, context=context, exc=exc)
        super().__init__(self.diagnostic, name=self.top_level)


def _find_spec_safe(name: str):
    try:
        return importlib.util.find_spec(name)
    except (ModuleNotFoundError, ValueError, AttributeError):
        return None


def diagnose(module_name: str, *, context: str = "pyimport") -> MissingPackageError | None:
    """Return a MissingPackageError if ``module_name`` cannot be imported
    in this environment, else None. Also suggests near-miss names."""
    top = top_level(module_name)
    if _find_spec_safe(top) is not None:
        return None
    err = MissingPackageError(module_name, context=context)
    close = difflib.get_close_matches(
        top, list(PYPI_NAMES) + list(getattr(sys, "stdlib_module_names", [])),
        n=1, cutoff=0.75)
    if close and close[0] != top:
        err.diagnostic += f"\n  did you mean '{close[0]}'?"
        err.args = (err.diagnostic,)
    return err


def import_or_diagnose(module_name: str, *, context: str = "pyimport"):
    """Import ``module_name`` or raise MissingPackageError with the remedy."""
    top = top_level(module_name)
    try:
        return importlib.import_module(top if "." not in module_name else module_name)
    except ModuleNotFoundError as exc:
        # A missing submodule of an installed top-level package: still
        # actionable, but name the top-level distribution.
        if _find_spec_safe(top) is not None and "." in module_name:
            err = MissingPackageError(module_name, context=context, exc=exc)
            err.diagnostic = (
                f"whisper: cannot {context} '{module_name}': {exc}\n"
                f"  '{top}' is installed, but '{module_name}' was not found inside it.\n"
                f"  Run: {py_add_command(module_name)}")
            err.args = (err.diagnostic,)
            raise err from exc
        raise MissingPackageError(module_name, context=context, exc=exc) from exc
