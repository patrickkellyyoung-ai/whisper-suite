"""WHISP-396: pyimport v2 -- `from py:pkg import a, b` and dotted submodules.

v1 could only do ``pyimport pkg``: one module, one binding, no names. v2 adds
the syntax real programs need -- selective imports with aliases, dotted
submodule paths, and import errors that say what to type instead:

```whisper
from py:os.path import join as join_paths, basename
from py:math import sqrt
pyimport json
pyimport xml.etree.ElementTree
```

Semantics follow Python's own rules, which is what a Python-interop bridge
should do:

* ``from py:pkg.sub import name`` imports the module ``pkg.sub`` and binds
  ``name`` to that attribute (missing attributes get a "did you mean" hint).
* ``from py:os import path`` binds the *submodule* ``os.path`` when the
  attribute is itself a module.
* ``pyimport pkg.sub`` binds the root package ``pkg`` (exactly like
  ``import pkg.sub``), while recording that ``pkg.sub`` was loaded.
* ``pyimport pkg as alias`` binds ``alias``.
* Wildcard imports are refused: an auto-fixer cannot guess what ``*`` was
  meant to bring in.

Everything resolves through an injectable ``loader`` so a host can sandbox or
audit module loading; the default is :func:`importlib.import_module`.
"""

from __future__ import annotations

import difflib
import importlib
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from collections.abc import Mapping
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

__all__ = [
    "PyImportError",
    "ImportBinding",
    "PyImportRequest",
    "PyImportNamespace",
    "parse_import_line",
    "parse_imports",
    "split_import_lines",
    "execute_wh_with_imports",
    "main",
]

Loader = Callable[[str], Any]


class PyImportError(ImportError):
    """A `py:` import that cannot be satisfied, with an actionable message."""

    def __init__(self, message: str, *, module: str = "", name: str = "", line: int = 0) -> None:
        where = f" (line {line})" if line else ""
        # ImportError owns a `name` member and resets it in __init__, so it is
        # set again afterwards or it would silently read back as None.
        super().__init__(f"{message}{where}", name=name or None)
        self.module = module
        self.name = name
        self.line = line


@dataclass(frozen=True)
class PyImportRequest:
    """What one import line asked for, before anything is loaded."""

    kind: str                 # "from" | "module"
    module: str               # dotted Python module path, e.g. "os.path"
    names: Tuple[str, ...] = ()
    aliases: Dict[str, str] = field(default_factory=dict)
    alias: str = ""           # for `pyimport pkg as alias`
    line: int = 0
    raw: str = ""

    @property
    def dotted(self) -> bool:
        return "." in self.module


@dataclass(frozen=True)
class ImportBinding:
    """A name that was bound, and exactly what it points at."""

    name: str
    module: str
    target: str
    kind: str = "name"        # "name" | "module" | "submodule"
    line: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "module": self.module,
            "target": self.target,
            "kind": self.kind,
            "line": self.line,
        }


# --------------------------------------------------------------------- parsing
def _split_names(body: str, line_no: int, raw: str) -> Tuple[Tuple[str, ...], Dict[str, str]]:
    names: List[str] = []
    aliases: Dict[str, str] = {}
    for part in body.split(","):
        piece = part.strip()
        if not piece:
            continue
        if piece == "*":
            raise PyImportError(
                "wildcard `*` imports are not supported; list the names you need",
                name="*",
                line=line_no,
            )
        words = piece.split()
        if len(words) == 1:
            if not words[0].isidentifier():
                raise PyImportError(f"invalid imported name {words[0]!r} in {raw!r}", line=line_no)
            names.append(words[0])
        elif len(words) == 3 and words[1] == "as":
            target, alias = words[0], words[2]
            if not target.isidentifier() or not alias.isidentifier():
                raise PyImportError(f"invalid aliased import {piece!r}", line=line_no)
            if target in aliases:
                raise PyImportError(f"duplicate alias for {target!r} in {raw!r}", line=line_no)
            aliases[target] = alias
        else:
            raise PyImportError(f"cannot read imported name {piece!r}", line=line_no)
    if not names and not aliases:
        raise PyImportError(f"`{raw.strip()}` imports nothing", line=line_no)
    return tuple(names), aliases


def parse_import_line(line: str, line_no: int = 0) -> Optional[PyImportRequest]:
    """Parse one line; ``None`` means "not an import", errors mean malformed."""
    raw = line
    text = line.strip()
    if not text or text.startswith("//") or text.startswith("#"):
        return None

    if text.startswith("from py:"):
        rest = text[len("from py:"):]
        if " import " not in rest:
            raise PyImportError(f"expected `import <name>` in {text!r}", line=line_no)
        module_part, names_part = rest.split(" import ", 1)
        module = module_part.strip().rstrip(";").strip()
        if not module or not all(part.isidentifier() for part in module.split(".")):
            raise PyImportError(f"invalid Python module path {module!r}", line=line_no)
        names, aliases = _split_names(names_part.rstrip(";"), line_no, raw)
        return PyImportRequest(kind="from", module=module, names=names, aliases=aliases,
                               line=line_no, raw=raw)

    if text == "pyimport" or text.startswith("pyimport "):
        rest = text[len("pyimport"):].rstrip(";").strip()
        return _module_request(rest, line_no, raw)

    if text == "import py:" or text.startswith("import py:"):
        rest = text[len("import py:"):].rstrip(";").strip()
        return _module_request(rest, line_no, raw)

    return None


def _module_request(rest: str, line_no: int, raw: str) -> PyImportRequest:
    words = rest.split()
    alias = ""
    if len(words) == 3 and words[1] == "as":
        rest, alias = words[0], words[2]
        if not alias.isidentifier():
            raise PyImportError(f"invalid alias {alias!r}", line=line_no)
    elif len(words) != 1:
        raise PyImportError(f"cannot read module import {raw.strip()!r}", line=line_no)
    module = rest.strip()
    if not module or not all(part.isidentifier() for part in module.split(".")):
        raise PyImportError(f"invalid Python module path {module!r}", line=line_no)
    return PyImportRequest(kind="module", module=module, alias=alias, line=line_no, raw=raw)


def parse_imports(source: str) -> Tuple[List[PyImportRequest], List[int]]:
    """Every import in ``source`` plus the 1-based lines that carried them."""
    requests: List[PyImportRequest] = []
    import_lines: List[int] = []
    for line_no, line in enumerate(source.splitlines(), start=1):
        request = parse_import_line(line, line_no)
        if request is not None:
            requests.append(request)
            import_lines.append(line_no)
    return requests, import_lines


def split_import_lines(source: str) -> Tuple[str, List[PyImportRequest]]:
    """Strip import lines and return the remaining program with its requests.

    Import lines are replaced by nothing, so the reported line numbers of the
    program body stay unchanged and diagnostics still point at the right line.
    """
    requests, import_lines = parse_imports(source)
    kept = []
    for line_no, line in enumerate(source.splitlines(), start=1):
        kept.append("" if line_no in import_lines else line)
    return "\n".join(kept), requests


# ------------------------------------------------------------------- namespace
def _suggest(word: str, options: Sequence[str], limit: int = 3) -> str:
    matches = difflib.get_close_matches(word, list(options), n=limit, cutoff=0.6)
    if not matches:
        return ""
    return "; did you mean " + ", ".join(f"`{m}`" for m in matches) + "?"


def _stdlib_names() -> List[str]:
    names = getattr(sys, "stdlib_module_names", None)
    if names:
        return sorted(names)
    return sorted({name.split(".")[0] for name in sys.modules if name})


class PyImportNamespace(Mapping):
    """Bindings produced by ``py:`` imports, resolving modules on demand.

    The object satisfies the mapping protocol, so it can be splatted into an
    interpreter's globals exactly like v1 did.
    """

    def __init__(self, loader: Optional[Loader] = None) -> None:
        self._loader: Loader = loader or importlib.import_module
        self.bindings: List[ImportBinding] = []
        self.modules: Dict[str, Any] = {}
        self._values: Dict[str, Any] = {}

    # -- loading ---------------------------------------------------------
    def load_module(self, module_path: str, *, line: int = 0) -> Any:
        if module_path in self.modules:
            return self.modules[module_path]
        try:
            module = self._loader(module_path)
        except PyImportError:
            raise
        except ModuleNotFoundError as exc:
            missing = getattr(exc, "name", None) or module_path
            hint = _suggest(missing.split(".")[0], _stdlib_names())
            raise PyImportError(
                f"no Python module `{missing}`{hint}",
                module=missing, line=line,
            ) from exc
        except Exception as exc:  # a broken module is still an import failure
            raise PyImportError(
                f"importing `{module_path}` failed: {type(exc).__name__}: {exc}",
                module=module_path, line=line,
            ) from exc
        self.modules[module_path] = module
        return module

    def resolve(self, module_path: str, name: str, *, line: int = 0) -> Tuple[Any, str]:
        """Return ``(value, kind)`` for ``name`` inside ``module_path``."""
        module = self.load_module(module_path, line=line)
        try:
            value = getattr(module, name)
        except AttributeError:
            submodule_path = f"{module_path}.{name}"
            try:
                value = self.load_module(submodule_path, line=line)
            except PyImportError as exc:
                available = [attr for attr in dir(module) if not attr.startswith("_")]
                hint = _suggest(name, available)
                raise PyImportError(
                    f"module `{module_path}` has no name `{name}`{hint}",
                    module=module_path, name=name, line=line,
                ) from exc
            return value, "submodule"
        if isinstance(value, ModuleType):
            return value, "submodule"
        return value, "name"

    # -- binding ---------------------------------------------------------
    def bind(self, request: PyImportRequest) -> Tuple[ImportBinding, ...]:
        """Resolve one parsed request and install its names."""
        created: List[ImportBinding] = []
        if request.kind == "module":
            self.load_module(request.module, line=request.line)
            if request.alias:
                bound_name, value, kind = request.alias, self.modules[request.module], "module"
            elif request.dotted:
                root = request.module.split(".")[0]
                bound_name, value, kind = root, self.load_module(root, line=request.line), "module"
            else:
                bound_name, value, kind = request.module, self.modules[request.module], "module"
            self._install(bound_name, value)
            created.append(ImportBinding(bound_name, request.module, request.module, kind, request.line))
            self.bindings.extend(created)
            return tuple(created)

        for name in request.names:
            value, kind = self.resolve(request.module, name, line=request.line)
            alias = request.aliases.get(name, name)
            self._install(alias, value)
            target = f"{request.module}.{name}"
            created.append(ImportBinding(alias, request.module, target, kind, request.line))
        for original, alias in request.aliases.items():
            if original in request.names:
                continue
            value, kind = self.resolve(request.module, original, line=request.line)
            self._install(alias, value)
            created.append(ImportBinding(alias, request.module,
                                         f"{request.module}.{original}", kind, request.line))
        self.bindings.extend(created)
        return tuple(created)

    def bind_all(self, requests: Sequence[PyImportRequest]) -> Tuple[ImportBinding, ...]:
        created: List[ImportBinding] = []
        for request in requests:
            created.extend(self.bind(request))
        return tuple(created)

    def _install(self, name: str, value: Any) -> None:
        self._values[name] = value

    # -- mapping protocol ------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __contains__(self, key: object) -> bool:
        return key in self._values

    def as_dict(self) -> Dict[str, Any]:
        return dict(self._values)

    def report(self) -> List[Dict[str, Any]]:
        return [binding.as_dict() for binding in self.bindings]

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"PyImportNamespace({sorted(self._values)!r})"


# ------------------------------------------------------------ Whisper integration
def execute_wh_with_imports(
    source: str,
    entry: str = "main",
    *,
    loader: Optional[Loader] = None,
) -> Any:
    """Run a `.wh` program after installing its ``py:`` imports.

    Both import syntaxes are accepted in the same file. The bindings are placed
    in the interpreter's globals, so a Whisper function can call
    ``join_paths(...)`` directly after ``from py:os.path import join as
    join_paths``.
    """
    from whisper_lang.frontend.parser import parse_program
    from whisper_lang.vm.interpreter import WhisperInterpreter

    # `split_import_lines` blanks the imports instead of deleting them, so the
    # body keeps its original line numbers for diagnostics.
    body, requests = split_import_lines(source)
    namespace = PyImportNamespace(loader=loader)
    namespace.bind_all(requests)

    module = parse_program(body)
    interpreter = WhisperInterpreter(module)
    interpreter.globals.update(namespace.as_dict())
    interpreter.py_imports = namespace  # type: ignore[attr-defined]
    return interpreter.call(entry, [])


# ------------------------------------------------------------------------ demo
_DEMO = '''\
from py:math import sqrt, floor as round_down
from py:os.path import join as join_paths, basename
pyimport json
pyimport xml.etree.ElementTree

fn main():
    return sqrt(81.0)
'''


def main() -> int:
    """Parse, resolve and *use* real imports, then prove the errors are helpful."""
    body, requests = split_import_lines(_DEMO)
    assert [r.module for r in requests] == ["math", "os.path", "json", "xml.etree.ElementTree"]
    assert "pyimport" not in body and "from py:" not in body

    namespace = PyImportNamespace()
    bindings = namespace.bind_all(requests)
    assert namespace["sqrt"](81.0) == 9.0
    assert namespace["round_down"](9.9) == 9
    assert namespace["basename"]("/tmp/report.txt") == "report.txt"
    assert Path(namespace["json"].__file__).name.startswith("__init__")
    assert "xml" in namespace  # codified like `import xml.etree.ElementTree`
    assert "xml.etree.ElementTree" in namespace.modules
    assert len(bindings) == 6, bindings

    result = execute_wh_with_imports(_DEMO)
    assert result == 9.0, result

    try:
        PyImportNamespace().bind(parse_import_line("from py:math import sqr"))
    except PyImportError as exc:
        message = str(exc)
        assert "has no name `sqr`" in message and "did you mean" in message, message
        assert "sqrt" in message, message
    else:  # pragma: no cover - the import must fail
        raise AssertionError("a missing name must raise")

    print(f"imports={len(bindings)} modules={sorted(namespace.modules)} entry={result}")
    print("WHISP-396 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
