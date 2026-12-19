"""WHISP-410: type-stub generator for `pyimport` modules (LSP autocomplete).

Introspects a live Python module and emits a ``.pyi`` stub — typed
function/class signatures, constants and docstring header — that the
Whisper LSP can index for completion and hover. Generation is purely
syntactic (the emitted text compiles as Python), private names are
skipped, annotations are normalised to safe names (``Any`` when they
cannot be resolved), and ``write_stub`` drops the ``.pyi`` next to a
project for the language server to pick up.
"""
from __future__ import annotations

import importlib
import inspect
import types
from pathlib import Path


class StubGenError(ValueError):
    pass


def _type_name(hint) -> str:
    if hint is inspect.Parameter.empty or hint is inspect.Signature.empty:
        return "Any"
    if isinstance(hint, str):
        return hint if hint.isidentifier() or "|" in hint or "[" in hint else "Any"
    if isinstance(hint, types.UnionType):
        parts = [_type_name(a) for a in hint.__args__]
        return " | ".join(parts)
    origin = getattr(hint, "__origin__", None)
    if origin is not None:
        base = getattr(origin, "__name__", "Any")
        args = getattr(hint, "__args__", ()) or ()
        rendered = ", ".join(_type_name(a) for a in args)
        return f"{base}[{rendered}]" if rendered else base
    name = getattr(hint, "__name__", None)
    if name is None:
        return "Any"
    if name == "NoneType":
        return "None"
    return name


def _hints_for(obj) -> dict:
    try:
        from typing import get_type_hints
        return get_type_hints(obj)
    except Exception:
        return getattr(obj, "__annotations__", {}) or {}


def _render_default(value) -> str:
    if value is inspect.Parameter.empty:
        return ""
    if value is None or isinstance(value, (bool, int, float, str)):
        return f" = {value!r}"
    return " = ..."


def _signature_text(fn, hints: dict | None = None, *, skip_self: bool = False) -> str:
    hints = hints if hints is not None else _hints_for(fn)
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return "(*args: Any, **kwargs: Any) -> Any"
    params = []
    sig_params = list(sig.parameters.values())
    if skip_self and sig_params and sig_params[0].name in ("self", "cls"):
        sig_params = sig_params[1:]
    kwonly_open = False
    for p in sig_params:
        if p.kind is inspect.Parameter.VAR_POSITIONAL:
            params.append(f"*{p.name}: {_type_name(hints.get(p.name, p.annotation))}")
            continue
        if p.kind is inspect.Parameter.VAR_KEYWORD:
            params.append(f"**{p.name}: {_type_name(hints.get(p.name, p.annotation))}")
            continue
        text = p.name
        ann = hints.get(p.name, p.annotation)
        if ann is not inspect.Parameter.empty:
            text += f": {_type_name(ann)}"
        text += _render_default(p.default)
        if p.kind is inspect.Parameter.KEYWORD_ONLY and not kwonly_open:
            params.append("*")
            kwonly_open = True
        params.append(text)
    ret = hints.get("return", sig.return_annotation)
    return f"({', '.join(params)}) -> {_type_name(ret)}"


def _is_public(name: str) -> bool:
    return not name.startswith("_")


def _function_stub(name: str, fn) -> list[str]:
    prefix = "async def" if inspect.iscoroutinefunction(fn) else "def"
    return [f"{prefix} {name}{_signature_text(fn)}: ..."]


def _class_stub(name: str, cls) -> list[str]:
    lines = [f"class {name}:"]
    body: list[str] = []
    try:
        init_sig = _signature_text(cls, _hints_for(cls.__init__)
                                   if hasattr(cls, "__init__") else {},
                                   skip_self=False)
    except Exception:
        init_sig = "(...) -> None"
    # inspect.signature(cls) already excludes self; render through it.
    try:
        sig = inspect.signature(cls)
        rendered = []
        hints = _hints_for(cls.__init__) if hasattr(cls, "__init__") else {}
        for p in sig.parameters.values():
            text = p.name
            ann = hints.get(p.name, p.annotation)
            if ann is not inspect.Parameter.empty:
                text += f": {_type_name(ann)}"
            text += _render_default(p.default)
            rendered.append(text)
        init_sig = f"({', '.join(rendered)}) -> None"
    except (TypeError, ValueError):
        init_sig = "(...) -> None"
    body.append(f"    def __init__{init_sig}: ...")
    for attr_name, member in sorted(vars(cls).items()):
        if not _is_public(attr_name):
            continue
        fn = member.__func__ if isinstance(member, (classmethod, staticmethod)) else member
        if inspect.isfunction(fn) or inspect.iscoroutinefunction(fn):
            deco = ""
            if isinstance(member, classmethod):
                deco = "    @classmethod\n"
            elif isinstance(member, staticmethod):
                deco = "    @staticmethod\n"
            prefix = "async def" if inspect.iscoroutinefunction(fn) else "def"
            body.append(f"{deco}    {prefix} {attr_name}"
                        f"{_signature_text(fn, skip_self=isinstance(member, (classmethod, staticmethod)) is False)}: ...")
        elif isinstance(member, property):
            body.append(f"    @property\n    def {attr_name}(self) -> Any: ...")
        elif isinstance(member, (int, float, str, bool, type(None))):
            body.append(f"    {attr_name}: {_type_name(type(member))} = ...")
    if not body:
        body.append("    ...")
    return lines + body


def generate_stub(module_name) -> str:
    """Generate ``.pyi`` text for a module name or module object."""
    if isinstance(module_name, types.ModuleType):
        module = module_name
        name = module.__name__
    elif isinstance(module_name, str) and module_name:
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            raise StubGenError(
                f"cannot generate stub for missing module {module_name!r}: {exc}. "
                f"Run: whisper pkg py-add "
                f"{module_name.split('.')[0]}") from exc
        name = module_name
    else:
        raise StubGenError(
            f"expected a module name or module object, got {module_name!r}")

    lines = [
        f"# Stub generated by Whisper LSP (WHISP-410) for module: {name}",
        "# Editing this file is safe; regenerate it from the live module.",
        "from typing import Any",
        "",
    ]
    constants, functions, classes = [], [], []
    for attr_name in dir(module):
        if not _is_public(attr_name) or attr_name == "__all__":
            continue
        member = getattr(module, attr_name)
        if inspect.ismodule(member):
            continue
        if inspect.isclass(member):
            if member.__module__ != module.__name__:
                continue
            classes.append((attr_name, member))
        elif inspect.isfunction(member) or inspect.iscoroutinefunction(member) \
                or inspect.isbuiltin(member):
            if getattr(member, "__module__", module.__name__) != module.__name__ \
                    and not inspect.isbuiltin(member):
                continue
            functions.append((attr_name, member))
        elif isinstance(member, (int, float, str, bool)) and \
                attr_name.isupper():
            constants.append((attr_name, member))

    for attr_name, value in sorted(constants):
        lines.append(f"{attr_name}: {_type_name(type(value))} = {value!r}")
    if constants and (functions or classes):
        lines.append("")
    for attr_name, fn in sorted(functions):
        lines.extend(_function_stub(attr_name, fn))
    if functions and classes:
        lines.append("")
    for attr_name, cls in sorted(classes):
        lines.extend(_class_stub(attr_name, cls))
        lines.append("")
    if not (constants or functions or classes):
        lines.append("...  # (no public members found)")
    return "\n".join(lines).rstrip() + "\n"


def write_stub(module_name, dest) -> Path:
    """Generate the stub for ``module_name`` and write it to ``dest``."""
    text = generate_stub(module_name)
    path = Path(dest)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def completion_items(module_name) -> list[dict]:
    """LSP completion items: [{label, kind, detail}] from live introspection."""
    if isinstance(module_name, types.ModuleType):
        module = module_name
    else:
        module = importlib.import_module(module_name)
    items = []
    for attr_name in dir(module):
        if not _is_public(attr_name):
            continue
        member = getattr(module, attr_name)
        if inspect.ismodule(member):
            continue
        if inspect.isclass(member):
            items.append({"label": attr_name, "kind": "class",
                          "detail": f"class {attr_name}{_signature_text(member)}"})
        elif callable(member):
            kind = "function"
            detail = f"{attr_name}{_signature_text(member)}"
            if inspect.iscoroutinefunction(member):
                detail = "async " + detail
            items.append({"label": attr_name, "kind": kind, "detail": detail})
        elif isinstance(member, (int, float, str, bool)) and attr_name.isupper():
            items.append({"label": attr_name, "kind": "constant",
                          "detail": f"{attr_name}: {_type_name(type(member))}"})
    items.sort(key=lambda item: item["label"].lower())
    return items


__all__ = ["StubGenError", "generate_stub", "write_stub", "completion_items"]
