"""Unified Full-Language Whisper (.wh) Runtime.

Executes real Whisper programs supporting:
- Python-clean indentation syntax (`fun`/`fn`, `type`, `if`/`elif`/`else`, `for`, `while`, `match`)
- Optional brace syntax (`fn name() { ... }`, `struct Name { ... }`)
- `let`, `var`, `mut`, `const` bindings with optional type annotations
- `type` / `struct` definitions (supporting both positional `Item(...)` and named `Item { k: v }`)
- `Result` (`Ok`, `Err`) and `Option` (`Some`, `None`)
- `pyimport <module> [as <alias>]` for instant access to any Python package
- Built-in Whisper stdlib (`json`, `math`, `fs`, `http`, `strings`, `time`, `crypto`, `os`, `tensor`, `channels`, `atlas`)
- Local multi-module `.wh` imports
- Pipe operator (`|>`), null coalescing (`??`), ranges (`a..b`), string interpolation (`"Hello, {name}!"`)
- `async fn` / `await`
"""
from __future__ import annotations

import asyncio
import importlib
import io
import json as _py_json
import math as _py_math
import os as _py_os
import re
import sys
import time as _py_time
import types
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class WhisperRuntimeError(Exception):
    """Raised when a Whisper program encounters a compile or runtime error."""


@dataclass
class Ok:
    value: Any

    def is_ok(self) -> bool:
        return True

    def is_err(self) -> bool:
        return False

    def unwrap(self) -> Any:
        return self.value

    def unwrap_or(self, default: Any) -> Any:
        return self.value

    def __repr__(self) -> str:
        return f"Ok({self.value!r})"


@dataclass
class Err:
    error: Any

    def is_ok(self) -> bool:
        return False

    def is_err(self) -> bool:
        return True

    def unwrap(self) -> Any:
        raise WhisperRuntimeError(f"called unwrap() on Err({self.error!r})")

    def unwrap_or(self, default: Any) -> Any:
        return default

    @property
    def message(self) -> str:
        return str(self.error)

    def __repr__(self) -> str:
        return f"Err({self.error!r})"


@dataclass
class Some:
    value: Any

    def is_some(self) -> bool:
        return True

    def is_none(self) -> bool:
        return False

    def unwrap(self) -> Any:
        return self.value

    def unwrap_or(self, default: Any) -> Any:
        return self.value


class WhisperList(list):
    """List supporting both Python `.append()` and Whisper/Rust `.push()`."""

    def push(self, item: Any) -> None:
        self.append(item)


def _make_struct_class(name: str, fields: list[str]) -> type:
    class _WhisperStruct:
        _fields = tuple(fields)

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            for k, v in zip(self._fields, args):
                setattr(self, k, v)
            for k, v in kwargs.items():
                setattr(self, k, v)
            for k in self._fields:
                if not hasattr(self, k):
                    setattr(self, k, None)

        def to_dict(self) -> dict[str, Any]:
            return {k: getattr(self, k) for k in self._fields}

        def to_json(self) -> str:
            return _py_json.dumps(self.to_dict())

        def __repr__(self) -> str:
            inner = ", ".join(f"{k}={getattr(self, k)!r}" for k in self._fields)
            return f"{name}({inner})"

        def __eq__(self, other: object) -> bool:
            if not isinstance(other, _WhisperStruct):
                return False
            return self.to_dict() == other.to_dict()

    _WhisperStruct.__name__ = name
    return _WhisperStruct


def _whisper_json_dumps(obj: Any, **kwargs: Any) -> str:
    def _default(x: Any) -> Any:
        if hasattr(x, "to_dict"):
            return x.to_dict()
        if isinstance(x, Ok):
            return {"ok": x.value}
        if isinstance(x, Err):
            return {"err": x.error}
        raise TypeError(f"Object of type {type(x).__name__} is not JSON serializable")
    return _py_json.dumps(obj, default=_default, **kwargs)


def _build_stdlib_module(name: str) -> Any:
    short = name[4:] if name.startswith("std.") else name
    if short == "json":
        mod = types.SimpleNamespace(loads=_py_json.loads, dumps=_whisper_json_dumps)
        return mod
    if short == "math":
        return _py_math
    if short == "time":
        return _py_time
    if short == "os":
        return _py_os
    mod_map = {
        "fs": "whisper_lang.stdlib.fs",
        "http": "whisper_lang.stdlib.http_lib",
        "strings": "whisper_lang.stdlib.strings",
        "crypto": "whisper_lang.stdlib.crypto_lib",
        "tensor": "whisper_lang.stdlib.tensor",
        "channels": "whisper_lang.runtime.channels",
        "async": "whisper_lang.runtime.async_rt",
        "atlas": "whisper_lang.stdlib.atlas_client",
        "collections": "whisper_lang.stdlib.collections",
        "assert": "whisper_lang.stdlib.assert_lib",
        "df": "whisper_lang.stdlib.df_lib",
        "web": "whisper_lang.web",
        "dom": "whisper_lang.stdlib.dom_lib",
        "ui": "whisper_lang.ui",
        "timer": "whisper_lang.stdlib.timer_lib",
        "proc": "whisper_lang.stdlib.proc_lib",
    }
    if short in mod_map:
        try:
            return importlib.import_module(mod_map[short])
        except Exception:
            pass
    # The registry is the source of truth for modules added after this legacy
    # compatibility map was introduced. Keep Python imports as a fallback for
    # existing `pyimport`-style names that are not Whisper stdlib modules.
    try:
        from whisper_lang.stdlib.registry_v2 import StdlibRegistryV2

        reg = StdlibRegistryV2()
        for cand in (short, f"{short}_lib", f"{short}_v2"):
            try:
                return reg.resolve(cand)
            except ImportError:
                pass
    except ImportError:
        pass
    return importlib.import_module(short)


def _strip_line_comment(line: str) -> str:
    in_s: str | None = None
    i = 0
    while i < len(line):
        ch = line[i]
        if in_s:
            if ch == "\\" and i + 1 < len(line):
                i += 2
                continue
            if ch == in_s:
                in_s = None
        else:
            if ch in ('"', "'"):
                in_s = ch
            elif ch == "#":
                return line[:i]
            elif ch == "/" and i + 1 < len(line) and line[i + 1] == "/":
                return line[:i]
        i += 1
    return line


def _normalize_braces_to_indent(source: str) -> str:
    """Convert optional `{ ... }` block syntax into Python-style indentation while preserving dicts."""
    out: list[str] = []
    indent_level = 0
    lines = source.splitlines()
    for raw in lines:
        cleaned = _strip_line_comment(raw)
        stripped = cleaned.strip()
        if not stripped:
            out.append("")
            continue

        # Handle standalone closing brace
        if stripped == "}":
            indent_level = max(0, indent_level - 1)
            continue
        if stripped.startswith("}"):
            indent_level = max(0, indent_level - 1)
            stripped = stripped[1:].strip()
            if not stripped:
                continue

        # Detect block-opening `{` at end of control/struct/fn header
        is_block_open = False
        if stripped.endswith("{"):
            head = stripped[:-1].strip()
            first = head.split(None, 1)[0] if head else ""
            if first in (
                "fn", "fun", "pub", "async", "struct", "type", "enum",
                "if", "elif", "else", "for", "while", "match", "impl", "trait",
            ) or head.endswith("=>"):
                is_block_open = True
                stripped = head + ":"

        # Preserve existing indentation when file is indent-based (indent_level == 0)
        if indent_level > 0:
            out.append(("    " * indent_level) + stripped)
        elif is_block_open:
            leading = cleaned[: len(cleaned) - len(cleaned.lstrip(" "))]
            out.append(leading + stripped)
        else:
            out.append(cleaned.rstrip())

        if is_block_open:
            indent_level += 1
    return "\n".join(out) + "\n"


_PYIMPORT_RE = re.compile(r"^pyimport\s+([A-Za-z_][\w.]*)(?:\s+as\s+([A-Za-z_]\w*))?$")
_IMPORT_RE = re.compile(r"^import\s+([A-Za-z_][\w.]*)(?:\s+as\s+([A-Za-z_]\w*))?$")
_FROM_IMPORT_RE = re.compile(r"^from\s+([A-Za-z_][\w.]*)\s+import\s+(.+)$")
_STRUCT_HDR_RE = re.compile(r"^(?:pub\s+)?(?:type|struct)\s+([A-Za-z_]\w*)\s*:\s*$")
_FN_HDR_RE = re.compile(
    r"^(?:pub\s+)?(async\s+)?(?:fun|fn)\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*(?:->\s*[^:]+)?\s*:\s*$"
)
_VAR_DECL_RE = re.compile(
    r"^(?:let|var|mut|const)\s+([A-Za-z_]\w*)\s*(?::\s*[^=]+?)?\s*=(?!=)\s*(.+)$"
)
_FOR_RANGE_RE = re.compile(r"^for\s+([A-Za-z_]\w*)\s+in\s+(.+?)\.\.(.+?)\s*:\s*$")


def _translate_expr(expr: str, struct_names: set[str]) -> str:
    e = expr.strip()
    # Replace true/false/none outside strings
    e = re.sub(r"\btrue\b", "True", e)
    e = re.sub(r"\bfalse\b", "False", e)
    e = re.sub(r"\bnone\b", "None", e)
    # Replace Rust-style `&var` borrow syntax in calls
    e = re.sub(r"(?<=[(,\[=\s])&([A-Za-z_]\w*)", r"\1", e)
    # Null coalescing: a ?? b -> ((a) if (a) is not None else (b))
    if "??" in e:
        left, right = e.split("??", 1)
        e = f"(({left.strip()}) if ({left.strip()}) is not None else ({right.strip()}))"
    # Pipe operator: a |> f -> f(a)
    if "|>" in e:
        parts = [p.strip() for p in e.split("|>")]
        acc = parts[0]
        for fn in parts[1:]:
            acc = f"{fn}({acc})"
        e = acc
    # Struct literal: Item { sku: "WH-001", qty: 3 } -> Item(sku="WH-001", qty=3)
    for sname in struct_names:
        pat = re.compile(rf"\b{re.escape(sname)}\s*\{{([^{{}}]*)\}}")
        def _repl(m: re.Match, _s=sname) -> str:
            body = m.group(1).strip().rstrip(",")
            # Convert `key: val` -> `key=val`
            converted = re.sub(r"([A-Za-z_]\w*)\s*:", r"\1=", body)
            return f"{_s}({converted})"
        e = pat.sub(_repl, e)
    # Empty list literal `[]` -> `WhisperList()` so `.push()` works
    if e == "[]":
        e = "WhisperList()"
    return e


def _clean_params(raw_params: str) -> str:
    params: list[str] = []
    for p in raw_params.split(","):
        p = p.strip()
        if not p:
            continue
        if "=" in p:
            left, default = p.split("=", 1)
            pname = left.split(":", 1)[0].strip()
            params.append(f"{pname}={default.strip()}")
        else:
            pname = p.split(":", 1)[0].strip()
            params.append(pname)
    return ", ".join(params)


def _transpile_whisper_to_python(source: str, base_dir: Path | None) -> str:
    norm = _normalize_braces_to_indent(source)
    lines = norm.splitlines()

    # First pass: collect struct names
    struct_names: set[str] = set()
    for ln in lines:
        ms = _STRUCT_HDR_RE.match(ln.strip())
        if ms:
            struct_names.add(ms.group(1))

    py_out: list[str] = []
    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        if not stripped:
            py_out.append("")
            i += 1
            continue
        indent = raw[: len(raw) - len(raw.lstrip(" "))]

        # Struct / type definition
        ms = _STRUCT_HDR_RE.match(stripped)
        if ms:
            sname = ms.group(1)
            fields: list[str] = []
            i += 1
            while i < len(lines):
                fl = lines[i].strip()
                if not fl:
                    i += 1
                    continue
                f_indent = len(lines[i]) - len(lines[i].lstrip(" "))
                if f_indent <= len(indent):
                    break
                fname = fl.rstrip(",").split(":", 1)[0].strip()
                if fname and re.match(r"^[A-Za-z_]\w*$", fname):
                    fields.append(fname)
                i += 1
            py_out.append(f"{indent}{sname} = _make_struct_class({sname!r}, {fields!r})")
            continue

        # pyimport
        mpi = _PYIMPORT_RE.match(stripped)
        if mpi:
            mod, alias = mpi.group(1), mpi.group(2)
            target = alias or mod.split(".")[0]
            py_out.append(f"{indent}{target} = _wh_pyimport({mod!r})")
            i += 1
            continue

        # import
        mi = _IMPORT_RE.match(stripped)
        if mi:
            mod, alias = mi.group(1), mi.group(2)
            target = alias or mod.split(".")[-1]
            py_out.append(f"{indent}{target} = _wh_import({mod!r})")
            i += 1
            continue

        # from X import a, b
        mfi = _FROM_IMPORT_RE.match(stripped)
        if mfi:
            mod, names = mfi.group(1), [n.strip() for n in mfi.group(2).split(",") if n.strip()]
            py_out.append(f"{indent}_wh_from_import({mod!r}, {names!r}, globals())")
            i += 1
            continue

        # Function header
        mf = _FN_HDR_RE.match(stripped)
        if mf:
            is_async = "async " if mf.group(1) else ""
            fname = mf.group(2)
            params = _clean_params(mf.group(3))
            py_out.append(f"{indent}{is_async}def {fname}({params}):")
            i += 1
            continue

        # for x in a..b:
        mfr = _FOR_RANGE_RE.match(stripped)
        if mfr:
            v, a, b = mfr.group(1), _translate_expr(mfr.group(2), struct_names), _translate_expr(mfr.group(3), struct_names)
            py_out.append(f"{indent}for {v} in range({a}, {b}):")
            i += 1
            continue

        # let / var / mut / const declaration
        mv = _VAR_DECL_RE.match(stripped)
        if mv:
            name, val = mv.group(1), _translate_expr(mv.group(2), struct_names)
            py_out.append(f"{indent}{name} = {val}")
            i += 1
            continue

        # print("Hello, {name}!") string interpolation
        if stripped.startswith("print(") and stripped.endswith(")"):
            inner = stripped[6:-1].strip()
            if (
                len(inner) >= 2
                and inner[0] == '"'
                and inner[-1] == '"'
                and "{" in inner
                and "}" in inner
                and not inner.startswith('f"')
            ):
                py_out.append(f"{indent}print(f{inner})")
            else:
                py_out.append(f"{indent}print({_translate_expr(inner, struct_names)})")
            i += 1
            continue

        # Match/if/elif/else/while/return/assert/expressions
        py_out.append(f"{indent}{_translate_expr(stripped, struct_names)}")
        i += 1

    return "\n".join(py_out) + "\n"


def run_whisper_program(
    source: str,
    *,
    source_path: Path | None = None,
    extra_env: dict[str, Any] | None = None,
    call_main: bool = True,
    capture_stdout: bool = False,
) -> tuple[Any, list[str], dict[str, Any]]:
    """Execute a full-language Whisper `.wh` program.

    Returns `(return_value, printed_lines, globals_dict)`.
    """
    base_dir = source_path.resolve().parent if source_path else Path.cwd()
    loaded_local_mods: dict[str, Any] = {}

    def _wh_pyimport(mod_name: str) -> Any:
        return importlib.import_module(mod_name)

    def _wh_import(mod_name: str) -> Any:
        if mod_name in loaded_local_mods:
            return loaded_local_mods[mod_name]
        # Check local `.wh` sibling module first
        for cand in (base_dir / f"{mod_name}.wh", base_dir / "src" / f"{mod_name}.wh"):
            if cand.is_file():
                _, _, m_env = run_whisper_program(
                    cand.read_text(encoding="utf-8"),
                    source_path=cand,
                    call_main=False,
                    capture_stdout=False,
                )
                ns = types.SimpleNamespace(**{k: v for k, v in m_env.items() if not k.startswith("_")})
                loaded_local_mods[mod_name] = ns
                # Also inject structs/functions into caller if needed
                return ns
        return _build_stdlib_module(mod_name)

    def _wh_from_import(mod_name: str, names: list[str], target_globals: dict[str, Any]) -> None:
        mod = _wh_import(mod_name)
        for n in names:
            if n == "*":
                for k, v in vars(mod).items():
                    if not k.startswith("_"):
                        target_globals[k] = v
            else:
                target_globals[n] = getattr(mod, n)

    def _wh_py_try(fn: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return Ok(fn(*args, **kwargs))
        except Exception as exc:
            return Err(f"{type(exc).__name__}: {exc}")

    def _wh_ask(prompt: str, model: str = "qwen3.5-9b-ud-q4-k-xl", endpoint: str = "http://127.0.0.1:11435/v1/chat/completions") -> Any:
        import urllib.request
        payload = _py_json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": str(prompt)}],
            "max_tokens": 512,
            "temperature": 0.2,
        }).encode("utf-8")
        req = urllib.request.Request(endpoint, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = _py_json.loads(r.read().decode("utf-8"))
                msg = data.get("choices", [{}])[0].get("message", {})
                return Ok(msg.get("content") or msg.get("reasoning_content") or "")
        except Exception as exc:
            return Err(str(exc))

    env: dict[str, Any] = {
        "__name__": "__whisper_main__",
        "Ok": Ok,
        "Err": Err,
        "Some": Some,
        "WhisperList": WhisperList,
        "_make_struct_class": _make_struct_class,
        "_wh_pyimport": _wh_pyimport,
        "_wh_import": _wh_import,
        "_wh_from_import": _wh_from_import,
        "py_try": _wh_py_try,
        "ask": _wh_ask,
        "json": _build_stdlib_module("json"),
        "json_dumps": _whisper_json_dumps,
        "json_loads": _py_json.loads,
        "input": lambda prompt="": input(prompt).lstrip("\ufeff"),
    }
    if extra_env:
        env.update(extra_env)

    py_code = _transpile_whisper_to_python(source, base_dir)
    buf = io.StringIO()

    def _exec_body() -> Any:
        exec(compile(py_code, str(source_path or "<whisper>"), "exec"), env, env)
        if call_main and "main" in env and callable(env["main"]):
            fn = env["main"]
            res = fn()
            if asyncio.iscoroutine(res):
                res = asyncio.run(res)
            return res
        return None

    try:
        if capture_stdout:
            with redirect_stdout(buf):
                ret = _exec_body()
        else:
            ret = _exec_body()
    except SystemExit:
        raise
    except Exception as exc:
        raise WhisperRuntimeError(f"{type(exc).__name__}: {exc}") from exc

    printed = buf.getvalue().splitlines() if capture_stdout else []
    return ret, printed, env
