"""WHISP-239: command-line runtime for native ``.exe`` builds - ``argv``, ``env``, ``input`` and ``exit``.

A program compiled with ``whisper build --native`` is a plain Rust executable.  This module gives it the CLI
surface a script needs, using only ``std::env`` / ``std::io`` / ``std::process`` (no crates, no Python):

==============================  =========  ==================================================================
Whisper call                    Rust type  Behaviour
==============================  =========  ==================================================================
``argv()``                      Vec<String>   command-line arguments, program name excluded
``argc()``                      i64           number of arguments
``arg(i)`` / ``has_arg(i)``     String/bool   i-th argument, ``""`` when absent or negative / is it present
``env("NAME")``                 String        value, ``""`` when unset (or the name is illegal)
``env("NAME", "default")``      String        value, or the default when unset
``has_env("NAME")``             bool          is it set
``input()`` / ``input("p")``    String        prompt (flushed) then one line, ``\\r\\n``/``\\n`` stripped; ``""`` at EOF
``read_line()``                 String        same as ``input("")``
``at_eof()``                    bool          true once a read has hit end-of-input (distinguishes "" from EOF)
``exit(code)``                  never         flushes stdout/stderr, then ends the process with ``code``
==============================  =========  ==================================================================

Robustness choices (each is exercised against a real compiled executable in the tests): arguments, environment
values and input lines that are not valid UTF-8 are decoded lossily instead of panicking; ``env`` never panics on
an empty name or one containing ``=`` or NUL (Rust's ``std::env`` would); ``exit`` flushes buffered output first;
a missing line ending on the last input line is fine; an out-of-range exit code is left to the OS to truncate
(Unix keeps the low 8 bits, Windows the full 32).

``translate_cli_calls`` rewrites those calls in a Whisper expression (string literals untouched, method calls and
``Type::name`` paths untouched, and any name the program defines itself is left alone).  ``inject_runtime`` adds the
Rust runtime to generated source only when it is used, so programs that do not use it are byte-for-byte unchanged.
"""
from __future__ import annotations

import contextvars
import re
import sys
from pathlib import Path
from typing import Iterable, Optional

PASS_TOKEN = "WHISP-239 PASS"

# Whisper-facing name -> (rust function, allowed argument counts)
CLI_CALLS = {
    "argv": ("wh_argv", (0,)),
    "argc": ("wh_argc", (0,)),
    "arg": ("wh_arg", (1,)),
    "has_arg": ("wh_has_arg", (1,)),
    "env": (None, (1, 2)),                 # env(name) -> wh_env, env(name, default) -> wh_env_or
    "has_env": ("wh_has_env", (1,)),
    "input": ("wh_input", (0, 1)),
    "read_line": ("wh_read_line", (0,)),
    "at_eof": ("wh_stdin_eof", (0,)),
    "exit": ("wh_exit", (1,)),
}

RUNTIME_RUST = r'''// ---- Whisper CLI runtime (WHISP-239): argv / env / input / exit -- std only ----
#[allow(dead_code)]
static WH_STDIN_EOF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[allow(dead_code)]
pub fn wh_argv() -> Vec<String> {
    std::env::args_os().skip(1).map(|a| a.to_string_lossy().into_owned()).collect()
}

#[allow(dead_code)]
pub fn wh_argc() -> i64 {
    std::env::args_os().count().saturating_sub(1) as i64
}

#[allow(dead_code)]
pub fn wh_has_arg(i: i64) -> bool {
    i >= 0 && i < wh_argc()
}

#[allow(dead_code)]
pub fn wh_arg(i: i64) -> String {
    if i < 0 {
        return String::new();
    }
    wh_argv().into_iter().nth(i as usize).unwrap_or_default()
}

#[allow(dead_code)]
fn wh_env_name_ok(name: &str) -> bool {
    !name.is_empty() && !name.contains('=') && !name.contains('\0')
}

#[allow(dead_code)]
pub fn wh_has_env<S: AsRef<str>>(name: S) -> bool {
    let n = name.as_ref();
    wh_env_name_ok(n) && std::env::var_os(n).is_some()
}

#[allow(dead_code)]
pub fn wh_env<S: AsRef<str>>(name: S) -> String {
    let n = name.as_ref();
    if !wh_env_name_ok(n) {
        return String::new();
    }
    match std::env::var_os(n) {
        Some(v) => v.to_string_lossy().into_owned(),
        None => String::new(),
    }
}

#[allow(dead_code)]
pub fn wh_env_or<S: AsRef<str>, D: AsRef<str>>(name: S, default: D) -> String {
    let n = name.as_ref();
    if !wh_env_name_ok(n) {
        return default.as_ref().to_string();
    }
    match std::env::var_os(n) {
        Some(v) => v.to_string_lossy().into_owned(),
        None => default.as_ref().to_string(),
    }
}

#[allow(dead_code)]
pub fn wh_input<S: AsRef<str>>(prompt: S) -> String {
    use std::io::{BufRead, Write};
    let p = prompt.as_ref();
    if !p.is_empty() {
        print!("{}", p);
        let _ = std::io::stdout().flush();
    }
    let mut buf: Vec<u8> = Vec::new();
    match std::io::stdin().lock().read_until(b'\n', &mut buf) {
        Ok(0) | Err(_) => {
            WH_STDIN_EOF.store(true, std::sync::atomic::Ordering::SeqCst);
            String::new()
        }
        Ok(_) => {
            if buf.last() == Some(&b'\n') {
                buf.pop();
            }
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
            String::from_utf8_lossy(&buf).into_owned()
        }
    }
}

#[allow(dead_code)]
pub fn wh_read_line() -> String {
    wh_input("")
}

#[allow(dead_code)]
pub fn wh_stdin_eof() -> bool {
    WH_STDIN_EOF.load(std::sync::atomic::Ordering::SeqCst)
}

#[allow(dead_code)]
pub fn wh_exit(code: i64) -> ! {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    std::process::exit(code as i32)
}
// ---- end Whisper CLI runtime ----
'''

_USED = re.compile(r"\bwh_(?:argv|argc|arg|has_arg|env|has_env|env_or|input|read_line|stdin_eof|exit)\b")
_IDENT_START = re.compile(r"[A-Za-z_]")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_FN_DECL = re.compile(r"^\s*(?:pub\s+)?(?:fun|fn)\s+([A-Za-z_][A-Za-z0-9_]*)", re.MULTILINE)

_user_functions: contextvars.ContextVar = contextvars.ContextVar("whisper_user_functions", default=frozenset())


class CliCallError(ValueError):
    """A CLI call used with the wrong number of arguments (reported at compile time, not as a Rust error)."""


def set_user_functions(names: Iterable[str]) -> None:
    """Names the program defines itself (``fun exit(...)``); calls to them are never rewritten."""
    _user_functions.set(frozenset(names))


def scan_user_functions(sources: Iterable[str]) -> frozenset:
    return frozenset(m.group(1) for text in sources for m in _FN_DECL.finditer(text))


def _skip_string(s: str, i: int) -> int:
    """``s[i]`` is an opening quote; return the index just past the closing quote (or ``len(s)`` if unterminated)."""
    quote = s[i]
    i += 1
    while i < len(s):
        if s[i] == "\\":
            i += 2
            continue
        if s[i] == quote:
            return i + 1
        i += 1
    return len(s)


def _split_args(inner: str) -> list:
    args, depth, start, i = [], 0, 0, 0
    while i < len(inner):
        ch = inner[i]
        if ch in "\"'":
            i = _skip_string(inner, i)
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            args.append(inner[start:i].strip())
            start = i + 1
        i += 1
    tail = inner[start:].strip()
    if tail or args:
        args.append(tail)
    return args


def _match_paren(s: str, open_idx: int) -> int:
    depth, i = 0, open_idx
    while i < len(s):
        ch = s[i]
        if ch in "\"'":
            i = _skip_string(s, i)
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def translate_cli_calls(expr: str, shadowed: Optional[Iterable[str]] = None) -> str:
    """Rewrite CLI calls in a Whisper expression/statement to the Rust runtime calls (idempotent)."""
    skip = frozenset(shadowed) if shadowed is not None else _user_functions.get()
    out: list = []
    i, n = 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch in "\"'":
            j = _skip_string(expr, i)
            out.append(expr[i:j])
            i = j
            continue
        if _IDENT_START.match(ch) and (i == 0 or not (expr[i - 1].isalnum() or expr[i - 1] in "_.:")):
            m = _IDENT.match(expr, i)
            name, j = m.group(0), m.end()
            k = j
            while k < n and expr[k] == " ":
                k += 1
            if name in CLI_CALLS and name not in skip and k < n and expr[k] == "(":
                close = _match_paren(expr, k)
                if close != -1:
                    args = [translate_cli_calls(a, skip) for a in _split_args(expr[k + 1:close])]
                    rust, allowed = CLI_CALLS[name]
                    if len(args) not in allowed:
                        want = " or ".join(str(a) for a in allowed)
                        raise CliCallError(f"{name}() takes {want} argument(s), got {len(args)}")
                    if name == "env":
                        rust = "wh_env" if len(args) == 1 else "wh_env_or"
                    if name == "input" and not args:
                        args = ['""']
                    out.append(f"{rust}({', '.join(args)})")
                    i = close + 1
                    continue
            out.append(name)
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def uses_cli_runtime(rust_source: str) -> bool:
    return _USED.search(re.sub(r"//[^\n]*", "", rust_source)) is not None


def inject_runtime(rust_source: str) -> str:
    """Add the runtime after the crate's inner attributes when (and only when) the program calls it."""
    if "---- Whisper CLI runtime (WHISP-239)" in rust_source or not uses_cli_runtime(rust_source):
        return rust_source
    lines = rust_source.split("\n")
    at = 0
    for idx, line in enumerate(lines):
        if line.lstrip().startswith("#!["):
            at = idx + 1
    head, tail = "\n".join(lines[:at]), "\n".join(lines[at:])
    return (head + "\n" if head else "") + "\n" + RUNTIME_RUST + "\n" + tail


# ------------------------------------------------------------------------------ self-demo
def main(argv: Optional[list] = None) -> int:
    import os
    import subprocess
    import tempfile
    from whisper_lang.codegen.native_compiler import build_native_exe

    assert translate_cli_calls('print(env("A", "b"))') == 'print(wh_env_or("A", "b"))'
    with tempfile.TemporaryDirectory(prefix="whisp239_") as tmp:
        src = Path(tmp) / "demo.wh"
        src.write_text('''fun main():
    let args = argv()
    for a in argv():
        print(a)
    let mode = env("WH_DEMO_MODE", "default")
    print(mode)
    let name = input("name? ")
    print(name)
    exit(3)
''', encoding="utf-8")
        exe = build_native_exe(src, Path(tmp) / "demo.exe")
        env = dict(os.environ, WH_DEMO_MODE="fast")
        res = subprocess.run([str(exe), "alpha", "beta gamma"], input="Ana\r\n", capture_output=True, text=True, env=env)
        lines = res.stdout.replace("\r", "").split("\n")
        print(" | ".join(lines), f"exit={res.returncode}")
        # the prompt has no newline, so it shares a line with the first thing printed after the input was read
        assert lines[:3] == ["alpha", "beta gamma", "fast"] and lines[3] == "name? Ana", lines
        assert res.returncode == 3
    print(f"{PASS_TOKEN}: native exe exposes argv/env/input/exit with real arguments, stdin, environment and exit codes")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.exit(main())
