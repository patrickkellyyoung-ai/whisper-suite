"""WHISP-101: unified standalone Whisper CLI (`whisper run/build/check/repl/...`).

100% IDE-independent: every subcommand works from a plain terminal with
only the Whisper toolchain present. Execution subset (honest scope):

* ``run`` interprets the flat statement subset — ``let``/``mut``
  assignments, ``print(expr)``, ``assert expr``, ``return``, bare
  expressions — over the frontend expression parser. Block constructs
  (``fn``/``if``/``while``/``for``/``match``/``struct``/``enum``/
  ``pyimport``/``import``) are reported as unsupported until their
  tickets land, never silently mis-executed.
* ``build`` transpiles that same subset to a standalone Python script
  (``let`` -> assignment, ``true/false/none`` -> ``True/False/None``)
  that runs with any Python 3 interpreter and nothing else.
* ``check`` lexes (indentation-aware lexer) and parses every statement.
* ``repl`` evaluates lines against a persistent environment.
* ``test`` executes ``.wh`` files (assert statements gate the exit code).
* ``fmt`` reindents by block structure (idempotent), ``lint`` flags tabs,
  overlong lines and TODO markers, ``pkg`` manages ``whisper.toml``,
  ``new`` scaffolds a project, and ``lsp`` speaks Content-Length framed
  JSON-RPC over stdio (initialize / diagnostics on open+change / shutdown).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from whisper_lang import __version__
from whisper_lang.frontend.expr_parser import (
    BinaryExpr,
    IdentExpr,
    LiteralExpr,
    UnaryExpr,
    parse_expr,
)
from whisper_lang.frontend.lexer import LexerError, tokenize
from whisper_lang.runtime.env import (
    RuntimeEnvironment, RuntimeEnvironmentError, RuntimeExit, exit_program, validate_exit_code,
)

BLOCK_STARTERS = ("fn ", "if ", "elif ", "else", "while ", "for ", "match ",
                  "struct ", "enum ", "import ", "from ", "pyimport ")
UNSUPPORTED_MSG = "unsupported in the subset interpreter (block construct)"


class WhisperCLIError(Exception):
    pass


def _parse_expr(src: str):
    """parse_expr plus string-literal support (frontend tokenizer is numeric/ident only)."""
    import ast as _ast
    text = src.strip()
    if len(text) >= 2 and text[0] in "\"'" and text[-1] == text[0]:
        try:
            return LiteralExpr(_ast.literal_eval(text))
        except (ValueError, SyntaxError):
            pass
    # String literals anywhere inside the expression: swap for placeholder
    # identifiers, parse, then swap the values back into LiteralExpr nodes.
    strings: list[str] = []

    def _sub(m):
        raw = m.group(0)
        try:
            strings.append(_ast.literal_eval(raw))
        except (ValueError, SyntaxError):
            strings.append(raw[1:-1])
        return f"__whisp_str_{len(strings) - 1}__"

    substituted = re.sub(r"\"[^\"]*\"|'[^']*'", _sub, src)
    try:
        tree = parse_expr(substituted)
    except SyntaxError as exc:
        raise WhisperCLIError(f"syntax error: {exc}") from exc

    def _restore(node):
        if isinstance(node, IdentExpr) and node.name.startswith("__whisp_str_"):
            idx = int(node.name[len("__whisp_str_"):-2])
            return LiteralExpr(strings[idx])
        if isinstance(node, UnaryExpr):
            return UnaryExpr(node.op, _restore(node.operand))
        if isinstance(node, BinaryExpr):
            return BinaryExpr(node.op, _restore(node.left), _restore(node.right))
        return node

    return _restore(tree)


# --- subset interpreter ---------------------------------------------------------

def _eval(node, env: dict, lineno: int):
    if isinstance(node, LiteralExpr):
        return node.value
    if isinstance(node, IdentExpr):
        if node.name in env:
            return env[node.name]
        if node.name in ("true", "True"):
            return True
        if node.name in ("false", "False"):
            return False
        if node.name in ("none", "None"):
            return None
        raise WhisperCLIError(f"line {lineno}: undefined name {node.name!r}")
    if isinstance(node, UnaryExpr):
        val = _eval(node.operand, env, lineno)
        if node.op == "-":
            return -val
        if node.op == "+":
            return +val
        if node.op == "not":
            return not val
        raise WhisperCLIError(f"line {lineno}: unsupported unary operator {node.op!r}")
    if isinstance(node, BinaryExpr):
        if node.op == "and":
            left = _eval(node.left, env, lineno)
            return _eval(node.right, env, lineno) if left else left
        if node.op == "or":
            left = _eval(node.left, env, lineno)
            return left if left else _eval(node.right, env, lineno)
        if node.op == "??":
            left = _eval(node.left, env, lineno)
            return _eval(node.right, env, lineno) if left is None else left
        if node.op == "|>":
            raise WhisperCLIError(f"line {lineno}: pipe operator |> not yet supported by the subset interpreter")
        left = _eval(node.left, env, lineno)
        right = _eval(node.right, env, lineno)
        try:
            if node.op == "+":
                return left + right
            if node.op == "-":
                return left - right
            if node.op == "*":
                return left * right
            if node.op == "/":
                return left / right
            if node.op == "%":
                return left % right
            if node.op == "**":
                return left ** right
            if node.op == "==":
                return left == right
            if node.op == "!=":
                return left != right
            if node.op == "<":
                return left < right
            if node.op == "<=":
                return left <= right
            if node.op == ">":
                return left > right
            if node.op == ">=":
                return left >= right
        except Exception as exc:
            raise WhisperCLIError(f"line {lineno}: {exc}") from exc
        raise WhisperCLIError(f"line {lineno}: unsupported operator {node.op!r}")
    raise WhisperCLIError(f"line {lineno}: unsupported expression {type(node).__name__}")


_ASSIGN_RE = re.compile(r"^(?:let|mut|var)\s+([A-Za-z_]\w*)\s*(?::\s*[^=]+)?=(?!=)\s*(.+)$")
_PLAIN_ASSIGN_RE = re.compile(r"^([A-Za-z_]\w*)\s*(\+=|-=|\*=|/=)?=(?!=)\s*(.+)$")
_PRINT_RE = re.compile(r"^print\((.*)\)\s*$", re.S)
_ASSERT_RE = re.compile(r"^assert\s+(.+)$")
_EXIT_RE = re.compile(r"^exit\((.*)\)\s*$", re.S)


def _exec_line(line: str, env: dict, out: list[str], lineno: int, *, checking: bool = False) -> bool:
    """Execute one statement line; returns False when `return` stops execution."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or stripped.startswith("//"):
        return True
    if line[:1] in (" ", "\t"):
        raise WhisperCLIError(
            f"line {lineno}: indented block statements are {UNSUPPORTED_MSG}")
    first = stripped.split(None, 1)[0].rstrip(":")
    if first in ("fn", "if", "elif", "else", "while", "for", "match", "struct",
                 "enum", "import", "from", "pyimport", "class", "trait", "impl"):
        raise WhisperCLIError(f"line {lineno}: {UNSUPPORTED_MSG}: {first!r}")
    m = _EXIT_RE.match(stripped)
    if m:
        try:
            code = validate_exit_code(_eval(_parse_expr(m.group(1)), env, lineno)) if m.group(1).strip() else 0
        except RuntimeEnvironmentError as exc:
            raise WhisperCLIError(f"line {lineno}: {exc}") from exc
        if not checking:
            exit_program(code)
        return True
    if stripped == "return" or stripped.startswith("return "):
        if len(stripped) > 6:
            _eval(_parse_expr(stripped[6:].strip()), env, lineno)
        return False
    m = _ASSERT_RE.match(stripped)
    if m:
        value = _eval(_parse_expr(m.group(1)), env, lineno)
        if not value:
            raise WhisperCLIError(f"line {lineno}: assertion failed: {stripped}")
        return True
    m = _PRINT_RE.match(stripped)
    if m:
        value = _eval(_parse_expr(m.group(1)), env, lineno)
        out.append(str(value))
        return True
    m_let = _ASSIGN_RE.match(stripped)
    if m_let:
        env[m_let.group(1)] = _eval(_parse_expr(m_let.group(2)), env, lineno)
        return True
    m_plain = _PLAIN_ASSIGN_RE.match(stripped)
    if m_plain and m_plain.group(3) is not None:
        name, aug, expr_src = m_plain.group(1), m_plain.group(2) or "=", m_plain.group(3)
        value = _eval(_parse_expr(expr_src), env, lineno)
        if aug == "=":
            env[name] = value
        else:
            if name not in env:
                raise WhisperCLIError(f"line {lineno}: undefined name {name!r}")
            ops = {"+=": "+", "-=": "-", "*=": "*", "/=": "/"}
            env[name] = _eval(BinaryExpr(ops[aug], LiteralExpr(env[name]), LiteralExpr(value)), env, lineno)
        return True
    # bare expression statement
    _eval(_parse_expr(stripped), env, lineno)
    return True


def run_source(source: str, env: dict | None = None) -> tuple[list[str], dict]:
    """Execute the subset program; returns (printed lines, final env)."""
    out: list[str] = []
    env = dict(env or {})
    for lineno, line in enumerate(source.splitlines(), 1):
        try:
            if not _exec_line(line, env, out, lineno):
                break
        except RuntimeExit as exc:
            exc.output = tuple(out)
            raise
    return out, env


def check_source(source: str, env: dict | None = None) -> list[str]:
    """Lex + parse-validate every line; returns error strings (empty = clean)."""
    errors: list[str] = []
    try:
        tokenize(source)
    except LexerError as exc:
        return [f"line {exc.line}: {exc}"]
    env_probe: dict = RuntimeEnvironment.from_process([]).bindings() if env is None else dict(env)
    for lineno, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            continue
        first = stripped.split(None, 1)[0].rstrip(":")
        if first in BLOCK_STARTERS_PARSED:
            continue  # block headers: lexing passed; constructs land with later tickets
        try:
            env_probe_out: list[str] = []
            _exec_line(line, env_probe, env_probe_out, lineno, checking=True)
        except WhisperCLIError as exc:
            if UNSUPPORTED_MSG in str(exc):
                continue  # indented/block lines are check-clean, run-unsupported
            errors.append(str(exc))
        except Exception as exc:  # parser errors etc.
            errors.append(f"line {lineno}: {exc}")
    return errors


BLOCK_STARTERS_PARSED = {"fn", "if", "elif", "else", "while", "for", "match",
                         "struct", "enum", "import", "from", "pyimport"}


# --- transpiler (build) -----------------------------------------------------------

def transpile(source: str) -> str:
    """Transpile the subset program to a standalone Python script."""
    py_lines = [
        "#!/usr/bin/env python3", "# built by whisper build (subset transpiler)",
        "import sys as _wh_sys", "import os as _wh_os",
        "argv = _wh_sys.argv[1:]", "argc = len(argv)", "env = dict(_wh_os.environ)",
        "program_name = _wh_sys.argv[0]",
        "def _wh_exit(code=0):",
        "    if type(code) is not int or not 0 <= code <= 255:",
        "        raise ValueError('exit code must be an integer from 0 through 255')",
        "    raise SystemExit(code)",
    ]
    for lineno, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            py_lines.append(line if not stripped else f"# {stripped}")
            continue
        first = stripped.split(None, 1)[0].rstrip(":")
        if first in BLOCK_STARTERS_PARSED or line[:1] in (" ", "\t"):
            raise WhisperCLIError(f"line {lineno}: cannot build {UNSUPPORTED_MSG}: {first!r}")
        m = _EXIT_RE.match(stripped)
        if m:
            py_lines.append(f"_wh_exit({_to_py_expr(m.group(1)) if m.group(1).strip() else '0'})")
            continue
        m = _ASSERT_RE.match(stripped)
        if m:
            py_lines.append(f"assert ({_to_py_expr(m.group(1))}), 'line {lineno}'")
            continue
        m = _PRINT_RE.match(stripped)
        if m:
            py_lines.append(f"print({_to_py_expr(m.group(1))})")
            continue
        m = _ASSIGN_RE.match(stripped)
        if m and len(m.groups()) == 2:
            py_lines.append(f"{m.group(1)} = {_to_py_expr(m.group(2))}")
            continue
        m = _PLAIN_ASSIGN_RE.match(stripped)
        if m and m.group(3) is not None:
            name, aug, expr = m.group(1), m.group(2) or "=", m.group(3)
            py_lines.append(f"{name} {aug} {_to_py_expr(expr)}")
            continue
        if stripped.startswith("return"):
            py_lines.append("raise SystemExit(0)")
            continue
        py_lines.append(_to_py_expr(stripped))
    return "\n".join(py_lines) + "\n"


def _to_py_expr(expr: str) -> str:
    expr = expr.strip()
    if "|>" in expr or "??" in expr:
        raise WhisperCLIError(f"cannot build expression with |> or ??: {expr!r}")
    # Word-boundary literal mapping (strings untouched in the subset corpus).
    expr = re.sub(r"\btrue\b", "True", expr)
    expr = re.sub(r"\bfalse\b", "False", expr)
    expr = re.sub(r"\bnone\b", "None", expr)
    return expr


# --- formatter / linter -------------------------------------------------------------

def format_source(source: str) -> str:
    """Reindent by block structure; idempotent. Blank runs collapse to one."""
    out: list[str] = []
    level = 0
    blank_pending = False
    for raw in source.splitlines():
        stripped = raw.strip()
        if not stripped:
            blank_pending = True
            continue
        if out and blank_pending:
            out.append("")
        blank_pending = False
        cur_level = level
        opener = stripped.endswith(":") or stripped.split(None, 1)[0] in BLOCK_STARTERS_PARSED
        if stripped.split(None, 1)[0] in ("elif", "else"):
            cur_level = max(0, level - 1)
        out.append("    " * cur_level + stripped.rstrip())
        if opener:
            level = cur_level + 1
        elif stripped.split(None, 1)[0] in ("elif", "else"):
            level = cur_level + 1
    return "\n".join(out) + ("\n" if out else "")


def lint_source(source: str) -> list[tuple[str, str]]:
    """Return (severity, message) findings: error=tab indent, warn=rules below."""
    findings: list[tuple[str, str]] = []
    for lineno, line in enumerate(source.splitlines(), 1):
        if line.startswith("\t"):
            findings.append(("error", f"line {lineno}: tab indentation (use spaces)"))
        if line != line.rstrip():
            findings.append(("warning", f"line {lineno}: trailing whitespace"))
        if len(line) > 100:
            findings.append(("warning", f"line {lineno}: line exceeds 100 chars ({len(line)})"))
        if "TODO" in line or "FIXME" in line:
            findings.append(("warning", f"line {lineno}: TODO/FIXME marker present"))
    return findings


# --- subcommands --------------------------------------------------------------------

def _read(path: str) -> str:
    p = Path(path)
    if not p.is_file():
        raise WhisperCLIError(f"no such file: {path}")
    return p.read_text(encoding="utf-8")


def cmd_check(args) -> int:
    errors = check_source(_read(args.file))
    for e in errors:
        print(e, file=sys.stderr)
    if errors:
        return 1
    print("OK")
    return 0


def _needs_full_runtime(source: str) -> bool:
    for line in source.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("//"):
            continue
        first = s.split(None, 1)[0].rstrip(":")
        if first in (
            "fn", "fun", "pub", "async", "type", "struct", "enum", "trait", "impl",
            "if", "elif", "else", "for", "while", "match", "import", "from", "pyimport", "const",
        ):
            return True
    return False


def cmd_run(args) -> int:
    source = _read(args.file)
    program_args = list(args.program_args)
    if program_args[:1] == ["--"]:
        program_args = program_args[1:]
    runtime = RuntimeEnvironment.from_process(program_args, program_name=args.file)

    if _needs_full_runtime(source):
        from whisper_lang.vm.full_runtime import WhisperRuntimeError, run_whisper_program
        try:
            ret, _printed, _env = run_whisper_program(
                source,
                source_path=Path(args.file),
                extra_env=runtime.bindings(),
                call_main=True,
                capture_stdout=False,
            )
        except RuntimeExit as exc:
            return exc.code
        except SystemExit as exc:
            return int(exc.code) if isinstance(exc.code, int) else 0
        except WhisperRuntimeError as exc:
            print(f"whisper: {exc}", file=sys.stderr)
            return 1
        if ret is not None and ret != 0:
            print(ret)
        return 0

    errors = check_source(source, runtime.bindings())
    fatal = [e for e in errors]
    if fatal:
        for e in fatal:
            print(e, file=sys.stderr)
        return 1
    try:
        out, _env = run_source(source, runtime.bindings())
    except RuntimeExit as exc:
        for line in exc.output:
            print(line)
        return exc.code
    except WhisperCLIError as exc:
        print(f"whisper: {exc}", file=sys.stderr)
        return 1
    for line in out:
        print(line)
    return 0


def cmd_build(args) -> int:
    if getattr(args, "js", False):
        # WHISP-506: Whisper -> clean ES2022 JavaScript.
        out_path = Path(args.output) if args.output else Path(args.file).with_suffix(".js")
        try:
            if getattr(args, "bundle", False):
                # WHISP-514: multi-file .wh imports -> one .js bundle.
                from whisper_lang.codegen.js_bundler import JsBundleError, bundle
                built = bundle(args.file, out_path).path
            else:
                from whisper_lang.codegen.js_compiler import compile_file
                built = compile_file(args.file, out_path)
        except (ValueError, OSError) as exc:
            print(f"whisper: {exc}", file=sys.stderr)
            return 1
        print(f"built JavaScript {built}")
        return 0
    use_native = bool(getattr(args, "native", False)) or (
        bool(args.output) and str(args.output).lower().endswith(".exe")
    )
    if use_native:
        from whisper_lang.codegen.native_compiler import NativeCompileError, build_native_exe
        default_suffix = ".exe" if sys.platform == "win32" else ""
        out_path = Path(args.output) if args.output else Path(args.file).with_suffix(default_suffix)
        try:
            built = build_native_exe(args.file, out_path, release=bool(getattr(args, "release", False)))
        except (NativeCompileError, RuntimeError, OSError) as exc:
            print(f"whisper: {exc}", file=sys.stderr)
            return 1
        print(f"built native executable {built}")
        return 0
    source = _read(args.file)
    out_path = Path(args.output) if args.output else Path(args.file).with_suffix(".py")
    try:
        code = transpile(source)
    except WhisperCLIError as exc:
        print(f"whisper: {exc}", file=sys.stderr)
        return 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(code, encoding="utf-8")
    print(f"built {out_path}")
    return 0


def cmd_repl(args) -> int:
    # WHISP-601: multi-line full-language repl v2 (replaces the v1 loop;
    # WHISP-101's scripted-session expectations still hold).
    from whisper_lang.vm.repl_v2 import run_repl
    try:
        return run_repl()
    except KeyboardInterrupt:
        print()
        return 0


def cmd_test(args) -> int:
    from whisper_lang.tools.test_runner import discover_and_run, discover_files, has_tests
    target = Path(args.path)
    files = discover_files(target)
    test_files = [f for f in files if has_tests(f)]
    if test_files:
        report = discover_and_run(target)
        for r in report.results:
            label = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP", "error": "ERROR"}[r.status]
            suffix = f": {r.message}" if r.message else ""
            print(f"{label} {r.file}::{r.name}{suffix}")
        counts = report.counts()
        print(f"{counts['passed']} passed, {counts['failed']} failed, "
              f"{counts['skipped']} skipped, {counts['error']} error")
        return report.exit_code
    if not files:
        print(f"whisper test: no .wh files under {target}", file=sys.stderr)
        return 1
    failures = 0
    for f in files:
        try:
            run_source(f.read_text(encoding="utf-8"))
            print(f"PASS {f}")
        except WhisperCLIError as exc:
            failures += 1
            print(f"FAIL {f}: {exc}")
    return 1 if failures else 0


def cmd_fmt(args) -> int:
    # WHISP-602: formatter v2 (comment-preserving, indent + brace styles).
    from whisper_lang.tools.formatter_v2 import format_source as format_v2
    source = _read(args.file)
    formatted = format_v2(source, style=getattr(args, "style", "indent") or "indent")
    if args.check:
        if formatted != source:
            print(f"{args.file}: not formatted", file=sys.stderr)
            return 1
        return 0
    Path(args.file).write_text(formatted, encoding="utf-8")
    return 0


def cmd_lint(args) -> int:
    findings = lint_source(_read(args.file))
    for sev, msg in findings:
        print(f"{sev}: {msg}", file=sys.stderr)
    return 1 if any(s == "error" for s, _ in findings) else 0


def _manifest_text(name: str) -> str:
    return f'[package]\nname = "{name}"\nversion = "0.1.0"\nentry = "main.wh"\n'


def cmd_pkg(args) -> int:
    action = args.pkg_action
    if action == "graph":
        from whisper_lang.pkg.dep_graph import cmd_graph
        return cmd_graph(args.dir, args.graph_format, args.graph_output)
    if action == "init":
        root = Path(args.dir)
        root.mkdir(parents=True, exist_ok=True)
        (root / "whisper.toml").write_text(_manifest_text(root.name), encoding="utf-8")
        (root / "main.wh").write_text('print("hello from whisper")\n', encoding="utf-8")
        print(f"initialized {root}")
        return 0
    if action == "validate":
        root = Path(args.dir)
        manifest = root / "whisper.toml"
        if not manifest.is_file():
            print(f"whisper: no whisper.toml in {root}", file=sys.stderr)
            return 1
        try:
            import tomllib
        except ModuleNotFoundError:  # very old Python: minimal parse fallback
            tomllib = None
        if tomllib is not None:
            data = tomllib.loads(manifest.read_text(encoding="utf-8"))
            pkg = data.get("package", {})
            for field_name in ("name", "version", "entry"):
                if not pkg.get(field_name):
                    print(f"whisper: whisper.toml missing package.{field_name}", file=sys.stderr)
                    return 1
            if not (root / str(pkg["entry"])).is_file():
                print(f"whisper: entry file {pkg['entry']} not found", file=sys.stderr)
                return 1
        print("OK")
        return 0
    return 2


def cmd_new(args) -> int:
    from whisper_lang.cli.scaffold import scaffold_project
    raw = Path(args.name)
    if raw.is_absolute():
        parent, name = raw.parent, raw.name
    elif len(raw.parts) > 1:
        parent, name = Path.cwd() / raw.parent, raw.name
    else:
        parent, name = Path.cwd(), raw.name
    if getattr(args, "template", None) == "hybrid":
        # WHISP-418: hybrid .wh + Python package template.
        from whisper_lang.cli.template_hybrid import scaffold_hybrid_project
        report = scaffold_hybrid_project(name, parent, force=args.force)
    else:
        report = scaffold_project(name, parent, kind=args.kind, force=args.force)
    print(f"created {report.kind} project at {report.root}")
    for rel in report.created:
        print(f"  {rel}")
    return 0


def cmd_lsp(args) -> int:
    from whisper_lang.cli.lsp import serve_stdio
    return serve_stdio(sys.stdin.buffer, sys.stdout.buffer)


def cmd_doctor(args) -> int:
    import shutil
    import subprocess
    import urllib.request

    if getattr(args, "py", False):
        # WHISP-417: pyimport inspector (`whisper doctor --py`).
        from whisper_lang.cli.doctor_py import run_doctor_py
        modules = []
        for chunk in getattr(args, "py_module", []) or []:
            modules.extend(p.strip() for p in chunk.split(",") if p.strip())
        return run_doctor_py(modules)

    print(f"Whisper Lang : {__version__}")
    print(f"Python Bridge: {sys.version.split()[0]} ({sys.executable})")
    rustc = shutil.which("rustc")
    if rustc:
        ver = subprocess.run([rustc, "--version"], capture_output=True, text=True).stdout.strip()
        print(f"Native Build : OK ({ver})")
    else:
        print("Native Build : rustc not found on PATH (install Rust for native .exe builds)")
    try:
        with urllib.request.urlopen("http://127.0.0.1:11435/health", timeout=1.5) as r:
            status = "ONLINE (http://127.0.0.1:11435)" if r.status == 200 else f"HTTP {r.status}"
    except Exception:
        status = "offline (start with `atlas serve`)"
    print(f"Whisper ATLAS: {status}")
    return 0


def cmd_translate(args) -> int:
    from whisper_lang.tools.py_to_wh import TranslationError, translate_file
    try:
        target = translate_file(args.file, args.output)
    except (OSError, TranslationError) as exc:
        print(f"whisper translate: {exc}", file=sys.stderr)
        return 1
    print(f"translated {args.file} -> {target}")
    return 0


def cmd_schema_gen(args) -> int:
    from whisper_lang.tools.schema_infer import main as schema_gen_main
    forwarded = [args.file, "--name", args.name]
    if args.output:
        forwarded.extend(["--output", args.output])
    return schema_gen_main(forwarded)


def cmd_bench(args) -> int:
    import subprocess
    import tempfile
    import time

    target = Path(args.file)
    source = _read(str(target))
    runs = max(1, int(args.runs))
    from whisper_lang.vm.full_runtime import run_whisper_program

    vm_times: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        run_whisper_program(source, source_path=target, call_main=True, capture_stdout=True)
        vm_times.append((time.perf_counter() - t0) * 1000.0)
    print(f"[VM]     {target.name}: avg {sum(vm_times)/len(vm_times):.2f} ms (min {min(vm_times):.2f} ms, {runs} runs)")

    if args.native:
        from whisper_lang.codegen.native_compiler import build_native_exe
        with tempfile.TemporaryDirectory(prefix="wh_bench_") as td:
            exe = Path(td) / (target.stem + (".exe" if sys.platform == "win32" else ""))
            t_b = time.perf_counter()
            build_native_exe(target, exe, release=True)
            build_ms = (time.perf_counter() - t_b) * 1000.0
            nat_times: list[float] = []
            for _ in range(runs):
                t0 = time.perf_counter()
                subprocess.run([str(exe)], capture_output=True, check=True)
                nat_times.append((time.perf_counter() - t0) * 1000.0)
            print(f"[Native] {target.name}: avg {sum(nat_times)/len(nat_times):.2f} ms (min {min(nat_times):.2f} ms, build {build_ms:.0f} ms)")
    return 0


def cmd_mem_profile(args) -> int:
    from whisper_lang.tools.mem_profiler import MemoryProfilerError, profile_file

    try:
        report = profile_file(args.file, top=args.top, frames=args.frames)
    except MemoryProfilerError as exc:
        raise WhisperCLIError(str(exc)) from exc
    print(report.to_json() if args.json else report.to_text())
    return 0


def cmd_clean(args) -> int:
    import shutil

    root = Path(args.dir).resolve()
    removed = 0
    for name in ("build", ".whisper_cache", "__pycache__"):
        p = root / name
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            removed += 1
            print(f"removed {p}")
    if removed == 0:
        print("nothing to clean")
    return 0


def cmd_ide(args) -> int:
    import subprocess
    import threading
    import time

    repo_root = Path(__file__).resolve().parents[2]
    ide_server = repo_root / "ide" / "server.py"
    if not ide_server.is_file():
        print("whisper: optional Whisper IDE is not installed", file=sys.stderr)
        return 1
    cmd = [sys.executable, str(ide_server), "--port", str(args.port)]
    if getattr(args, "window", False):
        def _open_win() -> None:
            time.sleep(1.2)
            from whisper_lang.cli.ide_window import build_ide_window_cmd
            try:
                subprocess.Popen(build_ide_window_cmd(port=args.port))
            except Exception:
                pass
        threading.Thread(target=_open_win, daemon=True).start()
    return subprocess.call(cmd)


def _cmd_watch_cli(args) -> int:
    from whisper_lang.cli.cmd_watch import watch
    p = Path(args.file)
    def _runner(_src: str) -> int:
        ns = argparse.Namespace(file=str(p), program_args=[])
        return cmd_run(ns)
    watch(p, _runner, cycles=args.cycles, pause_s=args.interval)
    return 0


def _cmd_doc_cli(args) -> int:
    from whisper_lang.tools.docgen import generate_docs_for_path
    md = generate_docs_for_path(Path(args.path))
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        print(f"wrote docs -> {out}")
    else:
        print(md)
    return 0


def _cmd_userscript_cli(args) -> int:
    from whisper_lang.tools.userscript import package_userscript
    src = Path(args.file)
    js_out = package_userscript(src)
    out = Path(args.output) if args.output else src.with_suffix(".user.js")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(js_out, encoding="utf-8")
    print(f"built userscript -> {out}")
    return 0


def cmd_explain(args) -> int:
    from whisper_lang.tools.ai_explain import explain_file
    print(explain_file(args.file))
    return 0


def cmd_fix(args) -> int:
    from whisper_lang.tools.ai_fix import diagnose_and_propose
    res = diagnose_and_propose(Path(args.file))
    print(res)
    return 0


def cmd_review(args) -> int:
    from whisper_lang.tools.ai_review import review_file
    findings = review_file(Path(args.file))
    if isinstance(findings, list):
        if not findings:
            print("OK — no issues found")
        for f in findings:
            print(f)
    else:
        print(findings)
    return 0


def cmd_changelog(args) -> int:
    """Delegate changelog flags to the AI-aware history tool."""
    from whisper_lang.tools.ai_changelog import main as changelog_main

    forwarded = ["--repo", args.repo, "--limit", str(args.limit), "--version", args.release]
    for flag, value in (("--since", args.since), ("--until", args.until),
                        ("--path", args.history_path), ("--output", args.output),
                        ("--model", args.model), ("--endpoint", args.endpoint)):
        if value is not None:
            forwarded.extend([flag, value])
    if args.ai:
        forwarded.append("--ai")
    return changelog_main(forwarded)


def cmd_learn(args) -> int:
    from whisper_lang.tools.learn_cli import main as learn_main

    forwarded = []
    if args.lesson is not None:
        forwarded.extend(["--lesson", str(args.lesson)])
    if args.all:
        forwarded.append("--all")
    if args.list:
        forwarded.append("--list")
    if args.check is not None:
        forwarded.extend(["--check", args.check])
    return learn_main(forwarded)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="whisper", description="Whisper language standalone CLI")
    p.add_argument("--version", action="version", version=f"whisper {__version__}")
    sub = p.add_subparsers(dest="cmd", metavar="COMMAND")

    s = sub.add_parser("run", help="run a .wh program (subset interpreter)")
    s.add_argument("file")
    s.add_argument("program_args", nargs=argparse.REMAINDER, help="arguments forwarded to the .wh program")
    s.set_defaults(func=cmd_run)
    s = sub.add_parser("build", help="build a standalone script or native executable from a .wh program")
    s.add_argument("file"); s.add_argument("-o", "--output", default=None)
    s.add_argument("--native", action="store_true", help="compile to a standalone native executable via rustc")
    s.add_argument("--js", action="store_true", help="compile to clean ES2022 JavaScript (WHISP-506)")
    s.add_argument("--bundle", action="store_true", help="with --js: bundle local .wh imports into one .js file (WHISP-514)")
    s.add_argument("--release", action="store_true", help="enable release optimizations for native builds")
    s.set_defaults(func=cmd_build)
    s = sub.add_parser("check", help="lex/parse-check a .wh file")
    s.add_argument("file"); s.set_defaults(func=cmd_check)
    s = sub.add_parser("repl", help="interactive evaluator"); s.set_defaults(func=cmd_repl)
    s = sub.add_parser("test", help="run .wh programs (assert statements gate)")
    s.add_argument("path", nargs="?", default="."); s.set_defaults(func=cmd_test)
    s = sub.add_parser("fmt", help="format a .wh file")
    s.add_argument("file"); s.add_argument("--check", action="store_true")
    s.add_argument("--style", choices=["indent", "brace"], default="indent", help="layout style (WHISP-602)")
    s.set_defaults(func=cmd_fmt)
    s = sub.add_parser("lint", help="lint a .wh file")
    s.add_argument("file"); s.set_defaults(func=cmd_lint)
    s = sub.add_parser("pkg", help="package manifest commands")
    s.add_argument("pkg_action", choices=["init", "validate", "graph"])
    s.add_argument("--format", dest="graph_format", choices=["text", "dot", "svg", "json"], default="text")
    s.add_argument("--output", dest="graph_output", help="write the dependency graph to this file")
    s.add_argument("dir", nargs="?", default="."); s.set_defaults(func=cmd_pkg)
    s = sub.add_parser("new", help="scaffold a new Whisper project")
    s.add_argument("name")
    s.add_argument("--kind", choices=["console", "library"], default="console")
    s.add_argument("--template", choices=["hybrid"], default=None, help="hybrid .wh + Python package template (WHISP-418)")
    s.add_argument("--force", action="store_true", help="overwrite scaffold-owned files in an existing dir")
    s.set_defaults(func=cmd_new)
    s = sub.add_parser("lsp", help="language server over stdio"); s.set_defaults(func=cmd_lsp)
    s = sub.add_parser("doctor", help="check Whisper toolchain, Rust native compiler, Python & ATLAS")
    s.add_argument("--py", action="store_true", help="inspect the pyimport Python environment (WHISP-417)")
    s.add_argument("--py-module", action="append", default=[], help="module to check with --py (repeatable)")
    s.set_defaults(func=cmd_doctor)
    s = sub.add_parser("bench", help="benchmark a .wh program (VM and optional --native)")
    s.add_argument("file")
    s.add_argument("--runs", type=int, default=5)
    s.add_argument("--native", action="store_true")
    s.set_defaults(func=cmd_bench)
    s = sub.add_parser("profile", help="profile Python allocations while running a .wh program")
    s.add_argument("file")
    s.add_argument("--mem", action="store_true", required=True, help="measure Python traced allocations")
    s.add_argument("--top", type=int, default=20)
    s.add_argument("--frames", type=int, default=10)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_mem_profile)
    s = sub.add_parser("clean", help="remove build artifacts and cache directories")
    s.add_argument("dir", nargs="?", default=".")
    s.set_defaults(func=cmd_clean)
    s = sub.add_parser("translate", help="translate supported Python source to a Whisper .wh file")
    s.add_argument("file")
    s.add_argument("-o", "--output", default=None)
    s.set_defaults(func=cmd_translate)
    s = sub.add_parser("schema-gen", help="infer Whisper types from JSON or CSV sample data")
    s.add_argument("file")
    s.add_argument("--name", default="Inferred")
    s.add_argument("-o", "--output", default=None)
    s.set_defaults(func=cmd_schema_gen)
    s = sub.add_parser("ide", help="launch the optional Whisper IDE")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--window", action="store_true", help="open Whisper IDE in its own desktop window")
    s.set_defaults(func=cmd_ide)
    s = sub.add_parser("changelog", help="generate a Git changelog (offline or via APEX)")
    s.add_argument("--repo", default=".", help="Git repository path")
    s.add_argument("--since", help="Git date/ref lower bound")
    s.add_argument("--until", help="Git date/ref upper bound")
    s.add_argument("--path", dest="history_path", help="Limit history to a path")
    s.add_argument("--limit", type=int, default=200, help="Maximum commits to inspect")
    s.add_argument("--version", dest="release", default="Unreleased", help="Release label")
    s.add_argument("--output", help="Write Markdown to a file")
    s.add_argument("--ai", action="store_true", help="Use APEX when available; otherwise fall back")
    s.add_argument("--model", default="atlas-default")
    s.add_argument("--endpoint", default="http://127.0.0.1:8787/v1")
    s.set_defaults(func=cmd_changelog)
    s = sub.add_parser("explain", help="plain-English explanation of a .wh file")
    s.add_argument("file")
    s.set_defaults(func=cmd_explain)
    s = sub.add_parser("fix", help="diagnose errors in a .wh file and propose a verified fix")
    s.add_argument("file")
    s.set_defaults(func=cmd_fix)
    s = sub.add_parser("review", help="automated bug & safety review of a .wh file")
    s.add_argument("file")
    s.set_defaults(func=cmd_review)
    s = sub.add_parser("learn", help="guided lessons using the standalone parser and VM")
    s.add_argument("--lesson", type=int)
    group = s.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true")
    group.add_argument("--list", action="store_true")
    group.add_argument("--check")
    s.set_defaults(func=cmd_learn)
    from whisper_lang.cli.cmd_serve import cmd_serve
    s = sub.add_parser("serve", help="serve a 1-file reactive Whisper web app")
    s.add_argument("file")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    s.set_defaults(func=cmd_serve)
    from whisper_lang.cli.cmd_ship import add_ship_subparser
    add_ship_subparser(sub)
    s = sub.add_parser("watch", help="watch a .wh file and re-run on save")
    s.add_argument("file")
    s.add_argument("--cycles", type=int, default=1000)
    s.add_argument("--interval", type=float, default=0.5)
    s.set_defaults(func=_cmd_watch_cli)
    s = sub.add_parser("doc", help="generate Markdown/HTML API docs from .wh comments")
    s.add_argument("path")
    s.add_argument("-o", "--output", default=None)
    s.set_defaults(func=_cmd_doc_cli)
    s = sub.add_parser("userscript", help="package a .wh script as a browser .user.js userscript")
    s.add_argument("file")
    s.add_argument("-o", "--output", default=None)
    s.set_defaults(func=_cmd_userscript_cli)

    def _cmd_migrate_cli(args) -> int:
        from whisper_lang.ecosystem.wh_migrate import main as migrate_main
        argv_m: list[str] = []
        if args.path:
            argv_m.append(args.path)
        if args.dry_run:
            argv_m.append("--dry-run")
        if args.no_backup:
            argv_m.append("--no-backup")
        if args.json:
            argv_m.append("--json")
        if args.self_test:
            argv_m.append("--self-test")
        return int(migrate_main(argv_m) or 0)

    s = sub.add_parser("migrate", help="migrate a Whisper Lang v1.0 project to v2.0")
    s.add_argument("path", nargs="?", default=None)
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--no-backup", action="store_true")
    s.add_argument("--json", action="store_true")
    s.add_argument("--self-test", action="store_true")
    s.set_defaults(func=_cmd_migrate_cli)

    def _cmd_v2_status_cli(_args) -> int:
        import json as _json
        from whisper_lang.v2_platform import WhisperLangV2
        print(_json.dumps(WhisperLangV2().status(), indent=2))
        return 0

    s = sub.add_parser("v2-status", help="show Whisper Lang v2.0 AI-Native & Self-Hosting status")
    s.set_defaults(func=_cmd_v2_status_cli)

    def _cmd_selfhost_verify_cli(_args) -> int:
        import pytest as _pytest
        from pathlib import Path as _Path
        base = _Path(__file__).resolve().parents[1] / "selfhost"
        return int(_pytest.main([str(base / "test_sh_vm.py"), str(base / "test_sh_native.py"), "-q"]))

    s = sub.add_parser("selfhost-verify", help="verify Stage-0->Stage-1 VM & native codegen parity on all 10 examples")
    s.set_defaults(func=_cmd_selfhost_verify_cli)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    try:
        return int(args.func(args))
    except WhisperCLIError as exc:
        print(f"whisper: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
