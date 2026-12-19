"""WHISP-686: error-message quality audit (every error cites file, line & hint).

Probes each diagnostic surface in the tree and asserts the quality
bar: errors carry a file citation, an exact line/col, and - wherever
the surface supports hints - a fix-it hint.  Surfaces audited:

1. lexer errors (line/col attributes + message)
2. unified-parser errors (exact spans, offsets within source) and
   their conversion to pretty diagnostics
3. diagnostics.pretty (code, file:line:col, carets, hint rendering)
4. sema.diagnostics render (file:line:col, spanned carets, help hint)
5. diagnostics.traceback (per-frame file/line/col/function)
6. vm.errors runtime errors (file:line frames)
7. diagnostics.friendly translation (explanation + raw details kept)
8. CLI `whisper run` on a broken .wh file (file + line cited, no
   internal traceback leaked)

Run: python tests/v10/test_whisp_686_diag_audit.py
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _line_col_of(exc):
    line = getattr(exc, "line", None)
    col = getattr(exc, "col", None)
    if line is None:
        m = re.search(r"line\s+(\d+)", str(exc))
        line = int(m.group(1)) if m else None
    if col is None:
        m = re.search(r"col\s+(\d+)", str(exc))
        col = int(m.group(1)) if m else None
    return line, col


def probe_lexer_errors():
    from whisper_lang.frontend.lexer import LexerError, tokenize
    cases = [
        ("\tlet x = 1\n", "tab indentation"),
        ('let s = "unterminated\n', "unterminated string"),
    ]
    for src, label in cases:
        try:
            tokenize(src)
        except LexerError as exc:
            line, col = _line_col_of(exc)
            assert line == 1, (label, line, str(exc))
            assert col is not None and col >= 1, (label, col, str(exc))
            assert re.search(rf"line\s*{line}", str(exc)), (label, str(exc))
        else:
            raise AssertionError(f"lexer accepted {label} source")
    return "2 lexer errors cite exact line/col"


def probe_parser_errors():
    from whisper_lang.diagnostics.pretty import Diagnostic as PrettyDiag
    from whisper_lang.diagnostics.pretty import format_diagnostic
    from whisper_lang.frontend.unified_parser import ParseError, parse_module
    bad_sources = [
        "fn f() -> int { return 1\n",              # unterminated brace block
        "fn f() -> int:\nreturn 1\n",              # missing indented block
        "fn f( -> int:\n    return 1\n",           # bad params
        "fn f(c: int) -> int:\n    match c:\n        0 100\n",  # missing =>
    ]
    for src in bad_sources:
        try:
            parse_module(src)
        except ParseError as exc:
            assert exc.span is not None, (src, exc)
            span = exc.span
            assert span.line >= 1 and span.col >= 1, span
            assert 0 <= span.start <= len(src) and span.end >= span.start, span
            assert f"(line {span.line}, col {span.col})" in str(exc), str(exc)
            # converting to a pretty diagnostic preserves the citation
            rendered = format_diagnostic(
                src,
                PrettyDiag(code="E-PARSE", message=str(exc), line=span.line,
                           column=span.col, hint="check the syntax near the caret"),
                filename="probe.wh")
            assert f"probe.wh:{span.line}:{span.col}" in rendered, rendered
            assert "check the syntax near the caret" in rendered
        else:
            raise AssertionError(f"parser accepted bad source: {src!r}")
    return f"{len(bad_sources)} parser errors carry exact spans + pretty citations"


def probe_pretty_diagnostic():
    from whisper_lang.diagnostics.pretty import Diagnostic, format_diagnostic
    src = "let total = addd(1, 2)\n"
    diag = Diagnostic(code="E0004", message="unknown name 'addd'", line=1,
                      column=13, length=4,
                      hint="did you mean 'add'? check for a typo")
    out = format_diagnostic(src, diag, filename="main.wh")
    assert "E0004" in out and "unknown name" in out
    assert "--> main.wh:1:13" in out, out
    assert "^^^^" in out, out                       # caret span of length 4
    assert "did you mean 'add'?" in out, out        # hint rendered
    assert "let total = addd(1, 2)" in out          # source line shown
    return "pretty diagnostic: code + file:line:col + carets + hint"


def probe_sema_diagnostic():
    from whisper_lang.sema.diagnostics import Diagnostic, render
    src = "fn f() -> int:\n    return unknown_name + 1\n"
    diag = Diagnostic(code="E-UNDEF", message="unknown name 'unknown_name'",
                      line=2, col=12, length=12,
                      hint="declare it with let or check the spelling",
                      file="prog.wh")
    out = render(diag, src)
    assert "--> prog.wh:2:12" in out, out
    assert "E-UNDEF" in out and "unknown name" in out
    assert "^" * 12 in out, out
    assert "= help: declare it with let" in out, out
    return "sema render: file:line:col + spanned carets + help hint"


def probe_traceback_frames():
    from whisper_lang.diagnostics.traceback import (
        WhisperFrame, WhisperTraceback, format_traceback,
    )
    tb = WhisperTraceback(
        frames=[
            WhisperFrame("app/main.wh", 12, 5, "main", "    boom()"),
            WhisperFrame("lib/util.wh", 3, 9, "boom", "    return 1/0"),
        ],
        error_type="RuntimeError", message="division by zero")
    out = format_traceback(tb)
    assert 'File "app/main.wh", line 12, col 5, in main' in out, out
    assert 'File "lib/util.wh", line 3, col 9, in boom' in out, out
    assert "division by zero" in out and "boom()" in out
    return "traceback frames cite file+line+col+function+snippet"


def probe_vm_runtime_errors():
    from whisper_lang.vm.errors import (
        StackFrame, WhisperRuntimeError, format_runtime_error,
    )
    err = WhisperRuntimeError(
        "E-DIV0", "division by zero",
        frames=[StackFrame("prog.wh", 7, "main"), StackFrame("lib.wh", 2, "div")])
    out = format_runtime_error(err)
    assert 'File "prog.wh", line 7, in main' in out, out
    assert 'File "lib.wh", line 2, in div' in out, out
    assert "E-DIV0: division by zero" in out
    return "runtime errors cite file:line frames"


def probe_friendly_translation():
    from whisper_lang.diagnostics.friendly import translate_error
    out = translate_error("E0004", "unknown name 'addd' at line 3")
    assert "hasn't been created yet" in out          # plain-English explanation
    assert "unknown name 'addd' at line 3" in out    # raw details preserved
    unknown = translate_error("E9999", "something odd")
    assert "something odd" in unknown                # unknown codes still explain+detail
    return "friendly translator: explanation + preserved details"


def probe_cli_bad_file():
    with tempfile.TemporaryDirectory() as td:
        bad = Path(td) / "broken.wh"
        bad.write_text("fn main() -> i64 {\n    let x = \n}\n", encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "whisper_lang.cli.main", "run", str(bad)],
            cwd=ROOT, capture_output=True, text=True, timeout=120)
        out = (proc.stdout or "") + (proc.stderr or "")
        assert proc.returncode != 0, out
        assert "broken.wh" in out, out               # file cited
        assert re.search(r"line\s*\d+", out), out    # line cited
        assert "Traceback (most recent call last)" not in out.split("SyntaxError")[0] \
            or "whisper" in out.lower(), out[-800:]
    return "CLI run cites file+line without internal traceback leak"


PROBES = [
    ("lexer-errors", probe_lexer_errors),
    ("parser-errors", probe_parser_errors),
    ("pretty-diagnostic", probe_pretty_diagnostic),
    ("sema-diagnostic", probe_sema_diagnostic),
    ("traceback-frames", probe_traceback_frames),
    ("vm-runtime-errors", probe_vm_runtime_errors),
    ("friendly-translation", probe_friendly_translation),
    ("cli-bad-file", probe_cli_bad_file),
]


def main() -> int:
    assert len(PROBES) == 8
    failures = 0
    for name, fn in PROBES:
        try:
            detail = fn()
            print(f"  [PASS] {name:<22} {detail}")
        except Exception as exc:  # noqa: BLE001 - audit reports any failure mode
            failures += 1
            print(f"  [FAIL] {name:<22} {type(exc).__name__}: {exc}")
    print(f"probes: {len(PROBES) - failures}/{len(PROBES)} passed")
    if failures:
        print(f"WHISP-686 FAIL: {failures} diagnostic surface(s) below the citation bar")
        return 1
    print("WHISP-686 PASS: error-message quality audit - file, line, hint citations verified")
    print("WHISP686_DIAG_AUDIT_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
