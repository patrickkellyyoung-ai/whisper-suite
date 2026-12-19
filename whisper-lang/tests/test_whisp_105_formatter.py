# WHISP-105: deterministic idempotent formatter tests.
#
# Acceptance: fmt(fmt(x)) == fmt(x) while preserving semantics -
# proven by idempotency on messy samples plus identical frontend
# lexer token streams ((kind, lexeme) incl. INDENT/DEDENT structure)
# before and after formatting, comment preservation, exact spacing
# rules, and CLI check/write modes.
#
# Run: python tests/test_whisp_105_formatter.py
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.frontend.lexer import tokenize  # noqa: E402
from whisper_lang.tools.formatter import format_file, format_source, main  # noqa: E402

MESSY = (
    "fn   add( a ,b )->i64{\n"
    "\treturn a+b*2  # double b\n"
    "}\n"
    "\n"
    "\n"
    "\n"
    "fn main( ){\n"
    "    let x=1+ 2*3\n"
    "    if x>5:\n"
    "        print( \"big # not comment\" ,x )\n"
    "    elif x==5:\n"
    "        print('five')\n"
    "    else:\n"
    "        print( 'small' )\n"
    "}\n"
)

CLEAN_SAMPLES = [
    "fn add(a: i64, b: i64) -> i64:\n    return a + b\n",
    "let x = -5\nlet y = not false\nlet z = a[0] + f(1, 2)\n",
    "struct Point:\n    x: i64\n    y: i64\n",
    "fn f() -> i64:\n    if x >= 10:\n        return 1\n    elif x == 5:\n        return 2\n    else:\n        return 3\n",
]


def token_stream(text: str):
    return [(t.kind, t.lexeme) for t in tokenize(text)]


def test_messy_formats_clean_and_idempotent():
    once = format_source(MESSY)
    twice = format_source(once)
    assert once == twice, f"not idempotent:\n--- once ---\n{once}\n--- twice ---\n{twice}"
    assert "\t" not in once
    assert once.endswith("\n") and not once.endswith("\n\n")
    assert "\n\n\n" not in once  # blank runs collapsed to one
    assert "fn add(a, b) -> i64 {" in once, once
    assert "return a + b * 2  # double b" in once, once
    assert 'print("big # not comment", x)' in once, once
    # Indentation normalized to 4-space levels.
    assert "\n    return a + b * 2" in once
    assert "\n        print(" in once  # if-block body at level 2


def test_semantic_token_equivalence():
    samples = [MESSY] + CLEAN_SAMPLES + [
        "let s = \"a+b # not a comment\"\nlet t = 'x  y'\n",
        "fn f(x:i64,y:i64)->bool:\n    return x>=10 and not y==0\n",
    ]
    for src in samples:
        formatted = format_source(src)
        # The Whisper lexer bans tabs; expand them in the ORIGINAL the
        # same way the formatter does before comparing token streams.
        lexable_original = src.replace("\t", "    ")
        assert token_stream(formatted) == token_stream(lexable_original), (
            f"token stream changed:\n{src!r}\n->\n{formatted!r}")
        assert format_source(formatted) == formatted, f"not idempotent for {src!r}"


def test_exact_spacing_rules():
    cases = {
        "let x=1+2*3": "let x = 1 + 2 * 3",
        "return -x": "return -x",
        "let y=not false": "let y = not false",
        "f(a,b)": "f(a, b)",
        "a [ 0 ]": "a[0]",
        "x : i64": "x: i64",
        "a==b": "a == b",
        "if x>5:": "if x > 5:",
        "let s='a  b'": "let s = 'a  b'",
        "x**2": "x ** 2",
        "return a->b": "return a -> b",
    }
    for messy, expected in cases.items():
        got = format_source(messy + "\n").strip()
        assert got == expected, (messy, got, expected)


def test_comments_and_strings_preserved():
    src = "# top comment\nlet x = 1  # trailing\n# own line\nlet y = \"# in string\"\n"
    out = format_source(src)
    assert "# top comment" in out and "# trailing" in out and "# own line" in out
    assert '"# in string"' in out
    assert format_source(out) == out
    assert token_stream(out) == token_stream(src)


def test_indent_unit_detection_and_tabs():
    two_space = "fn f():\n  let a = 1\n  if a:\n    return a\n"
    out = format_source(two_space)
    assert "    let a = 1" in out and "        return a" in out, out
    assert format_source(out) == out

    tabbed = "fn f():\n\tlet a = 1\n\tif a:\n\t\treturn a\n"
    out2 = format_source(tabbed)
    assert "\t" not in out2 and "    let a = 1" in out2 and "        return a" in out2, out2
    assert format_source(out2) == out2


def test_file_and_cli_check_modes():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        messy = td / "a.wh"
        messy.write_text("fn   add( a ,b )->i64{\n\treturn a+b\n}\n", encoding="utf-8")
        assert main(["--check", str(messy)]) == 1  # drift detected, untouched
        assert "a+b" in messy.read_text(encoding="utf-8")
        assert main([str(messy)]) == 0
        formatted = messy.read_text(encoding="utf-8")
        assert "a + b" in formatted
        assert main(["--check", str(messy)]) == 0
        assert format_file(messy, check=True) is True
        assert format_file(messy) is True


test_messy_formats_clean_and_idempotent()
test_semantic_token_equivalence()
test_exact_spacing_rules()
test_comments_and_strings_preserved()
test_indent_unit_detection_and_tabs()
test_file_and_cli_check_modes()

print("WHISP-105 PASS: formatter is deterministic + idempotent (fmt(fmt(x))==fmt(x)) and preserves lexer token semantics")
print("WHISP105_FORMATTER_OK")
