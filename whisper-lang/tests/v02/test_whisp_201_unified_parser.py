"""WHISP-201 acceptance: unified parser handles indent AND brace blocks.

Covers: fn (indent/brace/mixed), struct, enum, match (with guard),
async fn + await, pyimport, if/elif/else, for/while, assignments,
exact (line, col, start, end) spans, style-equivalence via dump(),
and loud ParseErrors on malformed input.

Run: python tests/v02/test_whisp_201_unified_parser.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.frontend.unified_parser import (  # noqa: E402
    Assign, FnDecl, If, Literal, MatchExpr, ParseError, Return, StructDecl,
    dump, parse_module,
)


def _fn(src, idx=0):
    return parse_module(src).items[idx]


def test_indent_fn_exact_span():
    src = "fn add(a: int, b: int) -> int:\n    return a + b\n"
    fn = _fn(src)
    assert isinstance(fn, FnDecl) and fn.name == "add"
    assert [p.name for p in fn.params] == ["a", "b"]
    assert fn.return_type == "int" and fn.body.style == "indent"
    # exact spans: fn starts at line1 col1 offset0; return kw at line2 col5
    assert (fn.span.line, fn.span.col, fn.span.start) == (1, 1, 0)
    ret = fn.body.body[0]
    assert isinstance(ret, Return)
    assert (ret.span.line, ret.span.col) == (2, 5), ret.span
    assert src[ret.span.start:ret.span.start + 6] == "return"
    lit_b = ret.value.right
    assert type(lit_b).__name__ == "Name"
    name_b = ret.value.right
    assert src[name_b.span.start:name_b.span.end] == "b"
    assert (name_b.span.line, name_b.span.col) == (2, 16), name_b.span


def test_brace_fn_and_mixed_module_equivalence():
    indent_src = (
        "fn add(a: int, b: int) -> int:\n"
        "    let t = a + b\n"
        "    return t * 2\n"
    )
    brace_src = "fn add(a: int, b: int) -> int { let t = a + b return t * 2 }\n"
    assert dump(parse_module(indent_src)) == dump(parse_module(brace_src))
    mixed = indent_src.replace("return t * 2", "return t * 2") + (
        "fn main() -> int { return add(1, 2) }\n")
    mod = parse_module(mixed)
    assert [f.name for f in mod.items] == ["add", "main"]
    assert mod.items[1].body.style == "brace"


def test_struct_both_styles():
    a = dump(parse_module("struct Point { x: int, y: int }\n"))
    b = dump(parse_module("struct Point:\n    x: int\n    y: int\n"))
    assert a == b, (a, b)
    st = _fn("struct Point { x: int, y: int }\n")
    assert isinstance(st, StructDecl)
    assert [(f.name, f.type) for f in st.fields] == [("x", "int"), ("y", "int")]
    assert (st.fields[0].span.line, st.fields[0].span.col) == (1, 16)


def test_enum_both_styles():
    a = dump(parse_module("enum Color { Red, Green(int, str), Blue }\n"))
    b = dump(parse_module("enum Color:\n    Red\n    Green(int, str)\n    Blue\n"))
    assert a == b, (a, b)
    en = _fn("enum Color { Red, Green(int, str), Blue }\n")
    assert [v.name for v in en.variants] == ["Red", "Green", "Blue"]
    assert en.variants[1].args == ["int", "str"]


def test_match_both_styles_with_guard():
    indent_src = (
        "fn f(c: int) -> int:\n"
        "    match c:\n"
        "        0 => 100\n"
        "        n if n > 10 => 200\n"
        "        _ => 300\n"
    )
    brace_src = ("fn f(c: int) -> int { match c { 0 => 100, "
                 "n if n > 10 => 200, _ => 300 } }\n")
    assert dump(parse_module(indent_src)) == dump(parse_module(brace_src))
    fn = _fn(indent_src)
    m = fn.body.body[0]
    assert isinstance(m.expr, MatchExpr)
    assert [type(a.pattern).__name__ for a in m.expr.arms] == [
        "LiteralPat", "BindingPat", "WildcardPat"]
    assert m.expr.arms[1].guard is not None
    assert m.expr.arms[0].pattern.value == 0
    # arm span: line 3, pattern col 9
    assert (m.expr.arms[0].span.line, m.expr.arms[0].pattern.span.col) == (3, 9)


def test_async_and_await():
    src = "async fn fetch(url: str) -> str:\n    return await get(url)\n"
    fn = _fn(src)
    assert fn.is_async and fn.name == "fetch"
    ret = fn.body.body[0]
    assert type(ret.value).__name__ == "Await", dump(fn)


def test_pyimport_forms():
    src = 'pyimport "math" as "m"\npyimport os\npyimport numpy as np\n'
    mod = parse_module(src)
    got = [(type(i).__name__, getattr(i, "module", ""), getattr(i, "alias", None))
           for i in mod.items]
    assert got == [("PyImport", "math", "m"), ("PyImport", "os", None),
                   ("PyImport", "numpy", "np")], got


def test_control_flow_and_assign():
    src = (
        "fn f(x: int) -> int:\n"
        "    var s = 0\n"
        "    for i in [1, 2, 3]:\n"
        "        s += i\n"
        "    while s < 10:\n"
        "        s += 1\n"
        "    if s > 5:\n"
        "        return s\n"
        "    elif s == 5:\n"
        "        return 5\n"
        "    else:\n"
        "        return -1\n"
    )
    fn = _fn(src)
    kinds = [type(s).__name__ for s in fn.body.body]
    assert kinds == ["Let", "For", "While", "If"], kinds
    assert isinstance(fn.body.body[2].body.body[0], Assign)
    ifn = fn.body.body[3]
    assert len(ifn.elifs) == 1 and ifn.otherwise is not None
    brace_if = "fn f(x: int) -> int { if x > 0 { return 1 } elif x == 0 { return 0 } else { return -1 } }\n"
    assert "Else(" in dump(parse_module(brace_if))


def test_brace_if_else_and_precedence():
    fn = _fn("fn f() -> int { return 1 + 2 * 3 }\n")
    ret = fn.body.body[0]
    # * binds tighter: 1 + (2 * 3)
    assert dump(ret.value) == "(1 + (2 * 3))", dump(ret.value)
    src = "fn f() -> int {\n if true { return 1 } else { return 0 } }\n"
    ifn = _fn(src).body.body[0]
    assert isinstance(ifn, If) and ifn.otherwise is not None and ifn.then.style == "brace"


def test_literals_and_try():
    src = "fn f() -> int:\n    let xs = [1, 2.5, \"hi\", true, none]\n    return xs[0]?\n"
    fn = _fn(src)
    let = fn.body.body[0]
    vals = let.value.items
    assert [type(v).__name__ for v in vals] == ["Literal"] * 5
    assert vals[0].value == 1 and vals[1].value == 2.5
    assert vals[2].value == "hi" and vals[3].value is True and vals[4].value is None
    assert type(fn.body.body[1].value).__name__ == "Try"


def test_errors_are_loud_with_spans():
    bad = [
        "fn f() -> int { return 1\n",                       # unterminated brace
        "fn f() -> int:\nreturn 1\n",                       # missing indent block
        "fn f( -> int:\n    return 1\n",                    # bad params
        "struct P { x: }\n",                                # bad field type
        "enum Color { Red, Green",                            # unterminated brace enum
        "fn f(c: int) -> int:\n    match c:\n        0 100\n",  # missing =>
    ]
    for src in bad:
        try:
            parse_module(src)
        except ParseError as e:
            assert e.span is not None, (src, e)
        else:
            raise AssertionError(f"expected ParseError for {src!r}")


def test_real_corpus_parses():
    # Every shipped .wh sample next to existing suites must tokenize+parse
    # or be rejected only via lexer rules (tabs) - never crash the parser
    # with a non-ParseError.
    import glob
    files = sorted(glob.glob(str(ROOT / "examples" / "*.wh"))) + \
        sorted(glob.glob(str(ROOT / "samples" / "*.wh")))
    assert files, "expected at least one shipped example to validate"
    checked = 0
    for path in files:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        try:
            mod = parse_module(text)
            if mod.items:
                assert mod.span.start == mod.items[0].span.start
                assert mod.span.end >= mod.items[-1].span.end
            checked += 1
        except ParseError:
            checked += 1  # loud rejection is acceptable; crash is not
    assert checked == len(files)


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-201 PASS: unified parser ({len(tests)} tests) - indent+brace, "
          "struct/enum/match/async/pyimport, exact spans")
    print("WHISP201_UNIFIED_PARSER_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
