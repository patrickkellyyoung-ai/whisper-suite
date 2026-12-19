"""ATLAS3-091-R2 tests: GBNF grammar parser and matcher (real assertions, no stubs)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.native.text.gbnf_grammar import Grammar, GrammarError  # noqa: E402

PASS_TOKEN = "GBNF GRAMMAR PARSER PASS"


def g(text):
    return Grammar.parse(text)


def test_literal_and_alternation():
    gr = g('root ::= "yes" | "no"')
    assert gr.fullmatch("yes")
    assert gr.fullmatch("no")
    assert not gr.fullmatch("maybe")
    assert not gr.fullmatch("yesno")
    assert not gr.fullmatch("")


def test_char_class_range_and_negation():
    digits = g("root ::= [0-9]+")
    assert digits.fullmatch("0042")
    assert not digits.fullmatch("4a2")
    assert not digits.fullmatch("")
    not_quote = g('root ::= "\\"" [^"]* "\\""')
    assert not_quote.fullmatch('"hello world"')
    assert not not_quote.fullmatch('"bad"quote"')


def test_repetition_bounds():
    gr = g('root ::= "a"{2,3}')
    assert not gr.fullmatch("a")
    assert gr.fullmatch("aa")
    assert gr.fullmatch("aaa")
    assert not gr.fullmatch("aaaa")
    exact = g('root ::= "ab"{2}')
    assert exact.fullmatch("abab")
    assert not exact.fullmatch("ab")
    open_ended = g('root ::= "x"{1,}')
    assert open_ended.fullmatch("x" * 50)
    assert not open_ended.fullmatch("")


def test_optional_and_star():
    gr = g('root ::= "-"? [0-9]* "." [0-9]+')
    assert gr.fullmatch("3.14")
    assert gr.fullmatch("-.5")
    assert gr.fullmatch(".0")
    assert not gr.fullmatch("3.")
    assert not gr.fullmatch("--1.0")


def test_rule_references_and_nesting():
    text = """
    root ::= value
    value ::= "[" items? "]"
    items ::= item ("," item)*
    item ::= [a-z]+
    """
    gr = g(text)
    assert gr.fullmatch("[]")
    assert gr.fullmatch("[abc]")
    assert gr.fullmatch("[a,bc,d]")
    assert not gr.fullmatch("[a,]")
    assert not gr.fullmatch("[a b]")


def test_recursive_json_like_nesting():
    text = r"""
    root ::= arr
    arr ::= "[" (val ("," val)*)? "]"
    val ::= [0-9]+ | arr
    """
    gr = g(text)
    assert gr.fullmatch("[]")
    assert gr.fullmatch("[1,[2,[3]],4]")
    assert not gr.fullmatch("[1,[2,]")
    assert not gr.fullmatch("[1 2]")


def test_escapes_and_comments():
    text = r'''
    root ::= line  # trailing comment with "quotes" and [brackets]
    line ::= "a\tb\n" [\x41-\x43]  # \u0041 hex classes
    '''
    gr = g(text)
    assert gr.fullmatch("a\tb\nB")
    assert not gr.fullmatch("a\tb\nD")


def test_multiline_rule_continuation():
    text = """
    root ::= "a"
       | "b"
       | "c"
    """
    gr = g(text)
    assert all(gr.fullmatch(c) for c in "abc")
    assert not gr.fullmatch("d")


def test_empty_and_ambiguous_inputs_terminate():
    gr = g('root ::= ("a" | "")* "b"')
    assert gr.fullmatch("b")
    assert gr.fullmatch("aaab")
    assert not gr.fullmatch("aaa")


def test_json_object_grammar_accepts_real_json():
    text = r'''
    root   ::= object
    object ::= "{" ws (pair (ws "," ws pair)*)? ws "}"
    pair   ::= string ws ":" ws value
    value  ::= string | number | "true" | "false" | "null" | object | array
    array  ::= "[" ws (value (ws "," ws value)*)? ws "]"
    string ::= "\"" [^"\\]* "\""
    number ::= "-"? [0-9]+ ("." [0-9]+)?
    ws     ::= [ \t\n]*
    '''
    gr = g(text)
    doc = {"name": "atlas", "n": [1, -2, 3.5], "ok": True, "nested": {"x": None}}
    assert gr.fullmatch(json.dumps(doc, separators=(",", ":")))
    assert gr.fullmatch(json.dumps(doc, indent=2))
    assert not gr.fullmatch('{"a" 1}')
    assert not gr.fullmatch('{"a":1,}')


def test_errors_are_reported():
    for bad, needle in [
        ('root ::= "unterminated', "unterminated"),
        ("root ::= [z-a]", "out of order"),
        ("root ::= (a", "missing ')'"),
        ("root ::= a{3,1}", "max below min"),
        ("root ::= missing", "undefined rule"),
        ('other ::= "x"', "no 'root'"),
        ('root ::= "a" "b" ::=', "unexpected character ':'"),
        ('root ::= "\\q"', "unknown escape"),
        ('root ::= [] ', "empty"),
    ]:
        try:
            Grammar.parse(bad)
        except GrammarError as exc:
            assert needle in str(exc), (bad, str(exc))
        else:
            raise AssertionError(f"expected GrammarError for {bad!r}")


def test_left_recursion_is_rejected_not_looped():
    gr = g('root ::= root "a" | "a"')
    try:
        gr.fullmatch("aaa")
    except GrammarError as exc:
        assert "left recursion" in str(exc)
    else:
        raise AssertionError("left recursion should raise GrammarError")


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"ok   {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"ERR  {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    if failed:
        return 1
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    sys.exit(main())
