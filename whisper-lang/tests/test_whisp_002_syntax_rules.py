"""WHISP-002: Whisper syntax rules - unambiguous precedence and keyword uniqueness.

Precedence is checked three ways that cannot share a bug: (1) hand-written
groupings stated here from first principles (Python/Rust conventions), (2) an
independent shunting-yard evaluator in this file compared against the module's
Pratt-style ``reference_group`` over *every* pair and triple of infix operators
and every prefix/infix/postfix combination, and (3) structural checks on the
binding-power table. Keyword uniqueness is checked against an expected set
written out here, not read back from the module.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang import spec_rules as S  # noqa: E402
from whisper_lang.spec_rules import (  # noqa: E402
    Interp,
    Literal,
    SyntaxRuleError,
    binding_power,
    classify_number,
    compute_indent_events,
    decode_escapes,
    parse_fstring_body,
    reference_group,
    validate_spec,
)

# --- the keyword set, written out independently of the module ---------------------------------------------

EXPECTED_KEYWORDS = {
    "let", "var", "fn", "struct", "enum", "trait", "impl", "type", "const",
    "if", "elif", "else", "match", "for", "in", "while", "loop", "break", "continue", "return",
    "import", "pyimport", "as", "pub", "move", "mut", "async", "await",
    "and", "or", "not", "true", "false", "self", "Self",
}
EXPECTED_RESERVED = {"catch", "defer", "do", "dyn", "extern", "goto", "lambda", "macro", "static", "super",
                     "throw", "try", "typeof", "union", "unsafe", "where", "with", "yield"}


def codes(fn, *args):
    with pytest.raises(SyntaxRuleError) as exc:
        fn(*args)
    return exc.value


# --- keyword uniqueness --------------------------------------------------------------------------------------

def test_keywords_are_exactly_the_specified_set_with_no_duplicates():
    words = S.all_keywords()
    assert len(words) == len(set(words)) == len(EXPECTED_KEYWORDS) == 35
    assert set(words) == EXPECTED_KEYWORDS
    assert set(S.RESERVED_WORDS) == EXPECTED_RESERVED and len(S.RESERVED_WORDS) == len(EXPECTED_RESERVED)


def test_keyword_groups_reserved_words_and_wildcard_are_pairwise_disjoint():
    groups = list(S.KEYWORD_GROUPS.values())
    for a, b in itertools.combinations(groups, 2):
        assert not set(a) & set(b), (a, b)
    assert not set(S.all_keywords()) & set(S.RESERVED_WORDS)
    assert S.WILDCARD not in S.all_keywords() and S.WILDCARD not in S.RESERVED_WORDS
    assert not set(S.PRELUDE_NAMES) & (set(S.all_keywords()) | set(S.RESERVED_WORDS))  # Some/None/Ok/Err are ordinary names


def test_every_keyword_is_a_lowercase_identifier_shaped_word():
    for w in S.all_keywords() + list(S.RESERVED_WORDS):
        assert re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", w) and w.isidentifier()
        assert w == w.lower() or w == "Self"


def test_word_operators_have_precedence_entries_and_are_keywords():
    for w in ("and", "or", "not"):
        assert w in S.WORD_OPERATORS and S.is_keyword(w)
        assert any(r.symbol == w for r in S.OPERATORS)


def test_identifier_rules():
    for ok in ("x", "_x", "x1", "Some", "None", "Option", "résumé", "名前", "snake_case", "CamelCase"):
        assert S.is_identifier(ok), ok
    for bad in ("", "_", "9a", "a-b", "a b", "let", "fn", "Self", "try", "yield", "where", "and", None, 5, b"x"):
        assert not S.is_identifier(bad), bad
    assert S.is_keyword("match") and not S.is_keyword("Match") and S.is_reserved("yield") and not S.is_reserved("match")


# --- precedence: hand-stated groupings -------------------------------------------------------------------------------

GOLDEN = {
    "a + b * c": "(+ a (* b c))",
    "a * b + c": "(+ (* a b) c)",
    "a - b - c": "(- (- a b) c)",
    "a / b / c": "(/ (/ a b) c)",
    "a ** b ** c": "(** a (** b c))",
    "- a ** b": "(- (** a b))",
    "a ** - b": "(** a (- b))",
    "- a + b": "(+ (- a) b)",
    "~ a + b": "(+ (~ a) b)",
    "not a == b": "(not (== a b))",
    "not a and b": "(and (not a) b)",
    "a or b and c": "(or a (and b c))",
    "a and b or c": "(or (and a b) c)",
    "a & b == c": "(== (& a b) c)",
    "a == b & c": "(== a (& b c))",
    "a | b ^ c & d": "(| a (^ b (& c d)))",
    "a << b + c": "(<< a (+ b c))",
    "a + b << c": "(<< (+ a b) c)",
    "a .. b + c": "(.. a (+ b c))",
    "a + b .. c": "(.. (+ a b) c)",
    "a < b and c < d": "(and (< a b) (< c d))",
    "a . b . c": "(. (. a b) c)",
    "x . y ?": "(? (. x y))",
    "- x ?": "(- (? x))",
    "await f ?": "(await (? f))",
    "a - - b": "(- a (- b))",
    "a & & b": "(& a (& b))",
    "a * * b": "(* a (* b))",
    "&mut x . y": "(&mut (. x y))",
    "a // b % c": "(% (// a b) c)",
    "( a + b ) * c": "(* (+ a b) c)",
    "( a < b ) < c": "(< (< a b) c)",
    "a ? ? ": "(? (? a))",
    "a": "a",
}


@pytest.mark.parametrize("source,expected", sorted(GOLDEN.items()))
def test_hand_stated_groupings(source, expected):
    assert reference_group(source.split()) == expected


@pytest.mark.parametrize("source", ["a == b == c", "a < b < c", "a < b == c", "a >= b != c", "a .. b .. c", "a .. b ..= c",
                                    "a ..= b .. c"])
def test_non_associative_chains_are_errors_not_guesses(source):
    assert codes(reference_group, source.split()).code == "E0201"


@pytest.mark.parametrize("source,code", [("a +", "E0202"), ("+ a", "E0202"), ("a b", "E0202"), ("( a", "E0203"),
                                         ("a )", "E0203"), ("", "E0202"), ("a + / b", "E0202"), ("( )", "E0202")])
def test_malformed_expressions_have_stable_error_codes(source, code):
    assert codes(reference_group, source.split()).code == code


# --- precedence: independent shunting-yard oracle, exhaustive ----------------------------------------------------------------

def shunting_yard(tokens):
    """A different algorithm from reference_group (operator stack, no recursion), same table."""
    infix = {r.symbol: r for r in S.OPERATORS if r.kind == "infix"}
    prefix = {r.symbol: r for r in S.OPERATORS if r.kind == "prefix"}
    postfix = {r.symbol for r in S.OPERATORS if r.kind == "postfix"}
    out, stack = [], []          # stack entries: ("(",), ("infix", rule), ("prefix", rule)

    def apply(entry):
        if entry[0] == "infix":
            b, a = out.pop(), out.pop()
            out.append(f"({entry[1].symbol} {a} {b})")
        else:
            out.append(f"({entry[1].symbol} {out.pop()})")

    expect_operand = True
    last_nonassoc_level = None
    for t in tokens:
        if t == "(":
            stack.append(("(",))
            expect_operand = True
        elif t == ")":
            while stack and stack[-1][0] != "(":
                apply(stack.pop())
            assert stack, "unbalanced"
            stack.pop()
            expect_operand = False
            last_nonassoc_level = None
        elif expect_operand and t in prefix:
            stack.append(("prefix", prefix[t]))
        elif not expect_operand and t in postfix:
            plevel = S._rule(t, "postfix").level
            while stack and stack[-1][0] == "infix" and stack[-1][1].level >= plevel:
                apply(stack.pop())                      # `x . y ?` is (x . y) ?: equal-level left-assoc ops close first
            out.append(f"({t} {out.pop()})")
        elif not expect_operand and t in infix:
            r = infix[t]
            while stack and stack[-1][0] in ("infix", "prefix"):
                top = stack[-1][1]
                if top.level > r.level or (top.level == r.level and r.assoc != "right"):
                    if top.assoc == "none" and top.level == r.level and stack[-1][0] == "infix":
                        raise SyntaxRuleError("E0201", "chain")
                    apply(stack.pop())
                else:
                    break
            stack.append(("infix", r))
            expect_operand = True
        elif expect_operand:
            out.append(t)
            expect_operand = False
        else:
            raise SyntaxRuleError("E0202", "unexpected")
    while stack:
        entry = stack.pop()
        assert entry[0] != "(", "unbalanced"
        apply(entry)
    assert len(out) == 1
    return out[0]


def both(tokens):
    """(module result, oracle result) as strings, with errors folded to their code."""
    def run(fn):
        try:
            return fn(tokens)
        except SyntaxRuleError as exc:
            return "ERR:" + exc.code
    return run(reference_group), run(shunting_yard)


INFIX = [r.symbol for r in S.OPERATORS if r.kind == "infix"]
PREFIX = [r.symbol for r in S.OPERATORS if r.kind == "prefix"]
POSTFIX = [r.symbol for r in S.OPERATORS if r.kind == "postfix"]


def test_oracle_agrees_with_the_hand_stated_groupings():
    for source, expected in GOLDEN.items():
        assert shunting_yard(source.split()) == expected, source  # so the oracle itself is trustworthy


def test_every_pair_of_infix_operators_groups_identically_in_both_algorithms():
    assert len(INFIX) == 23
    for a, b in itertools.product(INFIX, repeat=2):
        mine, oracle = both(["x", a, "y", b, "z"])
        assert mine == oracle, (a, b, mine, oracle)
        assert (mine.startswith("ERR:E0201")) == (S._rule(a, "infix").level == S._rule(b, "infix").level
                                                  and S._rule(a, "infix").assoc == "none")


def test_every_triple_of_infix_operators_groups_identically_in_both_algorithms():
    count = 0
    for a, b, c in itertools.product(INFIX, repeat=3):
        mine, oracle = both(["w", a, "x", b, "y", c, "z"])
        assert mine == oracle, (a, b, c, mine, oracle)
        count += 1
    assert count == 23 ** 3


def test_every_prefix_infix_postfix_combination_groups_identically():
    for p, i in itertools.product(PREFIX, INFIX):
        for toks in ([p, "x", i, "y"], ["x", i, p, "y"], [p, "x", i, p, "y"]):
            mine, oracle = both(toks)
            assert mine == oracle, (toks, mine, oracle)
    for p, q, i in itertools.product(PREFIX, PREFIX, INFIX):
        mine, oracle = both([p, q, "x", i, "y"])
        assert mine == oracle, (p, q, i)
    for q, i in itertools.product(POSTFIX, INFIX):
        for toks in (["x", q, i, "y"], ["x", i, "y", q]):
            mine, oracle = both(toks)
            assert mine == oracle, (toks, mine, oracle)
    for p, q in itertools.product(PREFIX, POSTFIX):
        mine, oracle = both([p, "x", q])
        assert mine == oracle == f"({p} ({q} x))"        # a postfix binds tighter than any prefix operator


def test_every_expression_has_exactly_one_grouping():
    """Determinism: a sample of longer mixed expressions groups the same way every time, in both algorithms."""
    import random
    rng = random.Random(2)
    for _ in range(500):
        toks = ["a"]
        for _ in range(rng.randint(1, 6)):
            toks += [rng.choice(INFIX), rng.choice(["b", "c", "d"])]
        first = both(toks)
        assert first == both(toks) and first[0] == first[1], toks


# --- precedence: structure of the table --------------------------------------------------------------------------------------

def test_table_entries_are_unique_and_levels_contiguous():
    keys = [(r.symbol, r.kind) for r in S.OPERATORS]
    assert len(keys) == len(set(keys))
    levels = sorted({r.level for r in S.OPERATORS})
    assert levels == list(range(1, len(levels) + 1)) == list(range(1, 15))


def test_one_associativity_per_level_and_kind():
    seen = {}
    for r in S.OPERATORS:
        seen.setdefault((r.level, r.kind), set()).add(r.assoc)
    assert all(len(v) == 1 for v in seen.values()), seen


def test_binding_powers_are_strictly_ordered_and_consistent_with_associativity():
    for r in S.OPERATORS:
        lbp, rbp = binding_power(r.symbol, r.kind)
        if r.kind == "infix":
            assert (lbp < rbp) == (r.assoc in ("left", "none")) and (lbp > rbp) == (r.assoc == "right"), r
        elif r.kind == "prefix":
            assert lbp is None and rbp == r.level * 10
        else:
            assert rbp is None and lbp == r.level * 10
    # different levels never share a binding power, so no two levels can be confused
    owner = {}
    for r in S.OPERATORS:
        for bp in binding_power(r.symbol, r.kind):
            if bp is not None:
                assert owner.setdefault(bp, r.level) == r.level, (bp, r)


def test_documented_conventions_hold():
    lvl = lambda sym, kind="infix": S._rule(sym, kind).level  # noqa: E731
    assert lvl("or") < lvl("and") < lvl("not", "prefix") < lvl("==") < lvl("|") < lvl("^") < lvl("&") < lvl("<<") \
        < lvl("+") < lvl("*") < lvl("-", "prefix") < lvl("**") < lvl("?", "postfix")
    assert lvl("..") == min(r.level for r in S.OPERATORS)                       # ranges bind loosest
    assert all(S._rule(c, "infix").assoc == "none" for c in ("==", "!=", "<", "<=", ">", ">=", "..", "..="))
    assert S._rule("**", "infix").assoc == "right"
    assert lvl("&") > lvl("==") and lvl("|") > lvl("==")                         # bitwise above comparison (not C)
    assert lvl("await", "prefix") < lvl("(", "call") and lvl("-", "prefix") < lvl("**")


def test_binding_power_values_and_errors():
    assert binding_power("+", "infix") == (100, 101)
    assert binding_power("**", "infix") == (131, 130)
    assert binding_power("==", "infix") == (50, 51)
    assert binding_power("-", "prefix") == (None, 120)
    assert binding_power("-", "infix") == binding_power("+", "infix")
    assert binding_power("?", "postfix") == (140, None)
    assert binding_power("&", "prefix") != binding_power("&", "infix")           # same symbol, position decides
    for bad in (("+", "prefix"), ("nope", "infix"), ("?", "infix")):
        assert codes(binding_power, *bad).code == "E0202"


def test_assignment_is_a_statement_not_an_operator_level():
    assert "=" in S.ASSIGNMENT_OPERATORS and not any(r.symbol == "=" for r in S.OPERATORS)
    assert len(S.ASSIGNMENT_OPERATORS) == len(set(S.ASSIGNMENT_OPERATORS))
    assert codes(reference_group, "a = b".split()).code == "E0202"


# --- the validator: it accepts the spec and catches each kind of ambiguity -----------------------------------------------------

def spec_copy():
    return json.loads(json.dumps(S.rules_as_dict()))


def test_the_real_spec_validates_clean():
    assert validate_spec() == [] and validate_spec(spec_copy()) == []


@pytest.mark.parametrize("name,mutate,expected", [
    ("duplicate keyword", lambda s: s["keywords"]["control"].append("let"), "more than once"),
    ("keyword also reserved", lambda s: s["reserved"].append("match"), "both a keyword and reserved"),
    ("uppercase keyword", lambda s: s["keywords"]["literal"].append("TRUE"), "must be lowercase"),
    ("non-identifier keyword", lambda s: s["keywords"]["control"].append("do-it"), "not a valid word"),
    ("wildcard as keyword", lambda s: s["keywords"]["control"].append("_"), "not a valid word"),
    ("prelude name made a keyword", lambda s: s["keywords"]["control"].append("Some"), "prelude name"),
    ("word operator without precedence", lambda s: s["operators"].remove(
        next(o for o in s["operators"] if o["symbol"] == "and")), "no precedence entry"),
    ("duplicate operator", lambda s: s["operators"].append(copy.deepcopy(s["operators"][0])), "more than once"),
    ("mixed associativity at a level", lambda s: next(o for o in s["operators"] if o["symbol"] == "-" and o["kind"] == "infix")
        .update(assoc="right"), "mixes associativities"),
    ("invalid associativity", lambda s: s["operators"][0].update(assoc="sideways"), "invalid associativity"),
    ("right-assoc with left binding power", lambda s: next(o for o in s["operators"] if o["symbol"] == "**")
        .update(binding_power=[130, 131]), "left > right"),
    ("left-assoc with right binding power", lambda s: next(o for o in s["operators"] if o["symbol"] == "+")
        .update(binding_power=[101, 100]), "left < right"),
    ("equal binding powers", lambda s: next(o for o in s["operators"] if o["symbol"] == "*")
        .update(binding_power=[110, 110]), "distinct"),
    ("prefix with a left binding power", lambda s: next(o for o in s["operators"] if o["kind"] == "prefix")
        .update(binding_power=[5, 120]), "only a right binding power"),
    ("level gap", lambda s: [o.update(level=99) for o in s["operators"] if o["level"] == 14], "not contiguous"),
    ("tabs allowed", lambda s: s["indentation"].update(tabs_allowed=True), "tabs in indentation"),
    ("zero indent unit", lambda s: s["indentation"].update(unit_spaces=0), "positive integer"),
    ("multi-char escape key", lambda s: s["strings"]["escapes"].update({"nn": "x"}), "single characters"),
    ("malformed error code", lambda s: s["error_codes"].update({"X1": "bad"}), "not of the form"),
])
def test_validator_catches_each_ambiguity(name, mutate, expected):
    spec = spec_copy()
    mutate(spec)
    problems = validate_spec(spec)
    assert any(expected in p for p in problems), (name, problems)


# --- indentation -----------------------------------------------------------------------------------------------------------------

def events(src):
    return [(e.line, e.kind, e.depth) for e in compute_indent_events(src)]


def test_blocks_indent_dedent_and_same_at_the_right_lines():
    src = "fn main():\n    let x = 1\n    if x:\n        print(x)\n    print(2)\nprint(3)\n"
    assert events(src) == [(1, "SAME", 0), (2, "INDENT", 1), (3, "SAME", 1), (4, "INDENT", 2), (5, "DEDENT", 1),
                           (6, "DEDENT", 0)]


def test_multi_level_dedent_and_blank_or_comment_lines_are_ignored():
    src = "a:\n    b:\n        c\n\n    # comment\n\n  # oddly indented comment is ignored too\nd\n"
    assert events(src) == [(1, "SAME", 0), (2, "INDENT", 1), (3, "INDENT", 2), (8, "DEDENT", 0)]


def test_tabs_are_an_error_with_a_precise_position():
    for src, line, col in (("if x:\n\ty\n", 2, 1), ("if x:\n    \ty\n", 2, 5)):
        e = codes(compute_indent_events, src)
        assert (e.code, e.line, e.col) == ("E0101", line, col)
    assert events("x = 1\t# a tab later in the line is fine\n") == [(1, "SAME", 0)]


def test_indentation_must_be_a_multiple_of_four():
    for n in (1, 2, 3, 5):
        assert codes(compute_indent_events, "a:\n" + " " * n + "b\n").code == "E0103"


def test_unexpected_indent_and_missing_or_overlong_blocks():
    assert codes(compute_indent_events, "a\n    b\n").code == "E0104"                  # indent without a block opener
    assert codes(compute_indent_events, "a:\nb\n").code == "E0105"                     # opener but no body
    assert codes(compute_indent_events, "a:\n        b\n").code == "E0105"             # body indented two levels
    assert codes(compute_indent_events, "a:\n").code == "E0105"                        # opener at end of file
    assert codes(compute_indent_events, "a:\n    b\n        c\n").code == "E0104"       # indent after a non-opener


def test_one_line_blocks_comments_and_strings_do_not_open_blocks():
    assert events("if x: y\nz\n") == [(1, "SAME", 0), (2, "SAME", 0)]                  # `if x: y` has its body inline
    assert events('s = "a:"\nt = 1\n') == [(1, "SAME", 0), (2, "SAME", 0)]               # a colon inside a string
    assert events("d = {1: 2}\nu = 3\n") == [(1, "SAME", 0), (2, "SAME", 0)]
    assert events("if x:  # comment ends the line\n    y\n") == [(1, "SAME", 0), (2, "INDENT", 1)]
    assert events("x = 1  # not a block:\ny = 2\n") == [(1, "SAME", 0), (2, "SAME", 0)]


def test_continuation_lines_ignore_indentation():
    bracket = "total = add(\n  1,\n         2,\n)\nnext = 3\n"
    assert events(bracket) == [(1, "SAME", 0), (5, "SAME", 0)]
    backslash = "x = 1 + \\\n      2\ny = 3\n"
    assert events(backslash) == [(1, "SAME", 0), (3, "SAME", 0)]
    triple = 'doc = """first\n   weird\n\tindent with a tab\n"""\nafter = 1\n'
    assert events(triple) == [(1, "SAME", 0), (5, "SAME", 0)]
    assert events('s = "(" + "["\nt = 1\n') == [(1, "SAME", 0), (2, "SAME", 0)]         # brackets in strings do not continue


def test_maximum_depth_is_enforced():
    deep = "".join("    " * i + "a:\n" for i in range(S.MAX_INDENT_DEPTH + 1)) + "    " * (S.MAX_INDENT_DEPTH + 1) + "x\n"
    assert codes(compute_indent_events, deep).code == "E0102"
    ok = "".join("    " * i + "a:\n" for i in range(S.MAX_INDENT_DEPTH)) + "    " * S.MAX_INDENT_DEPTH + "x\n"
    assert len(compute_indent_events(ok)) == S.MAX_INDENT_DEPTH + 1


def test_empty_and_trivial_sources():
    assert events("") == [] and events("\n\n# only a comment\n") == [] and events("x\n") == [(1, "SAME", 0)]
    assert events("a:\r\n    b\r\n") == [(1, "SAME", 0), (2, "INDENT", 1)]               # CRLF line endings


# --- strings -----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("body,expected", [
    ("hello", [Literal("hello")]),
    ("", []),
    ("{x}", [Interp("x")]),
    ("a{x}b", [Literal("a"), Interp("x"), Literal("b")]),
    ("{ x + 1 }", [Interp("x + 1")]),
    ("{x:>8.2}", [Interp("x", ">8.2")]),
    ("{t:%H:%M}", [Interp("t", "%H:%M")]),
    ("{a[1:2]}", [Interp("a[1:2]")]),
    ('{d["key"]}', [Interp('d["key"]')]),
    ('{ "}" }', [Interp('"}"')]),
    ("{f(a, b)}", [Interp("f(a, b)")]),
    ("{{}}", [Literal("{}")]),
    ("{{{x}}}", [Literal("{"), Interp("x"), Literal("}")]),
    ("a\\n{x}\\t", [Literal("a\n"), Interp("x"), Literal("\t")]),
    ("\\u{1F600}\\x41\\0", [Literal("\U0001F600A\0")]),
    ("{x}{y}", [Interp("x"), Interp("y")]),
    ("{ {1: 2}[1] }", [Interp("{1: 2}[1]")]),
])
def test_interpolated_string_grammar(body, expected):
    assert parse_fstring_body(body) == expected


@pytest.mark.parametrize("body,code", [
    ("{x", "E0301"), ("x {", "E0301"), ("{f(a}", "E0301"), ("}", "E0302"), ("a } b", "E0302"), ("{}", "E0303"),
    ("{ }", "E0303"), ("{:>4}", "E0303"), ("{x:{y}}", "E0307"), ("{x:a}b}", "E0302"), ('{ "abc }', "E0306"),
    ("\\q", "E0304"), ("\\xZZ", "E0304"), ("\\x4", "E0304"), ("\\u{110000}", "E0304"), ("\\u{D800}", "E0304"),
    ("\\u{}", "E0304"), ("\\u0041", "E0304"), ("abc\\", "E0304"), ("\\{", "E0304"),
])
def test_interpolated_string_errors_have_stable_codes(body, code):
    assert codes(parse_fstring_body, body).code == code


def test_plain_string_escapes_and_the_string_form_table():
    assert decode_escapes(r"a\nb\t\"q\"\\ \x7e \u{e9}") == 'a\nb\t"q"\\ ~ é'
    assert codes(decode_escapes, r"\z").code == "E0304"
    forms = {f["name"]: f for f in S.STRING_FORMS}
    assert len(forms) == len(S.STRING_FORMS) == 6
    assert forms["interpolated"]["interpolation"] and not forms["plain"]["interpolation"]
    assert not forms["raw"]["escapes"] and forms["raw_multiline"]["multiline"] and not forms["raw"]["multiline"]
    prefixes = {(f["prefix"], f["delimiter"]) for f in S.STRING_FORMS}
    assert len(prefixes) == 6                                    # no two string forms share a spelling: lexing is unambiguous
    assert set(S.SIMPLE_ESCAPES) == {"n", "t", "r", "0", "\\", '"'}


@pytest.mark.parametrize("text,kind", [
    ("0", "int"), ("7", "int"), ("1_000", "int"), ("0xFF", "int"), ("0b1010_1", "int"), ("0o17", "int"),
    ("0xdead_beef", "int"), ("1.5", "float"), ("0.25", "float"), ("1_0.5e-3", "float"), ("2e10", "float"),
    ("1E+5", "float"), ("10", "int"),
    ("01", None), ("1__0", None), ("_1", None), ("1_", None), ("0x", None), ("0b2", None), ("0o8", None),
    ("1e", None), ("1.", None), (".5", None), ("1.e5", None), ("00.5", None), ("", None), ("abc", None), ("1.5.2", None),
])
def test_numeric_literal_forms(text, kind):
    assert classify_number(text) == kind


# --- the spec as data ----------------------------------------------------------------------------------------------------------------

def test_the_spec_exports_as_stable_canonical_json():
    d = S.rules_as_dict()
    assert json.loads(S.rules_json()) == d
    assert S.rules_json() == S.rules_json() and S.spec_hash() == S.spec_hash()
    assert re.fullmatch(r"[0-9a-f]{64}", S.spec_hash())
    assert S.spec_hash() == hashlib.sha256(S.rules_json().encode("utf-8")).hexdigest()
    assert d["spec_version"] == "0.1" and d["file_extension"] == ".wh"
    assert [o["binding_power"] for o in d["operators"]] == [list(binding_power(r.symbol, r.kind)) for r in S.OPERATORS]


def test_any_change_to_any_rule_changes_the_hash():
    def h(spec):
        return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()

    base = h(S.rules_as_dict())
    assert base == S.spec_hash()
    for mutate in (lambda s: s["keywords"]["control"].append("goto"), lambda s: s["reserved"].pop(),
                   lambda s: s["operators"][0].update(level=2), lambda s: s["indentation"].update(unit_spaces=2),
                   lambda s: s["strings"]["escapes"].update({"a": "\a"}), lambda s: s["error_codes"].update({"E9999": "x"})):
        spec = spec_copy()
        mutate(spec)
        assert h(spec) != base


def test_module_self_check_passes():
    assert S.main() == 0


if __name__ == "__main__":
    # The sealed runner executes a test *file* as `python file.py -v`, which is not pytest; this makes that
    # command run every test above instead of collecting nothing and passing vacuously.
    raise SystemExit(pytest.main([__file__, "-p", "no:cacheprovider", *sys.argv[1:]]))
