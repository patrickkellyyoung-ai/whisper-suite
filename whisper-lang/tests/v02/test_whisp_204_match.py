"""WHISP-204: pattern matching for the Whisper VM - nested match arms across all pattern kinds.

Independent oracle: CPython's own ``match`` statement. ~25 Whisper patterns are paired with the equivalent
Python pattern and run over hundreds of random nested values each; the winning arm and every binding must
agree. Features Python cannot express (ranges, type-strict literals, exact struct field sets, Ok/Err typing,
guards in Whisper syntax) are covered by explicit tests.

Pass token: ``WHISP-204 PASS`` (printed when run directly).
"""
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm import values as V  # noqa: E402
from whisper_lang.vm.errors import WhisperRuntimeError  # noqa: E402
from whisper_lang.vm.pattern_match import (  # noqa: E402
    Arm, Bind, EnumPat, ErrPat, Guard, ListPat, Literal, NonePat, OkPat, OrPat, PatternError, Range, SomePat,
    StructPat, Wildcard, bound_names, is_irrefutable, match_pattern, match_value, parse_pattern, unreachable_arms,
)


# ====================================================================== python-side mirror for the oracle
@dataclass
class PSome:
    v: object


@dataclass
class PNone:
    pass


@dataclass
class POk:
    v: object


@dataclass
class PErr:
    v: object


@dataclass
class PCircle:
    r: object


@dataclass
class PRect:
    w: object
    h: object


@dataclass
class PRed:
    pass


@dataclass
class PGreen:
    pass


@dataclass
class PPoint:
    x: object
    y: object


def to_py(v):
    if isinstance(v, (V.Int, V.Float, V.Bool)):
        return v.n
    if isinstance(v, V.Str):
        return v.text
    if isinstance(v, V.List):
        return [to_py(i) for i in v.items]
    if isinstance(v, V.Option):
        return PNone() if v.value is None else PSome(to_py(v.value))
    if isinstance(v, V.Result):
        return (POk if v.ok else PErr)(to_py(v.value))
    if isinstance(v, V.Enum):
        cls = {"Circle": PCircle, "Rect": PRect, "Red": PRed, "Green": PGreen}[v.variant]
        return cls(*[to_py(p) for p in v.payload])
    if isinstance(v, V.Struct):
        return PPoint(*[to_py(x) for _, x in v.fields])
    raise AssertionError(v)


def gen_value(rng, depth=0):
    r = rng.random()
    if depth >= 3 or r < 0.30:
        return rng.choice([V.Int(rng.randint(-3, 12)), V.Str(rng.choice(["a", "bb", "c"]))])
    if r < 0.45:
        return V.List(tuple(gen_value(rng, depth + 1) for _ in range(rng.randint(0, 4))))
    if r < 0.58:
        return V.Option(None if rng.random() < 0.3 else gen_value(rng, depth + 1))
    if r < 0.70:
        return V.Result(rng.random() < 0.5, gen_value(rng, depth + 1))
    if r < 0.80:
        return V.Enum("Shape", "Circle", (gen_value(rng, depth + 1),))
    if r < 0.88:
        return V.Enum("Shape", "Rect", (gen_value(rng, depth + 1), gen_value(rng, depth + 1)))
    if r < 0.94:
        return V.Enum("Color", rng.choice(["Red", "Green"]))
    return V.Struct("Point", (("x", gen_value(rng, depth + 1)), ("y", gen_value(rng, depth + 1))))


# (whisper pattern text, equivalent python pattern source)
PAIRS = [
    ("_", "_"),
    ("x", "x"),
    ("0", "0"),
    ("7", "7"),
    ('"a"', '"a"'),
    ("1 | 2 | 3", "1 | 2 | 3"),
    ('"a" | "bb"', '"a" | "bb"'),
    ("[]", "[]"),
    ("[a]", "[a]"),
    ("[a, b]", "[a, b]"),
    ("[first, ..]", "[first, *_]"),
    ("[.., last]", "[*_, last]"),
    ("[a, ..rest, z]", "[a, *rest, z]"),
    ("[[a], b]", "[[a], b]"),
    ("[0, ..tail]", "[0, *tail]"),
    ("Some(x)", "PSome(x)"),
    ("None", "PNone()"),
    ("Some(Some(x))", "PSome(PSome(x))"),
    ("Some([a, ..])", "PSome([a, *_])"),
    ("Some(n @ (1 | 2 | 3))", "PSome((1 | 2 | 3) as n)"),
    ("Ok(x)", "POk(x)"),
    ("Err(e)", "PErr(e)"),
    ("Ok(Some(1 | 2))", "POk(PSome(1 | 2))"),
    ("Err(Some(m))", "PErr(PSome(m))"),
    ("Shape::Circle(r)", "PCircle(r)"),
    ("Circle(0)", "PCircle(0)"),
    ("Rect(w, h)", "PRect(w, h)"),
    ("Rect(w, 0)", "PRect(w, 0)"),
    ("Rect(a, Some(b))", "PRect(a, PSome(b))"),
    ("Red", "PRed()"),
    ("Color::Green", "PGreen()"),
    ("Point { x, y }", "PPoint(x=x, y=y)"),
    ("Point { x: 0, y }", "PPoint(x=0, y=y)"),
    ("Point { x, .. }", "PPoint(x=x)"),
    ("Point { x: Some(a), y: [b, ..] }", "PPoint(x=PSome(a), y=[b, *_])"),
    ("whole @ Some(_)", "PSome() as whole"),
    ("Some(1) | Some(2)", "PSome(1) | PSome(2)"),
    ("[Some(a), Some(b)]", "[PSome(a), PSome(b)]"),
]
# Range patterns have no Python spelling; the oracle uses an equivalent guard.
RANGE_PAIRS = [
    ("n @ 1..5", "int(n) if isinstance(n, int) and 1 <= n < 5"),
    ("n @ 1..=5", "int(n) if isinstance(n, int) and 1 <= n <= 5"),
    ("n @ 10..", "int(n) if isinstance(n, int) and n >= 10"),
    ("n @ ..=0", "int(n) if isinstance(n, int) and n <= 0"),
    ("n @ ..3", "int(n) if isinstance(n, int) and n < 3"),
    ("Some(n @ 2..=4)", "PSome(int(n)) if isinstance(n, int) and 2 <= n <= 4"),
    ("[n @ 0..3, ..]", "[int(n), *_] if isinstance(n, int) and 0 <= n < 3"),
]


def compile_oracle(py_pat):
    guard = ""
    if " if " in py_pat:
        py_pat, guard_expr = py_pat.split(" if ", 1)
        guard = f" if {guard_expr}"
    return py_pat, guard


def make_oracle(py_pat, names):
    """Compile one CPython ``match`` function for the python-side pattern (source is a literal from the tables)."""
    pat, guard = compile_oracle(py_pat)
    binds = "{" + ", ".join(f"{n!r}: {n}" for n in names) + "}"
    src = f"def f(v):\n    match v:\n        case {pat}{guard}:\n            return {binds}\n    return None\n"
    ns = {"PSome": PSome, "PNone": PNone, "POk": POk, "PErr": PErr, "PCircle": PCircle, "PRect": PRect,
          "PRed": PRed, "PGreen": PGreen, "PPoint": PPoint}
    exec(src, ns)
    return ns["f"]


I, F, S, B = V.Int, V.Float, V.Str, V.Bool
HAND = [V.List((V.List((I(1),)), I(2))), V.List((V.List((I(1),)), V.List(()))), V.Result(True, V.Option(I(1))),
        V.Result(True, V.Option(I(2))), V.Result(False, V.Option(I(5))), V.Option(V.Option(I(3))),
        V.Option(I(1)), V.Option(I(2)), V.Option(I(9)),
        V.Enum("Shape", "Circle", (I(0),)), V.Enum("Shape", "Rect", (I(4), I(0))), V.Enum("Shape", "Rect", (I(4), V.Option(I(1)))),
        V.Struct("Point", (("x", I(0)), ("y", S("a")))), V.Struct("Point", (("x", V.Option(I(1))), ("y", V.List((I(7), I(8)))))),
        V.List((V.Option(I(1)), V.Option(S("a")))), V.List((I(0), I(5), I(6))), V.Option(V.List((I(9), I(1)))), I(0), I(7), S("a")]
MUST_HIT_OFTEN = {"0": "0", "7": "7", '"a"': '"a"'}  # patterns whose random hit-rate is naturally small


@pytest.mark.parametrize("wh, py", PAIRS + RANGE_PAIRS, ids=lambda x: x if isinstance(x, str) else "")
def test_matches_cpython_structural_matching_on_random_nested_values(wh, py):
    pattern = parse_pattern(wh)
    names = bound_names(pattern)
    oracle = make_oracle(py, names)
    rng = random.Random(sum(map(ord, wh)))
    hits = 0
    for value in HAND + [gen_value(rng) for _ in range(2500)]:
        env = {}
        got = match_pattern(pattern, value, env)
        want = oracle(to_py(value))
        assert (want is not None) == got, f"{wh!r} on {value.format()}: whisper={got} python={want}"
        if got:
            hits += 1
            assert {k: to_py(v) for k, v in env.items()} == want, f"{wh!r} on {value.format()}"
    assert hits >= 2, f"{wh!r} matched only {hits} times: the oracle would be too weak to trust"


def test_oracle_pairs_actually_exercise_matches_and_misses():
    rng = random.Random(1)
    mixed = 0
    for wh, _ in PAIRS:
        p = parse_pattern(wh)
        n = sum(match_pattern(p, gen_value(rng), {}) for _ in range(1000))
        mixed += 0 < n < 1000
    assert mixed >= 26, mixed


# ====================================================================== literals + ranges (type-strict)
F, B = V.Float, V.Bool


def m(pattern_text, value):
    return match_pattern(parse_pattern(pattern_text), value, {})


def test_literals_are_type_strict():
    assert m("1", I(1)) and not m("1", F(1.0)) and not m("1", B(True)) and not m("1", S("1"))
    assert m("1.0", F(1.0)) and not m("1.0", I(1))
    assert m("true", B(True)) and not m("true", B(False)) and not m("true", I(1))
    assert m('"1"', S("1")) and not m('"1"', I(1))
    assert m("-3", I(-3)) and m("-2.5", F(-2.5)) and not m("-3", I(3))
    assert m('"line\\n"', S("line\n")) and m('"a b"', S("a b"))


def test_range_boundaries_and_types():
    assert [m("1..5", I(x)) for x in (0, 1, 4, 5)] == [False, True, True, False]
    assert [m("1..=5", I(x)) for x in (0, 1, 5, 6)] == [False, True, True, False]
    assert [m("10..", I(x)) for x in (9, 10, 10**9)] == [False, True, True]
    assert [m("..=-1", I(x)) for x in (-2, -1, 0)] == [True, True, False]
    assert [m("..3", I(x)) for x in (2, 3)] == [True, False]
    assert m("0.0..1.0", F(0.0)) and m("0.0..1.0", F(0.999)) and not m("0.0..1.0", F(1.0)) and m("0.0..=1.0", F(1.0))
    assert not m("0.0..1.0", I(0)) and not m("0..1", F(0.0)), "an int range never matches a float and vice versa"
    assert m('"a"..="m"', S("m")) and m('"a"..="m"', S("f")) and not m('"a"..="m"', S("n")) and not m('"a"..="m"', I(1))
    assert not m("1..5", S("3")) and not m("1..5", B(True)) and not m("1..5", V.List(()))
    assert m("5..=5", I(5))


# ====================================================================== structural kinds
def test_option_result_and_their_nesting():
    some, none = V.Option(I(3)), V.Option(None)
    assert m("Some(3)", some) and not m("Some(4)", some) and not m("Some(_)", none) and m("None", none) and not m("None", some)
    assert m("some(x)", some) and m("none", none), "lowercase aliases used by the VM's own formatting"
    ok, err = V.Result(True, I(1)), V.Result(False, S("boom"))
    assert m("Ok(1)", ok) and not m("Ok(_)", err) and m('Err("boom")', err) and not m("Err(_)", ok) and m("error(_)", err)
    assert m("Ok(Some(_))", V.Result(True, some)) and m("Ok(None)", V.Result(True, none)) and not m("Ok(Some(_))", V.Result(True, none))
    assert not m("Some(_)", ok) and not m("Ok(_)", some), "Option and Result are distinct kinds"


def test_enum_payloads_arity_and_type_names():
    circle, rect, red = V.Enum("Shape", "Circle", (F(2.0),)), V.Enum("Shape", "Rect", (I(2), I(3))), V.Enum("Color", "Red")
    assert m("Circle(r)", circle) and m("Shape::Circle(2.0)", circle) and not m("Shape::Circle(3.0)", circle)
    assert not m("Other::Circle(r)", circle), "a type-qualified pattern checks the enum's type name"
    assert m("Circle(r)", V.Enum("Other", "Circle", (I(1),))), "an unqualified pattern matches the variant name only"
    assert m("Rect(w, h)", rect) and not m("Rect(w)", rect) and not m("Rect(w, h, d)", rect) and not m("Rect", rect)
    assert m("Rect(..)", rect) and m("Rect(a, ..)", rect) and m("Rect(.., z)", rect) and m("Rect(a, b, ..)", rect)
    assert not m("Rect(a, b, c, ..)", rect) and m("Circle(..)", circle) and m("Red(..)", red) and not m("Circle(..)", rect)
    env = {}
    assert match_pattern(parse_pattern("Rect(.., last)"), rect, env) and env == {"last": I(3)}
    wide = V.Enum("T", "V", (I(1), I(2), I(3), I(4)))
    env = {}
    assert match_pattern(parse_pattern("V(a, .., d)"), wide, env) and env == {"a": I(1), "d": I(4)}
    assert not m("V(a, b, c, d, e, ..)", wide)
    assert m("Red", red) and m("Color::Red", red) and not m("Red(x)", red) and not m("Circle", circle)
    assert not m("Red", rect) and not m("Rect(a, b)", red)
    env = {}
    assert match_pattern(parse_pattern("Rect(w, h)"), rect, env) and env == {"w": I(2), "h": I(3)}


def test_struct_destructuring_exact_vs_rest():
    p = V.Struct("Point", (("x", I(1)), ("y", I(2))))
    assert m("Point { x, y }", p) and m("Point { y, x }", p), "field order in the pattern is irrelevant"
    assert not m("Point { x }", p), "without `..` every field must be named"
    assert m("Point { x, .. }", p) and m("Point { .. }", p) and m("Point { y: 2, .. }", p) and not m("Point { y: 3, .. }", p)
    assert not m("Point { x, z, .. }", p) and not m("Vec2 { x, y }", p) and not m("Point { x, y }", V.Struct("Vec2", p.fields))
    env = {}
    assert match_pattern(parse_pattern("Point { x: a, y: b }"), p, env) and env == {"a": I(1), "b": I(2)}
    nested = V.Struct("Line", (("from", p), ("to", V.Struct("Point", (("x", I(5)), ("y", I(6)))))))
    env = {}
    assert match_pattern(parse_pattern("Line { from: Point { x, .. }, to: Point { y: ty, .. } }"), nested, env)
    assert env == {"x": I(1), "ty": I(6)}
    assert not m("Point { x, y }", I(1))


def test_list_patterns_rest_positions_and_bindings():
    xs = V.List((I(1), I(2), I(3), I(4)))
    env = {}
    assert match_pattern(parse_pattern("[a, ..mid, z]"), xs, env)
    assert env == {"a": I(1), "mid": V.List((I(2), I(3))), "z": I(4)}
    env = {}
    assert match_pattern(parse_pattern("[a, ..rest, z]"), V.List((I(1), I(2))), env) and env["rest"] == V.List(())
    assert not m("[a, ..rest, z]", V.List((I(1),))), "too short for the fixed parts"
    assert m("[..]", V.List(())) and m("[..]", xs) and not m("[..]", I(1))
    assert m("[1, 2, 3, 4]", xs) and not m("[1, 2, 3]", xs) and m("[1, ..]", xs) and m("[.., 4]", xs) and not m("[.., 3]", xs)
    assert m("[]", V.List(())) and not m("[]", xs) and not m("[a]", V.List(())) and not m("[a]", S("a"))
    assert m("[[a, b], [c]]", V.List((V.List((I(1), I(2))), V.List((I(3),)))))


def test_or_patterns_bindings_and_isolation():
    p = parse_pattern("Ok(n) | Some(n)")
    env = {}
    assert match_pattern(p, V.Result(True, I(5)), env) and env == {"n": I(5)}
    env = {}
    assert match_pattern(p, V.Option(I(6)), env) and env == {"n": I(6)}
    assert not match_pattern(p, V.Option(None), {})
    p2 = parse_pattern("[x, 1] | [x, 2]")
    env = {}
    assert match_pattern(p2, V.List((I(9), I(2))), env) and env == {"x": I(9)}
    assert is_irrefutable(parse_pattern("_ | 1")) and not is_irrefutable(parse_pattern("1 | 2"))


def test_as_patterns():
    env = {}
    assert match_pattern(parse_pattern("all @ [first, ..]"), V.List((I(1), I(2))), env)
    assert env == {"all": V.List((I(1), I(2))), "first": I(1)}
    env = {}
    assert not match_pattern(parse_pattern("n @ 1..5"), I(9), env) and env == {}, "a failed sub-pattern binds nothing"
    env = {}
    assert match_pattern(parse_pattern("n @ (1 | 5..=9)"), I(7), env) and env == {"n": I(7)}


# ====================================================================== arms, guards, errors
def test_first_matching_arm_wins_and_failed_guard_falls_through_without_leaking_bindings():
    seen = []
    arms = [Arm.from_text("Some(x)", "x > 10", lambda e: seen.append(("big", dict(e))) or "big"),
            Arm.from_text("Some(y)", "y < 0 || y == 0", lambda e: "nonpos"),
            Arm.from_text("Some(z)", None, lambda e: sorted(e)),
            Arm.from_text("_", None, lambda e: "other")]
    r = match_value(V.Option(I(50)), arms)
    assert (r.index, r.value, sorted(r.bindings)) == (0, "big", ["x"])
    r = match_value(V.Option(I(0)), arms)
    assert (r.index, r.value, sorted(r.bindings)) == (1, "nonpos", ["y"])
    r = match_value(V.Option(I(5)), arms)
    assert (r.index, r.value, sorted(r.bindings)) == (2, ["z"], ["z"]), "bindings of failed-guard arms never leak"
    assert match_value(V.Option(None), arms).index == 3
    assert match_value(V.Option(I(5)), arms, run_body=False).value is None


def test_guard_language_and_evaluation():
    env = {"a": I(3), "b": I(4), "s": S("hi"), "xs": V.List((I(1), I(2)))}
    cases = {"a < b": True, "a > b": False, "a == 3 && b == 4": True, "a == 3 && b == 5": False, "a == 9 || b == 4": True,
             "!(a == 3)": False, "!(a == 4)": True, "a != b": True, "a + b == 7": True, "a * b > 11 and a * b < 13": True,
             "1 < a < 5": True, "1 < a < 3": False, 's == "hi"': True, "len(xs) == 2": True, "len(s) == 2": True,
             "-a < 0": True, "a % 2 == 1": True, "a // 2 == 1": True, "true": True, "false": False, "not (a < 1)": True}
    for text, want in cases.items():
        assert Guard(text)(env) is want, text
    assert Guard("x == y")({"x": V.List((I(1),)), "y": V.List((I(1),))}) is True, "composite values compare structurally"
    for bad, exc in [("a +", PatternError), ("a.b > 1", PatternError), ("open('f')", PatternError), ("len(a, b)", PatternError),
                     ("[1,2][0] == 1", PatternError), ("lambda: 1", PatternError), ("a if b else c", PatternError)]:
        with pytest.raises(exc):
            Guard(bad)(env)
    with pytest.raises(PatternError, match="unbound"):
        Guard("nope > 1")(env)
    with pytest.raises(PatternError, match="bool"):
        Guard("a + b")(env)
    with pytest.raises(WhisperRuntimeError):
        Guard("a < s")(env)
    with pytest.raises(WhisperRuntimeError, match="division by zero"):
        Guard("a // 0 == 1")(env)
    with pytest.raises(PatternError, match="len"):
        Guard("len(a) == 1")(env)


def test_arm_construction_rejects_unbound_guard_names_and_bad_patterns():
    with pytest.raises(PatternError, match="does not bind"):
        Arm.from_text("Some(x)", "y > 1")
    with pytest.raises(PatternError, match="more than once"):
        Arm.from_text("[a, a]")
    with pytest.raises(PatternError, match="same names"):
        Arm.from_text("Some(a) | None")


def test_no_arm_matching_raises_match_error_with_the_value():
    arms = [Arm.from_text("1"), Arm.from_text("Some(_)")]
    with pytest.raises(WhisperRuntimeError) as ei:
        match_value(S("zzz"), arms)
    assert ei.value.kind == "MatchError" and '"zzz"' in ei.value.message
    with pytest.raises(WhisperRuntimeError):
        match_value(I(1), [])
    with pytest.raises(WhisperRuntimeError):  # a guard that rejects the only matching arm
        match_value(I(1), [Arm.from_text("x", "x > 5")])


def test_unreachable_arm_detection():
    def arms(*specs):
        return [Arm.from_text(p, g) for p, g in specs]

    assert unreachable_arms(arms(("1", None), ("_", None), ("2", None), ("x", None))) == [2, 3]
    assert unreachable_arms(arms(("x", "x > 1"), ("2", None), ("_", None))) == [], "a guarded catch-all does not end the match"
    assert unreachable_arms(arms(("Some(_)", None), ("None", None))) == []
    assert unreachable_arms(arms(("n @ _", None), ("1", None))) == [1]
    assert unreachable_arms(arms(("[..]", None), ("[]", None))) == [1]
    assert unreachable_arms([]) == []


# ====================================================================== parser
@pytest.mark.parametrize("text", [
    "", "(", ")", "Some(", "Some()", "Some(x", "5..5", "5..=4", "1..2.0", '"a"..5', "..", "..=", "[a, .., ..]", "[..a, ..b]",
    "x @", "@ 1", "Point { x y }", "Rect(.., ..)", "Rect(a b)", "a | b", "[a, a]", "1 2", '"unterminated', "Point { x, x }", "Foo::", "Foo::(x)",
    "x @ y @ 1", "Ok(a) | Ok(b)", "Some(x) | Some(x) | None", "1 |", "| 1", "{ x }", "5 ..= 3", "[a,, b]", "Circle(,)", "$x", "1 + 2",
])
def test_malformed_patterns_are_rejected_at_parse_time(text):
    with pytest.raises(PatternError):
        parse_pattern(text)


def test_parser_builds_the_expected_trees():
    assert parse_pattern("_") == Wildcard() and parse_pattern("x") == Bind("x") and parse_pattern("7") == Literal(I(7))
    assert parse_pattern("1..=5") == Range(I(1), I(5), True) and parse_pattern("1..") == Range(I(1), None, False)
    assert parse_pattern("..=5") == Range(None, I(5), True)
    assert parse_pattern("Some(None)") == SomePat(NonePat()) and parse_pattern("Ok(Err(x))") == OkPat(ErrPat(Bind("x")))
    assert parse_pattern("Shape::Rect(w, h)") == EnumPat("Rect", (Bind("w"), Bind("h")), "Shape")
    assert parse_pattern("Red") == EnumPat("Red", (), None)
    assert parse_pattern("Point { x, y: 0, .. }") == StructPat((("x", Bind("x")), ("y", Literal(I(0)))), "Point", True)
    assert parse_pattern("[a, ..r, z]") == ListPat((Bind("a"),), (Bind("z"),), True, "r")
    assert parse_pattern("1 | 2") == OrPat((Literal(I(1)), Literal(I(2))))
    assert parse_pattern("n @ 1..3") == Bind("n", Range(I(1), I(3), False))
    assert parse_pattern("  Some( x )  ") == SomePat(Bind("x"))
    assert parse_pattern("Rect(a, ..)") == EnumPat("Rect", (Bind("a"),), None, True, ())
    assert parse_pattern("Rect(.., z)") == EnumPat("Rect", (), None, True, (Bind("z"),))
    assert parse_pattern("Point { x, }") == parse_pattern("Point { x }") and parse_pattern("[a, b,]") == parse_pattern("[a, b]")
    assert bound_names(parse_pattern("Point { x, y: [a, ..r] }")) == ["x", "a", "r"]


def test_matching_never_mutates_the_value_and_is_deterministic():
    v = V.Result(True, V.Option(V.List((I(1), V.Struct("Point", (("x", I(1)), ("y", I(2))))))))
    before = v.format()
    arms = [Arm.from_text("Ok(Some([1, Point { x, .. }]))", "x == 1"), Arm.from_text("_")]
    results = [match_value(v, arms).index for _ in range(5)]
    assert results == [0] * 5 and v.format() == before


# ====================================================================== the acceptance scenario
def describe(value):
    arms = [
        Arm.from_text("Ok(Some(n @ 1..=9))", "n % 2 == 0", lambda e: f"even digit {e['n'].n}"),
        Arm.from_text("Ok(Some(n @ 1..=9))", None, lambda e: f"odd digit {e['n'].n}"),
        Arm.from_text("Ok(Some(n @ 10..))", None, lambda e: f"large {e['n'].n}"),
        Arm.from_text("Ok(Some(0 | -1))", None, lambda e: "zero-ish"),
        Arm.from_text("Ok(Some(Point { x, y: 0 }))", None, lambda e: f"on x-axis at {e['x'].n}"),
        Arm.from_text("Ok(Some(Shape::Circle(r @ 0.0..=1.0)))", None, lambda e: f"unit circle {e['r'].n}"),
        Arm.from_text("Ok(Some(Shape::Rect(w, h)))", "w == h", lambda e: f"square {e['w'].n}"),
        Arm.from_text("Ok(Some(Shape::Rect(..)))", None, lambda e: "rectangle"),
        Arm.from_text('Ok(Some(["a" | "b", ..rest]))', "len(rest) > 0", lambda e: f"ab list +{len(e['rest'].items)}"),
        Arm.from_text('Ok(Some([.., "end"]))', None, lambda e: "ends with end"),
        Arm.from_text("Ok(Some(_))", None, lambda e: "something else"),
        Arm.from_text("Ok(None)", None, lambda e: "nothing"),
        Arm.from_text('Err("timeout" | "closed")', None, lambda e: "retryable"),
        Arm.from_text("Err(msg)", None, lambda e: f"fatal {e['msg'].text}"),
    ]
    return match_value(value, arms).value


def test_nested_arms_across_all_pattern_kinds():
    ok = lambda x: V.Result(True, V.Option(x))  # noqa: E731
    cases = [
        (ok(I(4)), "even digit 4"), (ok(I(7)), "odd digit 7"), (ok(I(10)), "large 10"), (ok(I(10**6)), "large 1000000"),
        (ok(I(0)), "zero-ish"), (ok(I(-1)), "zero-ish"), (ok(I(-5)), "something else"),
        (ok(V.Struct("Point", (("x", I(3)), ("y", I(0))))), "on x-axis at 3"),
        (ok(V.Struct("Point", (("x", I(3)), ("y", I(1))))), "something else"),
        (ok(V.Enum("Shape", "Circle", (F(0.5),))), "unit circle 0.5"), (ok(V.Enum("Shape", "Circle", (F(1.5),))), "something else"),
        (ok(V.Enum("Shape", "Rect", (I(2), I(2)))), "square 2"), (ok(V.Enum("Shape", "Rect", (I(2), I(3)))), "rectangle"),
        (ok(V.List((S("a"), I(1)))), "ab list +1"), (ok(V.List((S("b"),))), "something else"),
        (ok(V.List((I(1), S("end")))), "ends with end"), (ok(V.List((S("a"), S("end")))), "ab list +1"),
        (V.Result(True, V.Option(None)), "nothing"),
        (V.Result(False, S("timeout")), "retryable"), (V.Result(False, S("closed")), "retryable"),
        (V.Result(False, S("disk full")), "fatal disk full"),
        (ok(S("x")), "something else"),
    ]
    for value, want in cases:
        assert describe(value) == want, (value.format(), describe(value), want)
    with pytest.raises(WhisperRuntimeError, match="MatchError"):
        describe(I(5))


if __name__ == "__main__":
    rc = pytest.main([__file__, "-q", "-p", "no:cacheprovider"])
    if rc == 0:
        print("PASS: patterns of every kind match nested values exactly like CPython's structural matcher, guards fall through cleanly")
        print("WHISP-204 PASS")
    raise SystemExit(rc)
