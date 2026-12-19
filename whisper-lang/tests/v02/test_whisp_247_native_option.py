"""WHISP-247 acceptance: Option<T>, Some/None, `??` and `?.` compile to a REAL native .exe that behaves like the language says.

Generated programs are compiled with rustc into standalone executables and run; their output is compared line by line with a
reference evaluator of Whisper's Option semantics written independently in Python. Static typing errors and injection attempts
are checked at codegen time (no compiler needed).
"""
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_option import (  # noqa: E402
    NativeOptionError, NativeOptionGenerator, RustExpr, compile_and_run, find_rustc, ident, rust_string, rust_type)
from whisper_lang.sema import types as T  # noqa: E402

G = NativeOptionGenerator()
INT, STR, BOOL = T.INT, T.STRING, T.BOOL
ADDRESS = T.StructType("Address", (("city", T.OptionType(STR)), ("zip", STR)))
USER = T.StructType("User", (("name", STR), ("age", T.OptionType(INT)), ("address", T.OptionType(ADDRESS)), ("type", INT)))


# ------------------------------------------------------------------------------------------- reference semantics
def fmt_opt_int(v):
    return "None" if v is None else f"Some({v})"


def fmt_opt_str(v):
    return "None" if v is None else f'Some("{v}")'


def ref_nullish(opt, default):
    """Whisper `opt ?? default` for Option<Int>; `default` is a callable so laziness is observable."""
    return opt if opt is not None else default()


needs_rustc = pytest.mark.skipif(find_rustc() is None, reason="rustc not installed")


# ------------------------------------------------------------------------------------------- the real native program
@pytest.fixture(scope="module")
def native_feature_run(tmp_path_factory):
    some_u1 = G.some(RustExpr("User { name: \"ann\".to_string(), age: Some(30), address: Some(Address { city: Some(\"Oslo\".to_string()), zip: \"0150\".to_string() }), r#type: 1 }", USER))
    some_u2 = G.some(RustExpr("User { name: \"bob\".to_string(), age: None, address: Some(Address { city: None, zip: \"9999\".to_string() }), r#type: 2 }", USER))
    none_u = G.none(USER)
    items = [
        G.struct_declaration(ADDRESS), G.struct_declaration(USER),
        "impl User {\n    pub fn display_name(&self) -> String { format!(\"<{}>\", self.name) }\n"
        "    pub fn next_age(&self) -> Option<i64> { self.age.map(|a| a + 1) }\n}\n",
        "use std::sync::atomic::{AtomicUsize, Ordering};\nstatic CALLS: AtomicUsize = AtomicUsize::new(0);\n"
        "fn side() -> i64 { CALLS.fetch_add(1, Ordering::SeqCst); 100 }\n"
        "fn side_opt() -> Option<i64> { CALLS.fetch_add(1, Ordering::SeqCst); Some(200) }\n"
        "fn hex(s: &str) -> String { s.bytes().map(|b| format!(\"{:02x}\", b)).collect() }\n",
    ]
    side, side_opt = RustExpr("side()", INT), RustExpr("side_opt()", T.OptionType(INT))
    cases = []

    def case(label, expr):
        cases.append((label, expr))

    case("some_default", G.nullish(G.some(G.int_lit(5)), G.int_lit(9)))
    case("none_default", G.nullish(G.none(INT), G.int_lit(9)))
    case("chain", G.nullish(G.nullish(G.none(INT), G.none(INT)), G.int_lit(7)))
    case("keep_option", G.nullish(G.some(G.int_lit(1)), G.none(INT)))
    case("or_else_option", G.nullish(G.none(INT), G.some(G.int_lit(2))))
    case("nested_outer_some", G.nullish(G.some(G.none(INT)), G.some(G.int_lit(5))))      # outer Some wins -> inner None, default unused
    case("age_u1", G.optional_field(some_u1, "age"))
    case("age_u2", G.optional_field(some_u2, "age"))
    case("age_none_user", G.optional_field(none_u, "age"))
    case("name_u1", G.optional_field(some_u1, "name"))
    case("city_u1", G.optional_field(G.optional_field(some_u1, "address"), "city"))
    case("city_u2", G.optional_field(G.optional_field(some_u2, "address"), "city"))
    case("city_none_user", G.optional_field(G.optional_field(none_u, "address"), "city"))
    case("city_or_unknown", G.nullish(G.optional_field(G.optional_field(some_u2, "address"), "city"), G.string_lit("unknown")))
    case("keyword_field", G.optional_field(some_u2, "type"))
    case("method_map", G.optional_call(some_u1, "display_name", [], STR))
    case("method_and_then", G.optional_call(some_u1, "next_age", [], T.OptionType(INT)))
    case("method_and_then_none", G.optional_call(some_u2, "next_age", [], T.OptionType(INT)))
    case("match_some", G.match_option(G.optional_field(some_u1, "age"), "a", RustExpr("(a + 1_i64)", INT), G.int_lit(0)))
    case("match_none", G.match_option(G.optional_field(some_u2, "age"), "a", RustExpr("(a + 1_i64)", INT), G.int_lit(0)))
    case("is_some", G.is_some(G.optional_field(some_u1, "age")))
    case("is_none", G.is_none(G.optional_field(some_u1, "age")))
    case("expect_ok", G.expect(G.optional_field(some_u1, "age"), "age required"))
    tricky = "héllo \"q\" \\ \n\t ✓ \U0001F600"
    case("unicode_roundtrip", RustExpr(f"hex(&{G.nullish(G.some(G.string_lit(tricky)), G.string_lit('x')).code})", STR))

    main = []
    for label, e in cases:
        if isinstance(e.ty, T.OptionType) or e.ty in (INT, BOOL, STR):
            main.append(f'println!("{label}={{:?}}", {e.code});')
    # laziness: the right-hand side must not run when the left is Some
    main += [f'println!("lazy_some={{:?}} calls={{}}", {G.nullish(G.some(G.int_lit(1)), side).code}, CALLS.load(Ordering::SeqCst));',
             f'println!("lazy_none={{:?}} calls={{}}", {G.nullish(G.none(INT), side).code}, CALLS.load(Ordering::SeqCst));',
             f'println!("lazy_some_opt={{:?}} calls={{}}", {G.nullish(G.some(G.int_lit(3)), side_opt).code}, CALLS.load(Ordering::SeqCst));',
             f'println!("lazy_none_opt={{:?}} calls={{}}", {G.nullish(G.none(INT), side_opt).code}, CALLS.load(Ordering::SeqCst));']
    src = G.program(items, main)
    run = compile_and_run(src, tmp_path_factory.mktemp("native_option"), name="feature")
    out = dict(line.split("=", 1) for line in run.stdout.splitlines() if "=" in line)
    return src, run, out


@needs_rustc
def test_generated_program_compiles_to_a_standalone_exe_and_exits_cleanly(native_feature_run):
    src, run, out = native_feature_run
    assert run.exe.exists() and run.exe.suffix == (".exe" if sys.platform == "win32" else "") and run.returncode == 0, run.stderr
    assert len(out) >= 28


@needs_rustc
def test_native_option_values_match_the_whisper_semantics(native_feature_run):
    _, _, out = native_feature_run
    expected = {
        "some_default": "5", "none_default": "9", "chain": "7",
        "keep_option": fmt_opt_int(1), "or_else_option": fmt_opt_int(2), "nested_outer_some": "None",
        "age_u1": fmt_opt_int(30), "age_u2": "None", "age_none_user": "None",
        "name_u1": fmt_opt_str("ann"), "city_u1": fmt_opt_str("Oslo"), "city_u2": "None", "city_none_user": "None",
        "city_or_unknown": '"unknown"', "keyword_field": "Some(2)",
        "method_map": fmt_opt_str("<ann>"), "method_and_then": fmt_opt_int(31), "method_and_then_none": "None",
        "match_some": "31", "match_none": "0", "is_some": "true", "is_none": "false", "expect_ok": "30",
    }
    for label, want in expected.items():
        assert out[label] == want, f"{label}: native printed {out[label]!r}, Whisper semantics say {want!r}"
    tricky = "héllo \"q\" \\ \n\t ✓ \U0001F600"
    assert out["unicode_roundtrip"] == '"' + tricky.encode("utf-8").hex() + '"'          # byte-exact through codegen -> rustc -> exe


@needs_rustc
def test_the_default_of_nullish_is_only_evaluated_when_the_value_is_none(native_feature_run):
    _, _, out = native_feature_run
    assert out["lazy_some"] == "1 calls=0"                 # Some(1) ?? side()   -> side() never ran
    assert out["lazy_none"] == "100 calls=1"               # None ?? side()      -> ran exactly once
    assert out["lazy_some_opt"] == "Some(3) calls=1"       # Some ?? side_opt()  -> not called again
    assert out["lazy_none_opt"] == "Some(200) calls=2"


@needs_rustc
def test_native_exe_agrees_with_a_python_reference_on_random_option_programs(tmp_path):
    rng = random.Random(247)
    cases = []
    lines = []
    for i in range(80):
        lhs = None if rng.random() < 0.5 else rng.randint(-1000, 1000)
        mid = None if rng.random() < 0.5 else rng.randint(-1000, 1000)
        dflt = rng.randint(-1000, 1000)
        left = G.none(INT) if lhs is None else G.some(G.int_lit(lhs))
        middle = G.none(INT) if mid is None else G.some(G.int_lit(mid))
        expr = G.nullish(G.nullish(left, middle), G.int_lit(dflt))                  # (lhs ?? mid) ?? dflt
        opt_expr = G.nullish(left, middle)                                        # lhs ?? mid  : Option
        lines.append(f'println!("v{i}={{}} o{i}={{:?}}", {expr.code}, {opt_expr.code});')
        ref_opt = ref_nullish(lhs, lambda: mid)
        cases.append((i, ref_nullish(ref_opt, lambda: dflt), ref_opt))
    run = compile_and_run(G.program([], lines), tmp_path, name="fuzz")
    got = dict(tok.split("=", 1) for line in run.stdout.splitlines() for tok in line.split(" "))
    assert run.returncode == 0 and len(got) == 160
    for i, value, opt in cases:
        assert got[f"v{i}"] == str(value) and got[f"o{i}"] == fmt_opt_int(opt), i


@needs_rustc
def test_expect_on_none_aborts_the_native_program_with_the_message(tmp_path):
    src = G.program([], [f'println!("before");', f'println!("{{}}", {G.expect(G.none(INT), "age required").code});', 'println!("after");'])
    run = compile_and_run(src, tmp_path, name="abort")          # codegen accepts the program; the abort is runtime behaviour
    assert run.returncode != 0 and "age required" in run.stderr and "before" in run.stdout and "after" not in run.stdout


@needs_rustc
def test_rustc_rejection_is_reported_not_swallowed(tmp_path):
    with pytest.raises(NativeOptionError) as ei:
        compile_and_run("fn main() { let x: i32 = \"not an int\"; }", tmp_path, name="bad")
    assert "rustc rejected" in str(ei.value)


# ------------------------------------------------------------------------------------------- static typing (no compiler)
def test_constructors_are_typed():
    assert G.some(G.int_lit(1)).ty == T.OptionType(INT) and G.some(G.int_lit(1)).code == "Some(({1}_i64))".replace("{1}", "1")
    assert G.none(STR).code == "None::<String>" and G.none(T.OptionType(INT)).code == "None::<Option<i64>>"
    assert G.none(T.ListType(INT)).code == "None::<Vec<i64>>"
    assert G.some(G.some(G.int_lit(1))).ty == T.OptionType(T.OptionType(INT))


def test_nullish_picks_the_right_native_combinator_and_type():
    a = G.nullish(G.none(INT), G.int_lit(1))
    assert a.ty == INT and ".unwrap_or_else(|| " in a.code and ".unwrap_or(" not in a.code        # lazy, never eager
    b = G.nullish(G.none(INT), G.some(G.int_lit(1)))
    assert b.ty == T.OptionType(INT) and ".or_else(|| " in b.code
    n = G.nullish(G.none(T.OptionType(INT)), G.none(INT))                                         # Option<Option<Int>> ?? Option<Int>
    assert n.ty == T.OptionType(INT)


def test_ill_typed_programs_are_codegen_errors_not_rustc_errors():
    bad = [
        lambda: G.nullish(G.some(G.int_lit(1)), G.string_lit("x")),                    # default of the wrong type
        lambda: G.nullish(G.some(G.int_lit(1)), G.some(G.string_lit("x"))),
        lambda: G.nullish(G.int_lit(1), G.int_lit(2)),                                  # ?? on a non-Option
        lambda: G.optional_field(G.some(G.int_lit(1)), "x"),                            # ?. on an Option of a non-struct
        lambda: G.optional_field(RustExpr("u", USER), "name"),                          # ?. on a non-Option
        lambda: G.optional_field(G.none(USER), "nope"),                                 # unknown field
        lambda: G.optional_call(G.none(INT), "m", [], INT),
        lambda: G.match_option(G.int_lit(1), "x", G.int_lit(1), G.int_lit(2)),
        lambda: G.match_option(G.none(INT), "x", G.int_lit(1), G.string_lit("s")),      # arms disagree
        lambda: G.is_some(G.int_lit(1)), lambda: G.expect(G.string_lit("s"), "m"),
        lambda: G.some("not typed"), lambda: G.none("Int"), lambda: G.nullish("a", "b"),
        lambda: G.function("f", [("x", INT)], STR, G.int_lit(1)),                       # body type != declared return
        lambda: G.int_lit(2 ** 63), lambda: G.int_lit(True), lambda: G.float_lit(float("nan")), lambda: G.bool_lit(1), lambda: G.string_lit(5),
        lambda: rust_type(T.MapType(INT, INT)), lambda: rust_type(T.PYOBJECT),
    ]
    for fn in bad:
        with pytest.raises(NativeOptionError):
            fn()


def test_identifiers_cannot_inject_code():
    for evil in ('x"); evil(); //', "a b", "1abc", "", "a-b", "a;", "fn()", "self", "_", "ünï", "a\nb", None, 5):
        with pytest.raises(NativeOptionError):
            ident(evil)
    assert ident("type") == "r#type" and ident("match") == "r#match" and ident("name") == "name"
    with pytest.raises(NativeOptionError):
        G.var("x; evil()", INT)
    with pytest.raises(NativeOptionError):
        G.optional_field(G.none(USER), "age; evil()")           # a hostile field name is never spliced into the program text


def test_string_literals_are_escaped_losslessly():
    assert rust_string('a"b') == '"a\\"b"' and rust_string("a\\b") == '"a\\\\b"' and rust_string("a\nb\tc\r") == '"a\\nb\\tc\\r"'
    assert rust_string("\x00\x1f\x7f") == '"\\u{0}\\u{1f}\\u{7f}"' and rust_string("hé ✓") == '"hé ✓"'
    with pytest.raises(NativeOptionError):
        rust_string("\ud800")
    hostile = '"; std::process::exit(9); let _ = "'
    assert G.string_lit(hostile).code == f'{rust_string(hostile)}.to_string()' and '\\"; std::process' in G.string_lit(hostile).code


def test_generation_is_deterministic_and_declarations_are_correct():
    one = G.nullish(G.optional_field(G.none(USER), "age"), G.int_lit(0)).code
    two = G.nullish(G.optional_field(G.none(USER), "age"), G.int_lit(0)).code
    assert one == two
    decl = G.struct_declaration(USER)
    assert decl.startswith("#[derive(Clone, Debug, PartialEq)]\npub struct User {") and "pub r#type: i64," in decl
    assert "pub age: Option<i64>," in decl and "pub address: Option<Address>," in decl
    fn = G.function("double_or", [("x", T.OptionType(INT))], INT, G.nullish(RustExpr("x", T.OptionType(INT)), G.int_lit(0)))
    assert fn.startswith("pub fn double_or(x: Option<i64>) -> i64 {") and "unwrap_or_else" in fn


if __name__ == "__main__":
    if find_rustc() is None:
        print("WHISP-247 SKIP (rustc not found: nothing was compiled or verified)")
        raise SystemExit(2)
    rc = pytest.main([__file__, "-q"])
    if rc == 0:
        print("PASS: Option/Some/None/??/?. compile to a native .exe whose behaviour matches the reference semantics")
        print("WHISP-247 PASS: native Option")
    raise SystemExit(rc)
