import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.full_checker import FullChecker


def test_full_checker_valid_and_errors():
    checker = FullChecker()

    valid_src = """
fn add(a: i64, b: i64) -> i64 {
    return a + b
}

fn main() -> i64 {
    let x = add(1, 2)
    return x
}
"""
    res_ok = checker.check(valid_src)
    assert res_ok.ok, f"Expected ok, got {res_ok.diagnostics}"

    undef_src = """
fn main() -> i64 {
    return missing_var
}
"""
    res_undef = checker.check(undef_src)
    assert not res_undef.ok
    assert any(d.code == "E0004" for d in res_undef.diagnostics)

    arity_src = """
fn add(a: i64, b: i64) -> i64 {
    return a + b
}
fn main() -> i64 {
    return add(1)
}
"""
    res_arity = checker.check(arity_src)
    assert not res_arity.ok
    assert any(d.code == "E0003" for d in res_arity.diagnostics)

    syntax_src = "fn main() -> i64 { return 1"
    res_syntax = checker.check(syntax_src)
    assert not res_syntax.ok
    assert any(d.code == "E0002" for d in res_syntax.diagnostics)


if __name__ == "__main__":
    test_full_checker_valid_and_errors()
    print("WHISP-202_PASS")
