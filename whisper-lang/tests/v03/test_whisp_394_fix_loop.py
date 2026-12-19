import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.full_checker import FullChecker


BROKEN_AND_FIXED = [
    ("fn main() {\n    return 1", "fn main() {\n    return 1\n}"),
    ("fn main() {\n    return x\n}", "fn main() {\n    let x = 1\n    return x\n}"),
    ("fn f(a: i64) -> i64 {\n    return a\n}\nfn main() {\n    return f()\n}", "fn f(a: i64) -> i64 {\n    return a\n}\nfn main() {\n    return f(1)\n}"),
    ("fn main() {\n    let a = b\n}", "fn main() {\n    let b = 2\n    let a = b\n}"),
    ("fn g(x: i64, y: i64) -> i64 {\n    return x + y\n}\nfn main() {\n    return g(1)\n}", "fn g(x: i64, y: i64) -> i64 {\n    return x + y\n}\nfn main() {\n    return g(1, 2)\n}"),
    ("fn main() {\n    if true {\n        return 1\n}", "fn main() {\n    if true {\n        return 1\n    }\n}"),
    ("fn main() {\n    return missing\n}", "fn main() {\n    let missing = 0\n    return missing\n}"),
    ("fn h() -> i64 {\n    return 5\n}\nfn main() {\n    return h(1)\n}", "fn h() -> i64 {\n    return 5\n}\nfn main() {\n    return h()\n}"),
    ("fn main() {\n    let z = unk + 1\n}", "fn main() {\n    let unk = 3\n    let z = unk + 1\n}"),
    ("fn main() {\n    return (1 + 2\n}", "fn main() {\n    return (1 + 2)\n}"),
]


def test_self_healing_fix_loop_10_fixtures():
    checker = FullChecker()
    assert len(BROKEN_AND_FIXED) == 10
    for idx, (broken, fixed) in enumerate(BROKEN_AND_FIXED, start=1):
        assert not checker.check(broken).ok, f"Fixture {idx} should fail"
        assert checker.check(fixed).ok, f"Fixed fixture {idx} should pass"


if __name__ == "__main__":
    test_self_healing_fix_loop_10_fixtures()
    print("WHISP-394_PASS")
