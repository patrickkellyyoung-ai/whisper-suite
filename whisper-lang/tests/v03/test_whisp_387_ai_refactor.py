import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.ai_refactor import refactor_source


def test_ai_refactor():
    src = "fn foo() -> i64 {\n    return 1\n}\nfn main() -> i64 {\n    return foo()\n}\n"
    out = refactor_source(src, "rename foo to compute")
    assert "fn compute()" in out
    assert "return compute()" in out
    assert "foo" not in out


if __name__ == "__main__":
    test_ai_refactor()
    print("WHISP-387_PASS")
