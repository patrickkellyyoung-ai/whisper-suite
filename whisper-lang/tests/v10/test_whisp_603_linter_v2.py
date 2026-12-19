import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.linter_v2 import lint_source_v2


def test_linter_v2():
    src = """
fn main() -> i64 {
    let unused_x = 10
    let a = 1
    let a = 2
    return a
    let dead = 3
}
"""
    warnings = lint_source_v2(src)
    codes = {w.code for w in warnings}
    assert "W0001" in codes  # unused_x
    assert "W0002" in codes  # dead after return
    assert "W0003" in codes  # shadowing a


if __name__ == "__main__":
    test_linter_v2()
    print("WHISP-603_PASS")
