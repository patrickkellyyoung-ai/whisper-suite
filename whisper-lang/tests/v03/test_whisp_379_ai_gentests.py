import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.ai_gentests import generate_tests_for_file, generate_wh_tests


def test_ai_gentests():
    src = "fn add(a: i64, b: i64) -> i64 { return a + b }\nfn main() { }\n"
    out = generate_wh_tests(src)
    assert "fn test_add() {" in out
    assert "let res = add(1, 1)" in out
    assert "test_main" not in out

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "math.wh"
        p.write_text(src, encoding="utf-8")
        assert "fn test_add()" in generate_tests_for_file(p)


if __name__ == "__main__":
    test_ai_gentests()
    print("WHISP-379_PASS")
