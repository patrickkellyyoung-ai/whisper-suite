import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.test_runner_v2 import discover_wh_tests, run_discovered_tests


def test_runner_v2():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "math_test.wh"
        p.write_text("fun test_add():\n    pass\nfn test_sub():\n    pass\n", encoding="utf-8")

        all_tests = discover_wh_tests(tmp)
        assert [t.name for t in all_tests] == ["test_add", "test_sub"]

        filtered = discover_wh_tests(tmp, name_filter="add")
        assert [t.name for t in filtered] == ["test_add"]

        res = run_discovered_tests(filtered, lambda _t: None)
        assert len(res) == 1 and res[0].passed and res[0].duration_ms >= 0.0


if __name__ == "__main__":
    test_runner_v2()
    print("WHISP-604_PASS")
