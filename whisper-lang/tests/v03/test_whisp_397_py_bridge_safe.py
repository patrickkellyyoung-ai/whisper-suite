import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.py_bridge_safe import py_try


def test_py_try():
    ok_res = py_try(lambda a, b: a + b, 20, 22)
    assert ok_res["ok"] is True and ok_res["value"] == 42

    err_res = py_try(lambda: 1 // 0)
    assert err_res["ok"] is False and "ZeroDivisionError" in err_res["error"]


if __name__ == "__main__":
    test_py_try()
    print("WHISP-397_PASS")
