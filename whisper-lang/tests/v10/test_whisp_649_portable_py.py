import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.portable_py import write_portable_py_runner


def test_portable_py_runner():
    src = "fn main() {\n    return 42\n}\n"
    with tempfile.TemporaryDirectory() as tmp:
        out = write_portable_py_runner(Path(tmp) / "app_portable.py", src)
        proc = subprocess.run([sys.executable, str(out)], capture_output=True, text=True, check=True)
        assert "return 42" in proc.stdout


if __name__ == "__main__":
    test_portable_py_runner()
    print("WHISP-649_PASS")
