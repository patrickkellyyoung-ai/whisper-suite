import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.rust_bridge import run_fast


def test_rust_bridge_executes_wh_file():
    cli_rs = ROOT / "whisper_core" / "src" / "bin" / "whisper_core_cli.rs"
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "whisper_core_cli.exe"
        subprocess.run(["rustc", str(cli_rs), "-o", str(exe)], capture_output=True, text=True, check=True)

        wh_file = Path(tmp) / "fast.wh"
        wh_file.write_text("fn main() {\n    return 19 + 23\n}\n", encoding="utf-8")
        out = run_fast(wh_file, cli_path=exe)
        assert out == "42"


if __name__ == "__main__":
    test_rust_bridge_executes_wh_file()
    print("WHISP-291_PASS")
