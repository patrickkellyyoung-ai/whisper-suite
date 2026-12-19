import subprocess
import tempfile
from pathlib import Path


def test_whisper_core_disasm():
    rs_file = Path(__file__).resolve().parent.parent.parent / "whisper_core" / "src" / "disasm.rs"
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "disasm_test.exe"
        subprocess.run(
            ["rustc", "--test", str(rs_file), "-o", str(exe)],
            capture_output=True,
            text=True,
            check=True,
        )
        proc = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        assert "1 passed; 0 failed" in proc.stdout


if __name__ == "__main__":
    test_whisper_core_disasm()
    print("WHISP-279_PASS")
