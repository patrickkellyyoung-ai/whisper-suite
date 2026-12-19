import subprocess
import tempfile
from pathlib import Path


def test_whisper_core_value():
    val_rs = Path(__file__).resolve().parent.parent.parent / "whisper_core" / "src" / "value.rs"
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "value_test.exe"
        subprocess.run(
            ["rustc", "--test", str(val_rs), "-o", str(exe)],
            capture_output=True,
            text=True,
            check=True,
        )
        proc = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        assert "1 passed; 0 failed" in proc.stdout


if __name__ == "__main__":
    test_whisper_core_value()
    print("WHISP-274_PASS")
