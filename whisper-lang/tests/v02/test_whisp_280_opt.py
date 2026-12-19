import subprocess
import tempfile
from pathlib import Path


def test_whisper_core_opt():
    rs_file = Path(__file__).resolve().parent.parent.parent / "whisper_core" / "src" / "opt.rs"
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "opt_test.exe"
        subprocess.run(
            ["rustc", "--test", str(rs_file), "-o", str(exe)],
            capture_output=True,
            text=True,
            check=True,
        )
        proc = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        assert "1 passed; 0 failed" in proc.stdout


if __name__ == "__main__":
    test_whisper_core_opt()
    print("WHISP-280_PASS")
