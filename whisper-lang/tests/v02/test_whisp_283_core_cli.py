import subprocess
import tempfile
from pathlib import Path


def test_whisper_core_cli_binary():
    cli_rs = (
        Path(__file__).resolve().parent.parent.parent
        / "whisper_core"
        / "src"
        / "bin"
        / "whisper_core_cli.rs"
    )
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "whisper_core_cli.exe"
        subprocess.run(
            ["rustc", str(cli_rs), "-o", str(exe)],
            capture_output=True,
            text=True,
            check=True,
        )
        ver = subprocess.run([str(exe), "--version"], capture_output=True, text=True, check=True)
        assert "whisper-core 0.2.0" in ver.stdout

        wh_file = Path(tmp) / "main.wh"
        wh_file.write_text("fn main() {\n    return 20 + 22\n}\n", encoding="utf-8")
        run = subprocess.run([str(exe), "run", str(wh_file)], capture_output=True, text=True, check=True)
        assert run.stdout.strip() == "42"


if __name__ == "__main__":
    test_whisper_core_cli_binary()
    print("WHISP-283_PASS")
