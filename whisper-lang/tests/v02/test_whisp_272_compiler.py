import subprocess
from pathlib import Path


def test_whisper_core_compiler():
    core_dir = Path(__file__).resolve().parent.parent.parent / "whisper_core"
    proc = subprocess.run(
        ["cargo", "test", "compiler"],
        cwd=str(core_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "2 passed; 0 failed" in proc.stdout


if __name__ == "__main__":
    test_whisper_core_compiler()
    print("WHISP-272_PASS")
