"""WHISP-655: prove a native Whisper executable runs without Python/repository PATH."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PASS_TOKEN = "WHISP-655 PASS"


def test_standalone_native_program_runs_in_clean_environment() -> None:
    from whisper_lang.codegen.native_compiler import build_native_exe

    workspace = Path(os.environ.get("TEMP", os.environ.get("TMP", "C:/Users/Kelly/AppData/Local/Temp"))) / "whisp655_clean_room"
    workspace.mkdir(parents=True, exist_ok=True)
    source = workspace / "standalone.wh"
    executable = workspace / ("standalone.exe" if os.name == "nt" else "standalone")
    source.write_text(
        'fun main():\n    print("CLEAN_ROOM_NATIVE_OK")\n', encoding="utf-8"
    )
    try:
        built = build_native_exe(source, executable, release=True)
        assert built.is_file() and built.stat().st_size > 0
        clean_env = {
            "SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"),
            "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
            "PATH": str(workspace),
        }
        # Remove interpreter and repository discovery variables by constructing a
        # minimal environment instead of copying the current process environment.
        run = subprocess.run([str(built)], cwd=workspace, env=clean_env,
                             capture_output=True, text=True, timeout=30, check=False)
        assert run.returncode == 0, run.stderr
        assert run.stdout.strip() == "CLEAN_ROOM_NATIVE_OK", run.stdout
        assert "PYTHONPATH" not in clean_env
        print(f"{PASS_TOKEN}: native executable ran with isolated PATH")
    finally:
        source.unlink(missing_ok=True)
        executable.unlink(missing_ok=True)
        (workspace / "standalone.pdb").unlink(missing_ok=True)
        try:
            workspace.rmdir()
        except OSError:
            pass


def main() -> int:
    test_standalone_native_program_runs_in_clean_environment()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
