"""WHISP-660: clean-room native shipping gate for the Whisper CLI."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PASS_TOKEN = "WHISP-660 PASS"


def run_clean_room_gate() -> None:
    from whisper_lang.codegen.native_compiler import build_native_exe

    workspace = ROOT / "target" / "whisp660_clean_room"
    workspace.mkdir(parents=True, exist_ok=True)
    source = workspace / "entry.wh"
    exe = workspace / ("ship_gate.exe" if os.name == "nt" else "ship_gate")
    source.write_text('fun main():\n    print("WHISP660_NATIVE_DELIVERED")\n', encoding="utf-8")
    try:
        built = build_native_exe(source, exe, release=True)
        assert built.is_file() and built.stat().st_size > 0
        assert not source.with_suffix(".rs").exists(), "compiler leaked Rust source next to artifact"
        environment = {
            "SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"),
            "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
            "PATH": str(workspace),
        }
        for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CARGO_HOME", "RUSTUP_HOME"):
            assert key not in environment
        run = subprocess.run([str(built)], cwd=workspace, env=environment,
                             capture_output=True, text=True, timeout=30, check=False)
        assert run.returncode == 0, run.stderr
        assert run.stdout.strip() == "WHISP660_NATIVE_DELIVERED", run.stdout
        print("  ok native artifact exists and is non-empty")
        print("  ok no compiler source leaked into release directory")
        print("  ok isolated runtime executed without Python or repo PATH")
        print(f"{PASS_TOKEN}: clean-room ship gate passed")
    finally:
        source.unlink(missing_ok=True)
        exe.unlink(missing_ok=True)
        (workspace / "ship_gate.pdb").unlink(missing_ok=True)
        try:
            workspace.rmdir()
        except OSError:
            pass


def main() -> int:
    run_clean_room_gate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
