"""WHISP-596: Executable test for examples/auto_backup.wh (backup + SHA-256 verify)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.interpreter import run_source

PROGRAM = (ROOT / "examples" / "auto_backup.wh").read_text(encoding="utf-8")


def test_demo_main_backs_up_two_files():
    assert run_source(PROGRAM) == 2


def test_backup_then_verify_clean_then_detects_tamper_and_missing():
    base = Path(tempfile.mkdtemp())
    src = base / "src"
    dst = base / "dst"
    (src / "docs").mkdir(parents=True)
    (src / "a.txt").write_text("one", encoding="utf-8")
    (src / "docs" / "b.txt").write_text("two", encoding="utf-8")
    src_s, dst_s = str(src).replace("\\", "/"), str(dst).replace("\\", "/")
    driver = (
        f'fn drive():\n'
        f'    let n = backup("{src_s}", "{dst_s}")\n'
        f'    return n\n'
        f'fn check():\n'
        f'    return verify("{dst_s}")\n'
    )
    assert run_source(PROGRAM + "\n" + driver, entry="drive") == 2
    assert run_source(PROGRAM + "\n" + driver, entry="check") == []
    (dst / "a.txt").write_text("changed", encoding="utf-8")
    assert run_source(PROGRAM + "\n" + driver, entry="check") == ["a.txt"]
    (dst / "docs" / "b.txt").unlink()
    assert run_source(PROGRAM + "\n" + driver, entry="check") == ["a.txt", "docs/b.txt"]


def test_manifest_matches_sha256_of_files():
    import hashlib
    import json

    base = Path(tempfile.mkdtemp())
    src = base / "src"
    dst = base / "dst"
    src.mkdir()
    (src / "x.bin").write_bytes(b"\x00\x01abc")
    src_s, dst_s = str(src).replace("\\", "/"), str(dst).replace("\\", "/")
    driver = f'fn drive():\n    return backup("{src_s}", "{dst_s}")\n'
    assert run_source(PROGRAM + "\n" + driver, entry="drive") == 1
    manifest = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == {"x.bin": hashlib.sha256(b"\x00\x01abc").hexdigest()}


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"WHISP-596 auto_backup: PASS {len(tests)}/{len(tests)} tests")
