"""WHISP2-059-R2: Stage-0 -> Stage-1 bootstrap script tests."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.selfhost.bootstrap_stage1 import (
    BootstrapCompiler,
    bootstrap_whc,
    OP_HALT,
    OP_LOAD,
)


def test_compiler_loads_number():
    """Compiler loads a number literal into a register."""
    compiler = BootstrapCompiler()
    instrs = compiler.compile("r0 = 42\n")
    assert (OP_LOAD, 0, 42) in instrs


def test_compiler_halt():
    """Compiler emits HALT at end of program."""
    compiler = BootstrapCompiler()
    instrs = compiler.compile("r0 = 1\nhalt\n")
    assert (OP_HALT,) in instrs


def test_compiler_halts_implicitly():
    """Compiler adds implicit HALT if missing."""
    compiler = BootstrapCompiler()
    instrs = compiler.compile("r0 = 5\n")
    assert instrs[-1] == (OP_HALT,)


def test_compiler_rejects_invalid_register():
    """Compiler rejects invalid register names."""
    compiler = BootstrapCompiler()
    instrs = compiler.compile("x = 1\n")
    assert len(compiler.errors) > 0


def test_bootstrap_whc_writes_output():
    """bootstrap_whc writes a .whbc file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / "test.wh"
        src.write_text("r0 = 10\nr1 = 20\nhalt\n", encoding="utf-8")
        out = Path(tmpdir) / "test.whbc"

        ok = bootstrap_whc(src, out)
        assert ok, "bootstrap should succeed"
        assert out.exists(), "output file should exist"

        import json
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["magic"] == "WHBC"
        assert data["version"] == 1
        assert len(data["instructions"]) > 0


def test_bootstrap_whc_rejects_missing_input():
    """bootstrap_whc returns False for missing input."""
    ok = bootstrap_whc("/nonexistent/path.wh", "/tmp/out.whbc")
    assert not ok


def test_bootstrap_whc_handles_empty_source():
    """bootstrap_whc handles empty source file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / "empty.wh"
        src.write_text("", encoding="utf-8")
        out = Path(tmpdir) / "empty.whbc"

        ok = bootstrap_whc(src, out)
        assert ok
        assert out.exists()


def main() -> int:
    import pytest
    rc = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if rc == 0:
        print("WHISP2-059-R2_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
