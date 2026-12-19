"""WHISP2-057-R2: Self-hosted WASM32 binary emitter in `.wh` — pytest tests."""
import sys
import json
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.selfhost.wasm_emit import (
    emit_hello_module,
    verify_wasm_magic,
    WASM_MAGIC,
    main,
)


def test_imports():
    """Test that all imports work."""
    assert emit_hello_module is not None
    assert verify_wasm_magic is not None
    assert main is not None


def test_emit_hello_module():
    """Test that emit_hello_module produces valid WASM."""
    module_bytes = emit_hello_module()
    assert isinstance(module_bytes, bytes)
    assert len(module_bytes) > 0


def test_verify_wasm_magic():
    """Test WASM magic number verification."""
    module_bytes = emit_hello_module()
    valid = verify_wasm_magic(module_bytes)
    assert valid is True


def test_wasm_magic_constant():
    """Test WASM_MAGIC constant value."""
    assert WASM_MAGIC == 0x0061736d


def test_main_runs():
    """Test main() runs without error."""
    import io
    import sys
    from unittest.mock import patch
    with patch.object(sys, "argv", ["wasm_emit"]):
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            main()
            output = sys.stdout.getvalue()
            assert "WASM module emitted and verified successfully" in output
        finally:
            sys.stdout = old_stdout


if __name__ == "__main__":
    """Run all tests directly and print the pass token for runner_cli smoke."""
    import traceback
    tests = [
        test_imports,
        test_emit_hello_module,
        test_verify_wasm_magic,
        test_wasm_magic_constant,
        test_main_runs,
    ]
    failed = []
    for t in tests:
        try:
            t()
            print(f"ok - {t.__name__}")
        except Exception as e:
            failed.append((t.__name__, str(e)))
            print(f"FAIL - {t.__name__}: {e}")
            traceback.print_exc()
    if failed:
        print(f"\n{len(failed)} test(s) failed")
        sys.exit(1)
    print("\nWHISP2-057-R2_OK: all wasm_emit tests passed")
    sys.exit(0)
