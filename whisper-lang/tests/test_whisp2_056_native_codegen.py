"""Tests for Self-Hosted C/LLVM Backend Code Generator (WHISP2-056-R2)."""
from pathlib import Path

CODEGEN_PATH = Path(__file__).resolve().parent.parent / "whisper_lang" / "selfhost" / "native_codegen.wh"


def test_native_codegen_structure():
    assert CODEGEN_PATH.exists(), f"Missing {CODEGEN_PATH}"
    src = CODEGEN_PATH.read_text(encoding="utf-8")
    for fn_name in ("emit_c_header", "emit_c_instr", "generate_c_function", "emit_llvm_instr", "generate_llvm_function"):
        assert f"fn {fn_name}(" in src, f"Missing function {fn_name} in native_codegen.wh"
    assert "int64_t" in src and "define i64 @" in src
    assert len(src.splitlines()) >= 40


if __name__ == "__main__":
    test_native_codegen_structure()
    print("WHISP2-056-R2_PASS: all native_codegen.wh tests passed")
