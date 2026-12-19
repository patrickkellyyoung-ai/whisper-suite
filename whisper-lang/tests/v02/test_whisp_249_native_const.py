"""WHISP-249: Native `.exe` `const` & `static` global declarations.

Validates module-level constants in compiled `.exe`.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_const import emit_rust_const, emit_rust_static, emit_const_block
from whisper_lang.codegen.native_gen import NativeRustGenerator
from whisper_lang.ir import wir


def test_emit_rust_const():
    """Test emitting a Rust const declaration."""
    result = emit_rust_const("MAX_SIZE", "i32", "100")
    assert result == "pub const MAX_SIZE: i32 = 100;"


def test_emit_rust_static():
    """Test emitting a Rust static declaration."""
    result = emit_rust_static("COUNTER", "i64", "0")
    assert result == "pub static COUNTER: i64 = 0;"


def test_emit_const_block():
    """Test emitting a block of const/static declarations."""
    module = wir.Module("test_const")
    i32 = wir.IntType(32, True)
    i64 = wir.IntType(64, True)
    str_ty = wir.StringType()

    gv1 = wir.GlobalVar("MAX_RETRIES", i32, wir.Constant(3, i32))
    gv2 = wir.GlobalVar("TIMEOUT_MS", i64, wir.Constant(5000, i64))
    gv3 = wir.GlobalVar("APP_NAME", str_ty, wir.Constant("Whisper", str_ty))
    module.globals.append(gv1)
    module.globals.append(gv2)
    module.globals.append(gv3)

    gen = NativeRustGenerator()
    output = emit_const_block(module.globals, gen)
    assert "pub const MAX_RETRIES: i32 = (3 as i32);" in output
    assert "pub const TIMEOUT_MS: i64 = (5000 as i64);" in output
    assert "pub static APP_NAME: String" in output


def test_string_global_is_static():
    """String globals should be emitted as static, not const."""
    module = wir.Module("test_str")
    str_ty = wir.StringType()
    gv = wir.GlobalVar("APP_NAME", str_ty, wir.Constant("Whisper", str_ty))
    module.globals.append(gv)

    gen = NativeRustGenerator()
    output = emit_const_block(module.globals, gen)
    assert "pub static APP_NAME: String" in output


if __name__ == "__main__":
    test_emit_rust_const()
    test_emit_rust_static()
    test_emit_const_block()
    test_string_global_is_static()
    print("WHISP-249 PASS: Native .exe const & static globals verified")
