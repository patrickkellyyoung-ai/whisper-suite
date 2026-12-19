"""WHISP-249: Native `.exe` `const` & `static` global declarations.

Emits typed Rust `const` globals cleanly across multi-module native builds.
"""

from __future__ import annotations

from typing import List

from whisper_lang.codegen.native_gen import NativeRustGenerator, NativeCodegenError
from whisper_lang.ir import wir


def emit_rust_const(name: str, ty: str, value: str) -> str:
    """Emit a Rust `const` declaration."""
    return f"pub const {name}: {ty} = {value};"


def emit_rust_static(name: str, ty: str, value: str) -> str:
    """Emit a Rust `static` declaration."""
    return f"pub static {name}: {ty} = {value};"


def emit_rust_const_from_wir(global_var: wir.GlobalVar, generator: NativeRustGenerator) -> str:
    """Emit a Rust `const` from a WIR global variable."""
    if global_var.init is None:
        raise NativeCodegenError(f"global @{global_var.name} has no constant initializer")
    if isinstance(global_var.ty, wir.StringType):
        raise NativeCodegenError("owned String globals are not supported as const")
    ty = generator.rust_type(global_var.ty)
    value = generator.value(global_var.init)
    return f"pub const {global_var.name.upper()}: {ty} = {value};"


def emit_rust_static_from_wir(global_var: wir.GlobalVar, generator: NativeRustGenerator) -> str:
    """Emit a Rust `static` from a WIR global variable."""
    if global_var.init is None:
        raise NativeCodegenError(f"global @{global_var.name} has no constant initializer")
    ty = generator.rust_type(global_var.ty)
    value = generator.value(global_var.init)
    return f"pub static {global_var.name.upper()}: {ty} = {value};"


def emit_const_block(global_vars: List[wir.GlobalVar], generator: NativeRustGenerator) -> str:
    """Emit a block of const/static declarations for a module."""
    lines = []
    for gv in global_vars:
        if gv.init is None:
            continue
        if isinstance(gv.ty, wir.StringType):
            # String globals must be static (not const)
            lines.append(emit_rust_static_from_wir(gv, generator))
        else:
            lines.append(emit_rust_const_from_wir(gv, generator))
    return "\n".join(lines)


def main() -> int:
    from whisper_lang.ir import wir

    i64 = wir.IntType(64, True)
    module = wir.Module("const_test")

    # Add a const global
    gv = wir.GlobalVar("MAX_RETRIES", wir.IntType(32, True), wir.Constant(i64, 3))
    module.add_global(gv)

    # Add a static global
    gv2 = wir.GlobalVar("DEFAULT_TIMEOUT", wir.IntType(64, True), wir.Constant(wir.IntType(64, True), 5000))
    module.add_global(gv2)

    from whisper_lang.codegen.native_const import emit_const_block
    from whisper_lang.codegen.native_gen import NativeRustGenerator

    gen = NativeRustGenerator()
    output = emit_const_block(module.globals, NativeRustGenerator())
    print(output)

    assert "pub const MAX_RETRIES: i32 = 3;" in output
    assert "pub static DEFAULT_TIMEOUT: i64 = 5000;" in output
    print("WHISP-249_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
