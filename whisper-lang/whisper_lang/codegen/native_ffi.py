"""Native .exe C-FFI extern bindings (extern "C") generator for Whisper v0.2."""
from __future__ import annotations

from dataclasses import dataclass

_WHISP_TO_RUST_C_TYPE: dict[str, str] = {
    "Int": "i64",
    "I32": "i32",
    "U32": "u32",
    "U64": "u64",
    "Float": "f64",
    "F32": "f32",
    "Bool": "bool",
    "Ptr": "*const u8",
    "MutPtr": "*mut u8",
    "Void": "()",
}


@dataclass(frozen=True)
class ExternFnSig:
    """Signature of a Whisper `extern` C-ABI function."""

    name: str
    params: list[tuple[str, str]]
    return_type: str = "Void"


def whisper_type_to_rust_c(ty: str) -> str:
    if ty not in _WHISP_TO_RUST_C_TYPE:
        raise ValueError(f"Unsupported FFI type: {ty!r}")
    return _WHISP_TO_RUST_C_TYPE[ty]


def emit_extern_c_block(fns: list[ExternFnSig], link_lib: str | None = None) -> str:
    """Generate Rust `extern "C"` FFI declarations from Whisper extern signatures."""
    lines: list[str] = []
    if link_lib:
        lines.append(f'#[link(name = "{link_lib}")]')
    lines.append('extern "C" {')
    for fn in fns:
        params_str = ", ".join(f"{pname}: {whisper_type_to_rust_c(pty)}" for pname, pty in fn.params)
        ret = whisper_type_to_rust_c(fn.return_type)
        if ret == "()":
            lines.append(f"    pub fn {fn.name}({params_str});")
        else:
            lines.append(f"    pub fn {fn.name}({params_str}) -> {ret};")
    lines.append("}")
    return "\n".join(lines)


def main() -> int:
    sigs = [
        ExternFnSig("abs", [("x", "I32")], "I32"),
        ExternFnSig("puts", [("s", "Ptr")], "I32"),
    ]
    rust_code = emit_extern_c_block(sigs)
    assert 'extern "C" {' in rust_code
    assert "pub fn abs(x: i32) -> i32;" in rust_code
    assert "pub fn puts(s: *const u8) -> i32;" in rust_code
    print("WHISP_263_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
