"""Tests for source-mapped .wh diagnostics for rustc errors (WHISP-254)."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from whisper_lang.codegen.native_diag import emit_line_marker, translate_rustc_errors


def test_intentional_build_error_cites_wh_file_and_line() -> None:
    rust_src = "\n".join(
        [
            "fn main() {",
            emit_line_marker("src/inventory.wh", 27),
            "    let total: i64 = \"not_an_int\";",
            emit_line_marker("src/inventory.wh", 31),
            "    println!(\"{}\", missing_var);",
            "}",
        ]
    )
    rustc_stderr = (
        "error[E0308]: mismatched types\n"
        " --> target/main.rs:3:22\n"
        "error[E0425]: cannot find value `missing_var` in this scope\n"
        " --> target/main.rs:5:20\n"
    )
    diags = translate_rustc_errors(rustc_stderr, rust_src)
    assert len(diags) == 2
    assert diags[0].wh_file == "src/inventory.wh"
    assert diags[0].wh_line == 27
    assert "src/inventory.wh:27" in diags[0].format()

    assert diags[1].wh_file == "src/inventory.wh"
    assert diags[1].wh_line == 31
    assert "src/inventory.wh:31" in diags[1].format()
