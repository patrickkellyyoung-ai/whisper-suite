"""WHISP-066: Test debug info & source-line mapping for native builds."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.debug_info import annotate_c_source, compiler_flags


def test_debug_info_and_profiles() -> None:
    dbg = compiler_flags("debug")
    rel = compiler_flags("release")
    assert "-g" in dbg and "-O0" in dbg
    assert "-O3" in rel and "-DNDEBUG" in rel

    c_src = annotate_c_source(["int x = 1;", "return x;"], "src\\main.wh", {0: 12, 1: 13})
    assert '#line 12 "src/main.wh"' in c_src
    assert '#line 13 "src/main.wh"' in c_src


if __name__ == "__main__":
    test_debug_info_and_profiles()
    print("WHISP-066 PASS: Debug info #line directives & debug/release flags verified.")
