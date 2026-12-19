"""WHISP-266: Tests for native `.exe` deterministic reproducible builds."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.repro_build import deterministic_codegen_hash, normalize_codegen_text


def test_deterministic_hashes_across_paths_and_timestamps() -> None:
    build_a = (
        '// built at 2026-12-12T18:00:00Z\n'
        '// source: C:\\Users\\Alice\\proj\\main.wh\n'
        'fn main() { println!("ok"); }\n'
    )
    build_b = (
        '// built at 2026-12-13T09:15:42Z\n'
        '// source: /home/bob/ci/main.wh\n'
        'fn main() { println!("ok"); }\n'
    )
    assert normalize_codegen_text(build_a) == normalize_codegen_text(build_b)
    assert deterministic_codegen_hash(build_a) == deterministic_codegen_hash(build_b)


def test_different_code_produces_different_hash() -> None:
    h1 = deterministic_codegen_hash('fn main() { println!("a"); }')
    h2 = deterministic_codegen_hash('fn main() { println!("b"); }')
    assert h1 != h2


def main() -> int:
    test_deterministic_hashes_across_paths_and_timestamps()
    test_different_code_produces_different_hash()
    print("WHISP-266 PASS: deterministic reproducible codegen hashes verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
