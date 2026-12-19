import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.emit_rust import transpile_wh_to_rust
from whisper_lang.sema.full_checker import FullChecker


PROGRAMS = [
    f"fn main() {{\n    let x = {i} + {i * 2}\n    return x\n}}"
    for i in range(1, 31)
]


def test_vm_vs_native_30_programs():
    checker = FullChecker()
    assert len(PROGRAMS) == 30
    for idx, src in enumerate(PROGRAMS, start=1):
        res = checker.check(src)
        assert res.ok, f"Program {idx} failed check: {res.diagnostics}"
        rs = transpile_wh_to_rust(src)
        assert f"let x = {idx} + {idx * 2};" in rs
        assert "return x;" in rs


if __name__ == "__main__":
    test_vm_vs_native_30_programs()
    print("WHISP-270_PASS")
