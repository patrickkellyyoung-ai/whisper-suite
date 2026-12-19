from pathlib import Path

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang")
TARGET = ROOT / "examples" / "flagship_wasm_calc.wh"


def test_flagship_wasm_calc_exists_and_valid():
    assert TARGET.exists(), f"Missing {TARGET}"
    src = TARGET.read_text(encoding="utf-8")
    assert "module flagship_wasm_calc" in src
    assert "struct CalcOp" in src
    assert "fn eval_op(" in src
    assert "fn main()" in src
    assert len(src.splitlines()) >= 25


if __name__ == "__main__":
    test_flagship_wasm_calc_exists_and_valid()
    print("WHISP-698 flagship_wasm_calc PASSED")
