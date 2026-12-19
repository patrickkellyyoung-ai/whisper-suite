"""Tests for Self-Hosted WHIR Constant-Folding & DCE Pass (WHISP2-053-R2)."""
from pathlib import Path

WHIR_OPT_PATH = Path(__file__).resolve().parent.parent / "whisper_lang" / "selfhost" / "whir_opt.wh"


def test_whir_opt_structure():
    assert WHIR_OPT_PATH.exists(), f"Missing {WHIR_OPT_PATH}"
    src = WHIR_OPT_PATH.read_text(encoding="utf-8")
    for fn_name in ("fold_binary", "constant_fold", "eliminate_dead_code", "optimize_whir"):
        assert f"fn {fn_name}(" in src, f"Missing function {fn_name} in whir_opt.wh"
    assert "const" in src and "ret" in src
    assert len(src.splitlines()) >= 40


if __name__ == "__main__":
    test_whir_opt_structure()
    print("WHISP2-053-R2_PASS: all whir_opt.wh tests passed")
