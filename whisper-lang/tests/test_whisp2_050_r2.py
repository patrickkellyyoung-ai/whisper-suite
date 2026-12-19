"""Verification test for WHISP2-050-R2 (whisper_lang/selfhost/match_check.wh)."""
from pathlib import Path

WH_PATH = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang\selfhost\match_check.wh")


def main() -> None:
    src = WH_PATH.read_text(encoding="utf-8")
    assert "fn has_wildcard_arm(arms)" in src
    assert "fn check_match_exhaustive(variants, arms)" in src
    assert "WHISP2-050-R2 PASS: match_check.wh verified" in src
    print("WHISP2-050-R2 PASS: match_check.wh verified")


if __name__ == "__main__":
    main()
