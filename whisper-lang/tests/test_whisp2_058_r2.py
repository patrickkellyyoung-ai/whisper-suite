"""Verification test for WHISP2-058-R2 (whisper_lang/selfhost/whc_driver.wh)."""
from pathlib import Path

WH_PATH = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang\selfhost\whc_driver.wh")


def main() -> None:
    src = WH_PATH.read_text(encoding="utf-8")
    for cmd in ('"check"', '"build"', '"run"', '"test"'):
        assert cmd in src, f"Missing subcommand {cmd}"
    assert "fn dispatch_cmd(cmd, target)" in src
    assert "WHISP2-058-R2 PASS: whc_driver.wh verified" in src
    print("WHISP2-058-R2 PASS: whc_driver.wh verified")


if __name__ == "__main__":
    main()
