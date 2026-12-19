from pathlib import Path

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang")
TARGET = ROOT / "examples" / "flagship_log_grep.wh"


def test_flagship_log_grep_exists_and_valid():
    assert TARGET.exists(), f"Missing {TARGET}"
    src = TARGET.read_text(encoding="utf-8")
    assert "module flagship_log_grep" in src
    assert "struct LogMatch" in src
    assert "fn match_line(" in src
    assert "fn scan_chunk(" in src
    assert "fn main()" in src
    assert len(src.splitlines()) >= 25


if __name__ == "__main__":
    test_flagship_log_grep_exists_and_valid()
    print("WHISP-697 flagship_log_grep PASSED")
