from pathlib import Path

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang")
TARGET = ROOT / "examples" / "flagship_briefing.wh"


def test_flagship_briefing_exists_and_valid():
    assert TARGET.exists(), f"Missing {TARGET}"
    src = TARGET.read_text(encoding="utf-8")
    assert "module flagship_briefing" in src
    assert "struct FeedItem" in src
    assert "struct BriefingConfig" in src
    assert "fn collect_feeds()" in src
    assert "fn format_briefing(" in src
    assert "fn main()" in src
    assert len(src.splitlines()) >= 30


if __name__ == "__main__":
    test_flagship_briefing_exists_and_valid()
    print("WHISP-694 flagship_briefing PASSED")
